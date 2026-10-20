# Modified from https://github.com/tatsu-lab/stanford_alpaca/blob/main/train.py
import copy
import contextlib
import hashlib
import importlib
import logging
import os
import re
import random
import tempfile
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence
import torch
import json
import transformers
from torch.profiler import profile, record_function, ProfilerActivity
from torch.utils.data import Dataset
from transformers import Trainer, TrainerCallback
from transformers.trainer_utils import get_last_checkpoint
from safetensors.torch import load_file
from tqdm import tqdm
from math import ceil
from peft import PeftModel, LoraConfig, TaskType, get_peft_model
from datasets import load_dataset
from functools import partial
from tqdm import tqdm
from src.model import (
    CODI,
    ModelArguments,
    DataArguments,
    TrainingArguments,
    freeze_model
)
from src.tokenizer_utils import load_tokenizer_with_fallback
import json


def _to_scalar(x):
    """Convert Tensor/number/None to python float (mean-reduced if needed)."""
    import torch
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        # detach，转到 float，若多元素则取 mean，再 item()
        return x.detach().float().mean().item()
    # 已经是数字的情况
    return float(x)


def _debug_sample_count() -> int:
    raw = os.environ.get("CODI_DEBUG_SAMPLE_COUNT", "0")
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def _maybe_precast_fsdp1_params(model: torch.nn.Module) -> torch.nn.Module:
    """Make FSDP1 wrap units dtype-homogeneous before parameter flattening."""
    enabled = os.environ.get("CODI_FSDP1_PRECAST_FP32", "0").strip()
    if enabled == "0":
        return model
    if enabled != "1":
        raise ValueError("CODI_FSDP1_PRECAST_FP32 must be 0 or 1")
    if os.environ.get("FSDP_VERSION", "1") != "1":
        raise ValueError("CODI_FSDP1_PRECAST_FP32 requires FSDP_VERSION=1")

    model.float()
    non_fp32 = [
        (name, str(param.dtype))
        for name, param in model.named_parameters()
        if param.is_floating_point() and param.dtype != torch.float32
    ]
    if non_fp32:
        preview = ", ".join(f"{name}={dtype}" for name, dtype in non_fp32[:5])
        raise RuntimeError(f"FSDP1 pre-cast left non-fp32 parameters: {preview}")
    logging.warning(
        "Pre-cast model parameters to fp32 for dtype-homogeneous FSDP1 wrapping; "
        "FSDP mixed precision still controls forward/backward compute dtype."
    )
    return model


def _maybe_force_fsdp_sync_each_microbatch(trainer: Trainer) -> None:
    """Avoid FSDP no_sync() full-gradient buffers during accumulation."""
    enabled = os.environ.get(
        "CODI_FSDP_SYNC_EACH_MICROBATCH", "0"
    ).strip()
    if enabled not in {"0", "1"}:
        raise ValueError("CODI_FSDP_SYNC_EACH_MICROBATCH must be 0 or 1")
    if enabled == "0":
        return
    if not trainer.is_fsdp_enabled:
        raise ValueError("CODI_FSDP_SYNC_EACH_MICROBATCH=1 requires FSDP")

    trainer.accelerator.no_sync = lambda model: contextlib.nullcontext()
    logging.warning(
        "FSDP gradient synchronization is enabled for every microbatch to "
        "avoid full-gradient accumulation in no_sync()."
    )


def _maybe_install_precise_codi_fsdp_wrap_policy(trainer: Trainer) -> None:
    """Wrap only fixed-control-flow codi layers; keep decoder in root FSDP."""
    enabled = os.environ.get("CODI_FSDP_PRECISE_CODI_WRAP", "0").strip()
    if enabled not in {"0", "1"}:
        raise ValueError("CODI_FSDP_PRECISE_CODI_WRAP must be 0 or 1")
    if enabled == "0":
        return
    if os.environ.get("FSDP_VERSION", "1") != "1":
        raise ValueError("CODI_FSDP_PRECISE_CODI_WRAP requires FSDP_VERSION=1")
    if not trainer.is_fsdp_enabled:
        raise ValueError("CODI_FSDP_PRECISE_CODI_WRAP=1 requires FSDP")

    model = trainer.model
    codi = getattr(model, "codi", None)
    decoder = getattr(model, "decoder", None)
    if codi is None or decoder is None:
        raise ValueError(
            "Precise codi FSDP wrapping requires both model.codi and model.decoder"
        )

    target_class_names = {"LlamaDecoderLayer", "Embedding"}
    target_modules = [
        module
        for module in codi.modules()
        if module.__class__.__name__ in target_class_names
    ]
    found_class_names = {module.__class__.__name__ for module in target_modules}
    missing_class_names = target_class_names - found_class_names
    if missing_class_names:
        raise ValueError(
            "Precise codi FSDP wrapping could not find target classes: "
            + ", ".join(sorted(missing_class_names))
        )

    target_ids = {id(module) for module in target_modules}
    decoder_ids = {id(module) for module in decoder.modules()}
    if target_ids & decoder_ids:
        raise RuntimeError("Precise codi FSDP targets unexpectedly include decoder modules")

    # FSDP's recursive policy first asks whether it should traverse a subtree,
    # then asks whether the current module should itself be wrapped. Traversal
    # is restricted to the codi branch, so the data-dependent decoder remains
    # part of the always-entered root FSDP unit.
    recurse_ids = {id(model), *(id(module) for module in codi.modules())}

    def precise_codi_auto_wrap_policy(
        module: torch.nn.Module,
        recurse: bool,
        nonwrapped_numel: int,
    ) -> bool:
        del nonwrapped_numel
        if recurse:
            return id(module) in recurse_ids
        return id(module) in target_ids

    fsdp_plugin = trainer.accelerator.state.fsdp_plugin
    fsdp_plugin.auto_wrap_policy = precise_codi_auto_wrap_policy
    target_counts = {
        class_name: sum(
            module.__class__.__name__ == class_name for module in target_modules
        )
        for class_name in sorted(target_class_names)
    }
    trainer._precise_codi_expected_fsdp_children = len(target_modules)
    trainer._precise_codi_fsdp_verified = False
    logging.warning(
        "Installed precise codi-only FSDP wrap policy; decoder remains in the "
        "root FSDP unit. Targets: %s",
        target_counts,
    )


def _maybe_install_precise_two_tower_fsdp_wrap_policy(trainer: Trainer) -> None:
    """Wrap both Llama towers at exact layer, embedding, and lm_head boundaries."""
    enabled = os.environ.get(
        "CODI_FSDP_PRECISE_TWO_TOWER_WRAP", "0"
    ).strip()
    if enabled not in {"0", "1"}:
        raise ValueError("CODI_FSDP_PRECISE_TWO_TOWER_WRAP must be 0 or 1")
    if enabled == "0":
        return
    if os.environ.get("CODI_FSDP_PRECISE_CODI_WRAP", "0").strip() == "1":
        raise ValueError(
            "CODI_FSDP_PRECISE_TWO_TOWER_WRAP and "
            "CODI_FSDP_PRECISE_CODI_WRAP are mutually exclusive"
        )
    if os.environ.get("CODI_FSDP_UNIFORM_DECODER_STEPS", "0").strip() != "1":
        raise ValueError(
            "CODI_FSDP_PRECISE_TWO_TOWER_WRAP=1 requires "
            "CODI_FSDP_UNIFORM_DECODER_STEPS=1"
        )
    if os.environ.get("FSDP_VERSION", "1") != "1":
        raise ValueError(
            "CODI_FSDP_PRECISE_TWO_TOWER_WRAP requires FSDP_VERSION=1"
        )
    if not trainer.is_fsdp_enabled:
        raise ValueError("CODI_FSDP_PRECISE_TWO_TOWER_WRAP=1 requires FSDP")

    model = trainer.model
    towers = {
        "codi": getattr(model, "codi", None),
        "decoder": getattr(model, "decoder", None),
    }
    if any(tower is None for tower in towers.values()):
        raise ValueError(
            "Precise two-tower FSDP wrapping requires model.codi and "
            "model.decoder"
        )

    target_ids = set()
    target_counts = {}
    tower_module_ids = {}
    for tower_name, tower in towers.items():
        tower_modules = list(tower.modules())
        tower_module_ids[tower_name] = {id(module) for module in tower_modules}
        layer_targets = [
            module
            for module in tower_modules
            if module.__class__.__name__ == "LlamaDecoderLayer"
        ]
        embedding_targets = [
            module
            for module in tower_modules
            if module.__class__.__name__ == "Embedding"
        ]
        output_embedding = tower.get_output_embeddings()
        expected_layers = int(tower.config.num_hidden_layers)
        if (
            len(layer_targets) != expected_layers
            or len(embedding_targets) != 1
            or output_embedding is None
            or id(output_embedding) not in tower_module_ids[tower_name]
        ):
            raise ValueError(
                f"Could not resolve exact FSDP targets for {tower_name}: "
                f"layers={len(layer_targets)}/{expected_layers}, "
                f"embeddings={len(embedding_targets)}/1, "
                f"lm_head_in_tower="
                f"{output_embedding is not None and id(output_embedding) in tower_module_ids[tower_name]}"
            )

        tower_targets = [*layer_targets, *embedding_targets]
        base_target_ids = {id(module) for module in tower_targets}
        if id(output_embedding) in base_target_ids:
            raise ValueError(f"{tower_name} lm_head overlaps another FSDP target")
        base_param_ids = {
            id(parameter)
            for module in tower_targets
            for parameter in module.parameters()
        }
        output_param_ids = {
            id(parameter) for parameter in output_embedding.parameters()
        }
        if base_param_ids & output_param_ids:
            raise ValueError(
                f"{tower_name} lm_head shares parameters with another "
                "FSDP target"
            )
        tower_targets.append(output_embedding)
        if len(tower_targets) != expected_layers + 2:
            raise RuntimeError(
                f"Unexpected exact FSDP target count for {tower_name}: "
                f"{len(tower_targets)}/{expected_layers + 2}"
            )
        target_ids.update(id(module) for module in tower_targets)
        target_counts[tower_name] = len(tower_targets)

    if tower_module_ids["codi"] & tower_module_ids["decoder"]:
        raise RuntimeError("codi and decoder unexpectedly share module objects")

    recurse_ids = {
        id(model),
        *tower_module_ids["codi"],
        *tower_module_ids["decoder"],
    }

    def precise_two_tower_auto_wrap_policy(
        module: torch.nn.Module,
        recurse: bool,
        nonwrapped_numel: int,
    ) -> bool:
        del nonwrapped_numel
        if recurse:
            return id(module) in recurse_ids
        return id(module) in target_ids

    fsdp_plugin = trainer.accelerator.state.fsdp_plugin
    fsdp_plugin.auto_wrap_policy = precise_two_tower_auto_wrap_policy
    trainer._precise_two_tower_expected_fsdp = target_counts
    trainer._precise_two_tower_fsdp_verified = False
    logging.warning(
        "Installed precise two-tower FSDP wrap policy with exact layer, "
        "embedding, and lm_head targets: %s",
        target_counts,
    )


def _maybe_verify_precise_codi_fsdp_runtime(
    trainer: Trainer,
    wrapped_model: torch.nn.Module,
) -> None:
    """Fail before the first forward if the realized FSDP tree is imprecise."""
    if os.environ.get("CODI_FSDP_PRECISE_CODI_WRAP", "0").strip() != "1":
        return
    if getattr(trainer, "_precise_codi_fsdp_verified", False):
        return

    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    if not isinstance(wrapped_model, FSDP):
        raise RuntimeError("Precise codi wrapping expected an outer FSDP root")
    root_module = wrapped_model.module
    codi = getattr(root_module, "codi", None)
    decoder = getattr(root_module, "decoder", None)
    if codi is None or decoder is None:
        raise RuntimeError("Wrapped model no longer exposes codi and decoder towers")

    codi_fsdp_count = sum(isinstance(module, FSDP) for module in codi.modules())
    decoder_fsdp_count = sum(
        isinstance(module, FSDP) for module in decoder.modules()
    )
    total_fsdp_count = sum(
        isinstance(module, FSDP) for module in wrapped_model.modules()
    )
    expected_codi_count = trainer._precise_codi_expected_fsdp_children
    if (
        codi_fsdp_count != expected_codi_count
        or decoder_fsdp_count != 0
        or total_fsdp_count != expected_codi_count + 1
    ):
        raise RuntimeError(
            "Unexpected precise FSDP tree: "
            f"codi={codi_fsdp_count}/{expected_codi_count}, "
            f"decoder={decoder_fsdp_count}/0, "
            f"total={total_fsdp_count}/{expected_codi_count + 1}"
        )

    trainer._precise_codi_fsdp_verified = True
    logging.warning(
        "Verified precise FSDP tree: codi_children=%d, decoder_children=%d, "
        "total_with_root=%d",
        codi_fsdp_count,
        decoder_fsdp_count,
        total_fsdp_count,
    )


def _maybe_verify_precise_two_tower_fsdp_runtime(
    trainer: Trainer,
    wrapped_model: torch.nn.Module,
) -> None:
    """Fail before compute if either exact two-tower FSDP subtree is incomplete."""
    if (
        os.environ.get("CODI_FSDP_PRECISE_TWO_TOWER_WRAP", "0").strip()
        != "1"
    ):
        return
    if getattr(trainer, "_precise_two_tower_fsdp_verified", False):
        return

    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    if not isinstance(wrapped_model, FSDP):
        raise RuntimeError("Precise two-tower wrapping expected an outer FSDP root")
    root_module = wrapped_model.module
    codi = getattr(root_module, "codi", None)
    decoder = getattr(root_module, "decoder", None)
    if codi is None or decoder is None:
        raise RuntimeError("Wrapped model no longer exposes codi and decoder towers")

    actual_counts = {
        "codi": sum(isinstance(module, FSDP) for module in codi.modules()),
        "decoder": sum(
            isinstance(module, FSDP) for module in decoder.modules()
        ),
    }
    expected_counts = trainer._precise_two_tower_expected_fsdp
    total_fsdp_count = sum(
        isinstance(module, FSDP) for module in wrapped_model.modules()
    )
    expected_total = sum(expected_counts.values()) + 1
    if actual_counts != expected_counts or total_fsdp_count != expected_total:
        raise RuntimeError(
            "Unexpected precise two-tower FSDP tree: "
            f"actual={actual_counts}, expected={expected_counts}, "
            f"total={total_fsdp_count}/{expected_total}"
        )

    trainer._precise_two_tower_fsdp_verified = True
    logging.warning(
        "Verified precise two-tower FSDP tree: codi_children=%d, "
        "decoder_children=%d, total_with_root=%d",
        actual_counts["codi"],
        actual_counts["decoder"],
        total_fsdp_count,
    )


def _maybe_prepare_fsdp_grad_norm_collective(trainer: Trainer) -> None:
    """Prewarm and make allocator headroom for FSDP's grad-norm all-reduce."""
    enabled = os.environ.get(
        "CODI_FSDP_PREPARE_GRAD_NORM_COLLECTIVE", "0"
    ).strip()
    if enabled not in {"0", "1"}:
        raise ValueError(
            "CODI_FSDP_PREPARE_GRAD_NORM_COLLECTIVE must be 0 or 1"
        )
    if enabled == "0":
        return
    if not trainer.is_fsdp_enabled:
        raise ValueError(
            "CODI_FSDP_PREPARE_GRAD_NORM_COLLECTIVE=1 requires FSDP"
        )

    original_clip_grad_norm = trainer.accelerator.clip_grad_norm_
    trainer._fsdp_grad_norm_collective_prewarmed = False

    def clip_grad_norm_with_cache_release(parameters, max_norm, norm_type=2):
        torch.cuda.synchronize()
        allocated_before = torch.cuda.memory_allocated()
        reserved_before = torch.cuda.memory_reserved()
        free_before, total_bytes = torch.cuda.mem_get_info()
        torch.cuda.empty_cache()
        allocated_after = torch.cuda.memory_allocated()
        reserved_after = torch.cuda.memory_reserved()
        free_after, _ = torch.cuda.mem_get_info()
        logging.warning(
            "FSDP pre-clip CUDA memory GiB: allocated=%.2f->%.2f, "
            "reserved=%.2f->%.2f, free=%.2f->%.2f, total=%.2f",
            allocated_before / 2**30,
            allocated_after / 2**30,
            reserved_before / 2**30,
            reserved_after / 2**30,
            free_before / 2**30,
            free_after / 2**30,
            total_bytes / 2**30,
        )
        return original_clip_grad_norm(parameters, max_norm, norm_type)

    trainer.accelerator.clip_grad_norm_ = clip_grad_norm_with_cache_release


def _maybe_prewarm_fsdp_grad_norm_collective(
    trainer: Trainer,
    wrapped_model: torch.nn.Module,
) -> None:
    """Initialize the scalar NCCL all-reduce before the first memory peak."""
    if (
        os.environ.get(
            "CODI_FSDP_PREPARE_GRAD_NORM_COLLECTIVE", "0"
        ).strip()
        != "1"
    ):
        return
    if getattr(trainer, "_fsdp_grad_norm_collective_prewarmed", False):
        return

    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    if not isinstance(wrapped_model, FSDP):
        raise RuntimeError("FSDP grad-norm prewarm expected an outer FSDP root")
    device = torch.device("cuda", torch.cuda.current_device())
    probe = torch.zeros((), device=device)
    torch.distributed.all_reduce(probe, group=wrapped_model.process_group)
    trainer._fsdp_grad_norm_collective_prewarmed = True
    logging.warning("Prewarmed FSDP scalar grad-norm all-reduce")


def _maybe_configure_uniform_decoder_fsdp(trainer: Trainer) -> None:
    """Validate the FSDP-only decoder control-flow synchronization adapter."""
    enabled = os.environ.get("CODI_FSDP_UNIFORM_DECODER_STEPS", "0").strip()
    if enabled not in {"0", "1"}:
        raise ValueError("CODI_FSDP_UNIFORM_DECODER_STEPS must be 0 or 1")
    if enabled == "0":
        return
    if not trainer.is_fsdp_enabled:
        raise ValueError("CODI_FSDP_UNIFORM_DECODER_STEPS=1 requires FSDP")
    if os.environ.get("CODI_FSDP_PRECISE_CODI_WRAP", "0").strip() == "1":
        raise ValueError(
            "Uniform decoder steps require two-tower layer wrapping, not "
            "CODI_FSDP_PRECISE_CODI_WRAP=1"
        )

    model = trainer.model
    codi = getattr(model, "codi", None)
    decoder = getattr(model, "decoder", None)
    if codi is None or decoder is None:
        raise ValueError(
            "Uniform decoder FSDP steps require both model.codi and model.decoder"
        )
    precise_counts = getattr(
        trainer, "_precise_two_tower_expected_fsdp", None
    )
    if precise_counts is None:
        trainer._uniform_decoder_expected_codi_fsdp = (
            int(codi.config.num_hidden_layers) + 1
        )
        trainer._uniform_decoder_expected_decoder_fsdp = (
            int(decoder.config.num_hidden_layers) + 1
        )
    else:
        trainer._uniform_decoder_expected_codi_fsdp = precise_counts["codi"]
        trainer._uniform_decoder_expected_decoder_fsdp = precise_counts[
            "decoder"
        ]
    trainer._uniform_decoder_fsdp_verified = False


def _maybe_verify_uniform_decoder_fsdp_runtime(
    trainer: Trainer,
    wrapped_model: torch.nn.Module,
) -> None:
    """Require layer-level FSDP on both towers before uniform decoder steps."""
    if os.environ.get("CODI_FSDP_UNIFORM_DECODER_STEPS", "0").strip() != "1":
        return
    if getattr(trainer, "_uniform_decoder_fsdp_verified", False):
        return

    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    if not isinstance(wrapped_model, FSDP):
        raise RuntimeError("Uniform decoder steps expected an outer FSDP root")
    root_module = wrapped_model.module
    codi = getattr(root_module, "codi", None)
    decoder = getattr(root_module, "decoder", None)
    if codi is None or decoder is None:
        raise RuntimeError("Wrapped model no longer exposes codi and decoder towers")

    codi_fsdp_count = sum(isinstance(module, FSDP) for module in codi.modules())
    decoder_fsdp_count = sum(
        isinstance(module, FSDP) for module in decoder.modules()
    )
    total_fsdp_count = sum(
        isinstance(module, FSDP) for module in wrapped_model.modules()
    )
    expected_codi_count = trainer._uniform_decoder_expected_codi_fsdp
    expected_decoder_count = trainer._uniform_decoder_expected_decoder_fsdp
    expected_total_count = expected_codi_count + expected_decoder_count + 1
    if (
        codi_fsdp_count != expected_codi_count
        or decoder_fsdp_count != expected_decoder_count
        or total_fsdp_count != expected_total_count
    ):
        raise RuntimeError(
            "Unexpected two-tower layer FSDP tree: "
            f"codi={codi_fsdp_count}/{expected_codi_count}, "
            f"decoder={decoder_fsdp_count}/{expected_decoder_count}, "
            f"total={total_fsdp_count}/{expected_total_count}"
        )

    trainer._uniform_decoder_fsdp_verified = True
    logging.warning(
        "Verified two-tower layer FSDP tree: codi_children=%d, "
        "decoder_children=%d, total_with_root=%d",
        codi_fsdp_count,
        decoder_fsdp_count,
        total_fsdp_count,
    )


def _resolve_resume_from_checkpoint(output_dir: str) -> Optional[str]:
    requested = os.environ.get("CODI_RESUME_FROM_CHECKPOINT", "").strip()
    if not requested:
        return None
    if requested.lower() == "auto":
        checkpoint = get_last_checkpoint(output_dir)
        if checkpoint is None:
            raise ValueError(
                "CODI_RESUME_FROM_CHECKPOINT=auto was requested, but no "
                f"checkpoint-* directory exists under {output_dir}"
            )
        return checkpoint
    if not os.path.isdir(requested):
        raise ValueError(
            "CODI_RESUME_FROM_CHECKPOINT must be 'auto' or an existing "
            f"checkpoint directory, got: {requested}"
        )
    return requested


def _print_debug_answer_windows(data_dict: Dict, tokenizer: transformers.PreTrainedTokenizer, debug_count: int) -> None:
    if debug_count <= 0:
        return
    print(f"[diag] CODI_DEBUG_SAMPLE_COUNT={debug_count}")
    ref_inputs = data_dict["ref_input_ids"]
    answer_inputs = data_dict["decoder_input_ids"]
    ref_positions = data_dict["ref_answer_position"]
    model_positions = data_dict["model_answer_position"]
    for sample_idx, (ref_ids, ans_ids, ref_pos, model_pos) in enumerate(
        zip(ref_inputs[:debug_count], answer_inputs[:debug_count], ref_positions[:debug_count], model_positions[:debug_count])
    ):
        ref_ids = ref_ids.tolist() if isinstance(ref_ids, torch.Tensor) else list(ref_ids)
        ans_ids = ans_ids.tolist() if isinstance(ans_ids, torch.Tensor) else list(ans_ids)
        ref_pos = int(ref_pos)
        model_pos = int(model_pos)
        ref_start = max(0, ref_pos - 4)
        ref_end = min(len(ref_ids), ref_pos + 6)
        ans_start = max(0, model_pos - 4)
        ans_end = min(len(ans_ids), model_pos + 6)
        print(
            "[diag] sample="
            f"{sample_idx} ref_answer_position={ref_pos} model_answer_position={model_pos} "
            f"ref_window={repr(tokenizer.decode(ref_ids[ref_start:ref_end]))} "
            f"model_window={repr(tokenizer.decode(ans_ids[ans_start:ans_end]))}"
        )


def read_json(file_path):
    """
    从指定路径读取JSON文件并返回对应的Python对象。
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            data = json.load(file)
            return data
    except Exception as e:
        print(f"读取JSON文件时出错: {e}")
        return None
IGNORE_INDEX = -100

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

DEFAULT_GSM8K_AUG_HF_ID = "zen-E/GSM8k-Aug"
DEFAULT_GSM8K_AUG_CACHE_DIR = "/data/yhao/hf_datasets_cache"


def resolve_gsm8k_aug_cache_dir() -> str:
    cache_dir = (
        os.environ.get("CODI_GSM8K_AUG_CACHE_DIR")
        or os.environ.get("HF_DATASETS_CACHE")
        or DEFAULT_GSM8K_AUG_CACHE_DIR
    )
    return os.path.expanduser(cache_dir)


def load_gsm8k_aug_dataset(split: str):
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    hf_id = os.environ.get("CODI_GSM8K_AUG_HF_ID", DEFAULT_GSM8K_AUG_HF_ID)
    cache_dir = resolve_gsm8k_aug_cache_dir()
    os.makedirs(cache_dir, exist_ok=True)
    logging.warning(f"Loading GSM8K-Aug from Hugging Face: {hf_id} [{split}], cache_dir={cache_dir}")
    return load_dataset(hf_id, split=split, cache_dir=cache_dir)


DEFAULT_TOKENIZED_CACHE_DIR = os.path.join(
    os.environ.get("CODI_CACHE_DIR", "/tmp"), "tokenized"
)


def _build_cache_key(**kwargs) -> str:
    """Build a deterministic hash from cache-relevant parameters."""
    raw = json.dumps(kwargs, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _try_load_tokenized_cache(cache_path: str):
    """Load cached tokenized data_dict from disk. Returns None on miss."""
    if not os.path.isfile(cache_path):
        return None
    try:
        logging.warning(f"Loading tokenized cache from {cache_path}")
        data_dict = torch.load(cache_path, map_location="cpu", weights_only=False)
        logging.warning(f"Tokenized cache loaded successfully ({len(data_dict.get('encoder_input_ids', []))} samples)")
        return data_dict
    except Exception as e:
        logging.warning(f"Failed to load tokenized cache: {e}, will re-tokenize")
        return None


def _save_tokenized_cache(cache_path: str, data_dict: dict):
    """Save tokenized data_dict to disk."""
    cache_dir = os.path.dirname(cache_path)
    os.makedirs(cache_dir, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=cache_dir, delete=False) as handle:
            temporary = handle.name
            torch.save(data_dict, handle)
        os.replace(temporary, cache_path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)
    logging.warning(f"Tokenized cache saved to {cache_path}")

class CustomTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _maybe_install_precise_codi_fsdp_wrap_policy(self)
        _maybe_install_precise_two_tower_fsdp_wrap_policy(self)
        _maybe_configure_uniform_decoder_fsdp(self)
        _maybe_force_fsdp_sync_each_microbatch(self)
        _maybe_prepare_fsdp_grad_norm_collective(self)
        self.profiler = None
        self.profile_steps = 4  # Profile for 10 steps
        self.profiling_started = False

    def create_optimizer(self):
        optimizer = super().create_optimizer()
        enabled = os.environ.get("CODI_OPTIMIZER_STATE_DIAG", "0").strip()
        if enabled not in {"0", "1"}:
            raise ValueError("CODI_OPTIMIZER_STATE_DIAG must be 0 or 1")
        if enabled == "0":
            return optimizer

        try:
            diag_steps = int(
                os.environ.get("CODI_OPTIMIZER_STATE_DIAG_STEPS", "1")
            )
        except ValueError as exc:
            raise ValueError(
                "CODI_OPTIMIZER_STATE_DIAG_STEPS must be a positive integer"
            ) from exc
        if diag_steps <= 0:
            raise ValueError(
                "CODI_OPTIMIZER_STATE_DIAG_STEPS must be a positive integer"
            )

        base_optimizer = getattr(optimizer, "optimizer", optimizer)
        if getattr(base_optimizer, "_codi_state_diag_installed", False):
            return optimizer

        original_step = base_optimizer.step
        step_calls = 0

        def log_cuda_memory(label):
            torch.cuda.synchronize()
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            logging.warning(
                "Optimizer diag rank=%s %s CUDA GiB: "
                "allocated=%.2f reserved=%.2f max_allocated=%.2f "
                "free=%.2f total=%.2f",
                os.environ.get("RANK", "unknown"),
                label,
                torch.cuda.memory_allocated() / 2**30,
                torch.cuda.memory_reserved() / 2**30,
                torch.cuda.max_memory_allocated() / 2**30,
                free_bytes / 2**30,
                total_bytes / 2**30,
            )

        def tensor_bytes(value):
            if isinstance(value, torch.Tensor):
                return value.numel() * value.element_size()
            if isinstance(value, dict):
                return sum(tensor_bytes(item) for item in value.values())
            if isinstance(value, (list, tuple)):
                return sum(tensor_bytes(item) for item in value)
            return 0

        def summarize_parameters():
            summaries = {}
            total_numel = 0
            total_bytes = 0
            grad_numel = 0
            for group_idx, group in enumerate(base_optimizer.param_groups):
                for parameter in group["params"]:
                    key = (
                        group_idx,
                        str(parameter.device),
                        str(parameter.dtype),
                        bool(parameter.requires_grad),
                        parameter.grad is not None,
                    )
                    values = summaries.setdefault(key, [0, 0, 0])
                    values[0] += 1
                    values[1] += parameter.numel()
                    values[2] += parameter.numel() * parameter.element_size()
                    total_numel += parameter.numel()
                    total_bytes += parameter.numel() * parameter.element_size()
                    if parameter.grad is not None:
                        grad_numel += parameter.grad.numel()
            logging.warning(
                "Optimizer diag rank=%s pre-step params: "
                "numel=%d bytes=%d grad_numel=%d state_entries=%d "
                "groups=%s",
                os.environ.get("RANK", "unknown"),
                total_numel,
                total_bytes,
                grad_numel,
                len(base_optimizer.state),
                summaries,
            )

        def summarize_state():
            summaries = {}
            total_bytes = 0
            for parameter, state in base_optimizer.state.items():
                for state_key, value in state.items():
                    key = (
                        str(state_key),
                        str(value.device)
                        if isinstance(value, torch.Tensor)
                        else type(value).__name__,
                        str(value.dtype)
                        if isinstance(value, torch.Tensor)
                        else "non_tensor",
                    )
                    values = summaries.setdefault(key, [0, 0, 0])
                    values[0] += 1
                    if isinstance(value, torch.Tensor):
                        values[1] += value.numel()
                    item_bytes = tensor_bytes(value)
                    values[2] += item_bytes
                    total_bytes += item_bytes
            logging.warning(
                "Optimizer diag rank=%s post-step state: "
                "entries=%d total_bytes=%d summaries=%s",
                os.environ.get("RANK", "unknown"),
                len(base_optimizer.state),
                total_bytes,
                summaries,
            )

        def step_with_diag(*args, **kwargs):
            nonlocal step_calls
            do_diag = step_calls < diag_steps
            step_calls += 1
            if do_diag:
                log_cuda_memory("pre-step")
                summarize_parameters()
            try:
                result = original_step(*args, **kwargs)
            except BaseException:
                if do_diag:
                    try:
                        log_cuda_memory("step-exception")
                    except BaseException:
                        logging.exception(
                            "Optimizer diagnostic failed while reporting "
                            "the original step exception"
                        )
                raise
            if do_diag:
                log_cuda_memory("post-step")
                summarize_state()
            return result

        base_optimizer.step = step_with_diag
        base_optimizer._codi_state_diag_installed = True
        logging.warning(
            "Installed optimizer-state diagnostics for %d step(s)", diag_steps
        )
        return optimizer
    
    def compute_loss(self, model, inputs, num_items_in_batch):
        _maybe_verify_precise_codi_fsdp_runtime(self, model)
        _maybe_verify_precise_two_tower_fsdp_runtime(self, model)
        _maybe_verify_uniform_decoder_fsdp_runtime(self, model)
        _maybe_prewarm_fsdp_grad_norm_collective(self, model)
        # Extract the global step from the optimizer
        step = self.state.global_step

        # Get total training steps
        batch_size = self.args.per_device_train_batch_size
        gradient_accumulation_steps = self.args.gradient_accumulation_steps
        num_epochs = self.args.num_train_epochs
        dataset_size = len(self.train_dataset)

        effective_batch_size = batch_size * self.args.world_size * gradient_accumulation_steps
        total_steps = ceil(dataset_size / effective_batch_size) * num_epochs

        # Add the step information to the inputs dictionary
        inputs["step_ratio"] = step / total_steps
        inputs["step"] = step
        
        # # Start profiling after 10 steps for 10 steps
        # if step == 1 and not self.profiling_started:
        #     self.profiler = profile(
        #         activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        #         record_shapes=True,
        #         profile_memory=True,
        #         with_stack=True,
        #         on_trace_ready=self._save_trace
        #     )
        #     self.profiler.__enter__()
        #     self.profiling_started = True
        #     print(f"\n{'='*80}\nStarting profiling at step {step}\n{'='*80}\n")
        
        # # Call the model's forward method with profiling
        # with record_function("model_forward"):
        #     outputs = model(**inputs)
        
        outputs = model(**inputs)
        loss = outputs["loss"]
        
        # Stop profiling after profile_steps
        # if self.profiling_started and step >= 1 + self.profile_steps:
        #     self.profiler.__exit__(None, None, None)
        #     self.profiling_started = False
        #     print(f"\n{'='*80}\nProfiling completed at step {step}\n{'='*80}\n")
        
        loss_for_log = loss.detach() if isinstance(loss, torch.Tensor) else loss
        if step % self.args.logging_steps == 0:
            logs = {
                "loss": _to_scalar(loss_for_log),
                "ce_loss": _to_scalar(outputs.get("ce_loss")),
                "distill_loss": _to_scalar(outputs.get("distill_loss")),
                "distill_loss_raw": _to_scalar(outputs.get("distill_loss_raw")),
                "ref_ce_loss": _to_scalar(outputs.get("ref_ce_loss")),
                "explain_loss": _to_scalar(outputs.get("explain_loss")),
                "explain_loss_raw": _to_scalar(outputs.get("explain_loss_raw")),
                "decoder_tokens_mean": _to_scalar(outputs.get("decoder_tokens_mean")),
                "decoder_tokens_max": _to_scalar(outputs.get("decoder_tokens_max")),
                "decoder_label_tokens_mean": _to_scalar(outputs.get("decoder_label_tokens_mean")),
                "decoder_label_tokens_max": _to_scalar(outputs.get("decoder_label_tokens_max")),
                "decoder_effective_steps": _to_scalar(outputs.get("decoder_effective_steps")),
                "trajectory_loss": _to_scalar(outputs.get("trajectory_loss")),
                "acceleration_loss": _to_scalar(outputs.get("acceleration_loss")),
                "action_loss": _to_scalar(outputs.get("action_loss")),
                "geodesic_loss": _to_scalar(outputs.get("geodesic_loss")),
                "rank_diversity_loss": _to_scalar(outputs.get("rank_diversity_loss")),
            }
            if not hasattr(self, "is_global_zero") or self.is_global_zero:
                self.log(logs)
        #"ce_loss": ce_loss_total, "mse_loss": mse_loss_total, "ref_ce_loss": ref_ce_loss
        # if step % self.args.logging_steps == 0:
        #     self.log({"loss": loss.item(), "ce_loss": outputs["ce_loss"], "distill_loss": outputs["distill_loss"], "ref_ce_loss": outputs["ref_ce_loss"],})

        return loss
    
    def _save_trace(self, prof):
        """Callback to save profiling results"""
        output_dir = self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Save Chrome trace for visualization
        trace_path = os.path.join(output_dir, "profiler_trace.json")
        prof.export_chrome_trace(trace_path)
        print(f"Profiler trace saved to: {trace_path}")
        print("You can view it at chrome://tracing in Chrome browser\n")
        
        # Print summary table
        print("\n" + "="*100)
        print("PROFILER SUMMARY - Top operations by CUDA time")
        print("="*100)
        print(prof.key_averages().table(
            sort_by="cuda_time_total",
            row_limit=20
        ))
        
        # Save summary to file
        summary_path = os.path.join(output_dir, "profiler_summary.txt")
        with open(summary_path, "w") as f:
            f.write("="*100 + "\n")
            f.write("PROFILER SUMMARY - Top operations by CUDA time\n")
            f.write("="*100 + "\n")
            f.write(prof.key_averages().table(
                sort_by="cuda_time_total",
                row_limit=50
            ))
            f.write("\n\n" + "="*100 + "\n")
            f.write("PROFILER SUMMARY - Top operations by CPU time\n")
            f.write("="*100 + "\n")
            f.write(prof.key_averages().table(
                sort_by="cpu_time_total",
                row_limit=50
            ))
        print(f"Profiler summary saved to: {summary_path}")
        print("="*100 + "\n")

    def log(self, logs, start_time=None):
        if self.state.global_step is not None:
            for k, v in logs.items():
                super().log({k: v})


class PeriodicTestCallback(TrainerCallback):
    """在保存检查点之后，原地（同进程、同模型）跑一次测评。

    设计要点（参考 Coconut/run.py 的进程内评测）：
      - 不 fork 子进程：避免显存翻倍；用 `torch.no_grad()` + `model.eval()`，
        evaluation 期间不存 activation，新增显存只有少量 KV cache。
      - 只在 rank0 执行 evaluator，其它 rank 在 `dist.barrier()` 等待，
        避免后续训练 step 在 NCCL 集合通信处死锁。
      - 每个 checkpoint 作为 ResultsManager 中独立的 model_name 行写入，
        所有 checkpoint 共享同一个 result_dir，自动累加到
        `<result_dir>/summary/all_results.csv` 和 `comparison_matrix.csv`。
    """

    def __init__(self, model_args, data_args, training_args):
        # 缓存配置，避免训练参数被 mutate 后影响评测
        self.model_args = copy.deepcopy(model_args)
        self.data_args = copy.deepcopy(data_args)
        self.training_args_snapshot = copy.deepcopy(training_args)
        self._left_tokenizer = None  # lazy init on rank0
        self._results_manager = None
        self._evaluator = None
        # 解析评测数据集列表
        raw_datasets = getattr(training_args, "periodic_test_datasets", "") or ""
        self.eval_datasets = [d for d in raw_datasets.split() if d]
        if not self.eval_datasets:
            self.eval_datasets = ["gsm8k"]
        # 结果目录
        self.result_dir = getattr(training_args, "periodic_test_result_dir", "") or ""
        if not self.result_dir:
            self.result_dir = os.path.join(training_args.output_dir, "eval_results")

    def _ensure_left_tokenizer(self):
        if self._left_tokenizer is not None:
            return self._left_tokenizer
        tk = load_tokenizer_with_fallback(
            self.model_args.model_name_or_path,
            token=self.model_args.token,
            cache_dir=self.training_args_snapshot.cache_dir,
            model_max_length=self.training_args_snapshot.model_max_length,
            padding_side="left",
            use_fast=False,
        )
        if tk.pad_token_id is None:
            tk.add_special_tokens({"pad_token": "[PAD]"})
        self._left_tokenizer = tk
        return tk

    def _is_dist(self):
        try:
            import torch.distributed as dist
            return dist.is_available() and dist.is_initialized()
        except Exception:
            return False

    def _barrier(self):
        if self._is_dist():
            import torch.distributed as dist
            dist.barrier()

    def on_save(self, args, state, control, **kwargs):
        if not getattr(args, "run_test_on_save", False):
            return control

        trainer = kwargs.get("trainer")  # 通常为 None；仅作可选日志通道
        model = kwargs.get("model")
        if model is None and trainer is not None:
            model = trainer.model
        if model is None:
            logging.warning("[PeriodicTest] 无法拿到 model，跳过本次评测。")
            return control

        # 让所有 rank 释放可能的临时显存，再 barrier 同步
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        self._barrier()

        is_rank0 = (not self._is_dist()) or (state.is_world_process_zero if hasattr(state, "is_world_process_zero") else True)

        if is_rank0:
            try:
                # 延迟导入，避免训练阶段就引入测试栈
                from test_multi_dataset import MultiDatasetEvaluator, ResultsManager

                # 解包 DDP/FSDP
                unwrapped = model.module if hasattr(model, "module") else model

                # 构造 evaluator（首次）
                if self._evaluator is None:
                    self._evaluator = MultiDatasetEvaluator(self.model_args, self.training_args_snapshot)
                if self._results_manager is None:
                    os.makedirs(self.result_dir, exist_ok=True)
                    self._results_manager = ResultsManager(self.result_dir)

                left_tokenizer = self._ensure_left_tokenizer()
                ckpt_tag = f"{self.training_args_snapshot.expt_name}__step_{state.global_step}"
                self._evaluator.attach_external_model(unwrapped, left_tokenizer, model_name=ckpt_tag)

                was_training = unwrapped.training
                unwrapped.eval()

                eval_batch_size = int(getattr(self.training_args_snapshot, "periodic_test_batch_size", 1) or 1)

                for ds in self.eval_datasets:
                    try:
                        result = self._evaluator.evaluate_dataset(ds, batch_size=eval_batch_size, save_latents=False)
                        self._results_manager.save_run_results(
                            model_name=ckpt_tag,
                            dataset=ds,
                            run_id=0,
                            predictions=result["predictions"],
                            accuracy=result["accuracy"],
                            questions=result["questions"],
                            answers=result["answers"],
                            trajectory_stats=result.get("trajectory_stats"),
                            latents=None,
                            elapsed_time=result.get("elapsed_time"),
                            token_stats=result.get("token_stats"),
                            raw_outputs=None,
                        )
                        # 写一行 trainer 日志，方便 tensorboard 追踪
                        try:
                            if trainer is not None:
                                trainer.log({f"eval/{ds}_acc": float(result["accuracy"]), f"eval/{ds}_step": state.global_step})
                        except Exception:
                            pass
                    except Exception as exc:
                        logging.warning(f"[PeriodicTest] 数据集 {ds} 评测失败: {exc}")
                        import traceback; traceback.print_exc()

                # 累积汇总（每次都重写 summary，方便随时查看）
                try:
                    self._results_manager.finalize()
                except Exception as exc:
                    logging.warning(f"[PeriodicTest] finalize 失败: {exc}")

                if was_training:
                    unwrapped.train()
            except Exception as exc:
                logging.warning(f"[PeriodicTest] 评测整体失败 step={state.global_step}: {exc}")
                import traceback; traceback.print_exc()

        # 评测完成后再次 empty_cache + barrier，确保其它 rank 不会先一步进入下一个 train step
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        self._barrier()
        return control

def _tokenize_fn(strings: Sequence[str], tokenizer: transformers.PreTrainedTokenizer) -> Dict:
    """Tokenize a list of strings."""
    tokenized_list = [
        tokenizer(
            text,
            return_tensors="pt",
            padding="longest",
            max_length=256,#training_args.model_max_length,
            truncation=True,
            return_attention_mask=False
        )
        for text in strings
    ]
    input_ids = labels = [tokenized.input_ids[0] for tokenized in tokenized_list]
    input_ids_lens = labels_lens = [
        tokenized.input_ids.ne(tokenizer.pad_token_id).sum().item() for tokenized in tokenized_list
    ]
    return dict(
        input_ids=input_ids,
        labels=labels,
        input_ids_lens=input_ids_lens,
        labels_lens=labels_lens,
    )

def extract_answer_number(sentence: str) -> float:
    sentence = sentence.replace(',', '')
    pred = [s for s in re.findall(r'-?\d+\.?\d*', sentence)]
    if not pred:
        return float('inf')
    segment = [sentence]
    if len(segment) > 1:
        pred_answer = segment[1]
        pred_answer = [s for s in re.findall(r'-?\d+\.?\d*', pred_answer)]
        if len(pred_answer) > 0:
            pred_answer = pred_answer[0]
        else:
            pred_answer = float(pred[-1])
    else:
        # use the last number as the answer
        pred_answer = float(pred[-1])

    if isinstance(pred_answer, str):
        try:
            pred_answer = float(pred_answer)
        except ValueError as e:
            pred_answer = float('inf')
    return pred_answer

def train():
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    # Trainer seeds too late for the random LoRA, projector, and added token rows.
    transformers.set_seed(training_args.seed)

    ##########################
    #       Peft Model       #
    ##########################
    if model_args.lora_init:
        task_type = TaskType.CAUSAL_LM
        if any(name in model_args.model_name_or_path.lower() for name in ["llama", "mistral", "falcon", "qwen"]):
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]
        elif any(name in model_args.model_name_or_path.lower() for name in ["phi"]):
            target_modules = ["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"]
        elif any(name in model_args.model_name_or_path.lower() for name in ["gpt2", "gsm-cot"]):
            target_modules = ["c_attn", "c_proj", 'c_fc']
        else:
            raise ValueError(f"Only support LLAMA, Mistral, Falcon, Phi-2, but got {model_args.model_name_or_path}.")
        
        lora_config = LoraConfig(
            task_type=task_type,
            inference_mode=False,
            r=model_args.lora_r,
            lora_alpha=model_args.lora_alpha,
            lora_dropout=0.1,
            target_modules=target_modules,
            init_lora_weights=True,
        )

    # import pdb; pdb.set_trace()
    model = CODI(model_args, training_args, lora_config)
    model = _maybe_precast_fsdp1_params(model)
    tokenizer = load_tokenizer_with_fallback(
            model_args.model_name_or_path,
            token=model_args.token,
            cache_dir=training_args.cache_dir,
            model_max_length=training_args.model_max_length,
            padding_side="right",
            use_fast=False,
        )

    if tokenizer.pad_token_id is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        tokenizer.pad_token_id = model.pad_token_id
        if tokenizer.pad_token_id is None: # error handling
            tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids('[PAD]')

    def get_answer_token_position(tokens, answer_prompts, tokenizer):
        #answer_prompt = torch.tensor([464, 3280, 318, 25])
        # import pdb; pdb.set_trace()
        try:
            match_indices = (tokens.unfold(0, len(answer_prompts[0]), 1) == answer_prompts[0]).all(dim=1).nonzero(as_tuple=True)[0].item()
            answer_token_id = match_indices + len(answer_prompts[0])
            return answer_token_id
        except Exception:
            breakpoint()
        
    # def get_steps_

    def preprocess(
        sources: Sequence[str], 
        targets: Sequence[str], 
        answers: Sequence[str],
        tokenizer: transformers.PreTrainedTokenizer, 
        bot_id: int,
        eot_id: int,
    ) -> Dict:
        print("Tokenizing inputs... This may take some time...")
        sources_id = _tokenize_fn(sources, tokenizer)["input_ids"]
        cot_id = _tokenize_fn(targets, tokenizer)["input_ids"]
        answers_id = _tokenize_fn(answers, tokenizer)["input_ids"]

        # add eos token to accomodate pretrained model's format
        if not training_args.remove_eos:
            sources_id = [torch.tensor(x.numpy().tolist() + [tokenizer.eos_token_id], dtype=torch.long) for x in sources_id]
            cot_id = [torch.tensor(x.numpy().tolist() + [tokenizer.eos_token_id], dtype=torch.long) for x in cot_id]
        answers_id = [torch.tensor(x.numpy().tolist() + [tokenizer.eos_token_id], dtype=torch.long) for x in answers_id]

        if cot_id[0][0] == tokenizer.bos_token_id:
            cot_id = [x[1:] for x in cot_id]
            answers_id = [x[1:] for x in answers_id]

        ref_input_ids = [torch.cat([x, y, z]).to(torch.long) for x, y, z in zip(sources_id, cot_id, answers_id)]
        ref_labels = []
        for x, y in zip(ref_input_ids, sources_id):
            z = x.clone()
            z[:len(y)] = -100
            ref_labels.append(z)
        
        # add eot to source
        sources_id = [torch.tensor(x.numpy().tolist() + [bot_id], dtype=torch.long) for x in sources_id]
        # add eot and eos
        if training_args.remove_eos:
            answers_id = [torch.tensor([eot_id] + x.numpy().tolist(), dtype=torch.long) for x in answers_id]
        else:
            answers_id = [torch.tensor([eot_id, tokenizer.eos_token_id] + x.numpy().tolist(), dtype=torch.long) for x in answers_id]

        answer_prompts = [torch.tensor(tokenizer.encode("The answer is:")), torch.tensor(tokenizer.encode("The next step result is:"))]
        if answer_prompts[0][0] == tokenizer.bos_token_id: # remove the bos
            answer_prompts[0] = answer_prompts[0][1:]
            answer_prompts[1] = answer_prompts[1][1:]
        # import pdb; pdb.set_trace()
        ref_answer_position = [get_answer_token_position(x, answer_prompts, tokenizer) for i, x in enumerate(ref_input_ids)]
        model_answer_position = [get_answer_token_position(x, answer_prompts, tokenizer) for x in answers_id]

        _print_debug_answer_windows(
            {
                "ref_input_ids": ref_input_ids,
                "decoder_input_ids": answers_id,
                "ref_answer_position": ref_answer_position,
                "model_answer_position": model_answer_position,
            },
            tokenizer,
            _debug_sample_count(),
        )

        ref_eos_position = [len(x)-1 for x in ref_input_ids]
        model_eos_position = [len(x)-1 for x in answers_id]
        return dict(encoder_input_ids=sources_id, decoder_input_ids=answers_id, ref_input_ids=ref_input_ids, labels=answers_id, \
                    ref_answer_position=ref_answer_position, model_answer_position=model_answer_position, \
                        ref_eos_position=ref_eos_position, model_eos_position=model_eos_position, ref_labels=ref_labels)


    class SupervisedDataset(Dataset):
        QUESTION_PROMPT = "\nAnswer the above question. First think step by step and then answer the final number.\n"
        QUESTION_DA_PROMPT = "\nAnswer the above question. Answer the final number directly in one number.\n"
        def __init__(self, data_name, raw_data, tokenizer, bot, eot):
            super(SupervisedDataset, self).__init__()

            self.data_name = data_name

            # --- tokenized cache logic ---
            cache_dir = os.environ.get("CODI_TOKENIZED_CACHE_DIR", DEFAULT_TOKENIZED_CACHE_DIR)
            cache_key = _build_cache_key(
                data_name=data_name,
                model=model_args.model_name_or_path,
                bot=bot, eot=eot,
                max_token_num=training_args.max_token_num,
                include_last_cot=training_args.include_last_cot,
                remove_eos=training_args.remove_eos,
                exp_mode=training_args.exp_mode,
                exp_data_num=training_args.exp_data_num if training_args.exp_mode else 0,
            )
            cache_path = os.path.join(cache_dir, f"{data_name}_{cache_key}.pt")

            cached = _try_load_tokenized_cache(cache_path)
            if cached is not None:
                self.data_dict = cached
                self.keys = list(self.data_dict.keys())
                _print_debug_answer_windows(self.data_dict, tokenizer, _debug_sample_count())
                return
            # --- end cache check ---

            logging.warning("Formatting inputs...")
            questions, cots, answers = [], [], []
            num_ops_list = []
            operators = ["+", "-", "*", "/"]

            token_nums = []
            # import pdb; pdb.set_trace()
            # raw_data = read_json('/mnt/shared-storage-user/weixilin/MLLM/coconut/data/gsm_train_clean.json')         
            if raw_data is None:
                raise ValueError(f"raw_data must not be None for dataset: {self.data_name}")

            for num_iter, example in tqdm(enumerate(raw_data)):
                if training_args.exp_mode and num_iter > training_args.exp_data_num:
                    break
                
                # coin_flip 数据集使用 query 字段而不是 question 字段，需要先处理
                # 必须放在访问 example['question'] 或检查 example['cot'] 之前
                if "coin_flip" in self.data_name:
                    question = example['query'].strip() + '\n'
                    cot = example.get('reasoning', example.get('condensed_reasoning', '')).strip() + "\n"
                    answer = f"The answer is: {str(example['answer']).strip()}"
                    
                    # avoid OOM: remove very long data
                    token_num = len(tokenizer.encode(question + " " + cot + " " + answer))
                    if token_num > training_args.max_token_num: 
                        continue
                    questions.append(question)
                    cots.append(cot)
                    answers.append(answer)
                    continue
                
                # multiarith 和 svamp 数据集使用 query/reasoning/answer 字段
                # 必须放在访问 example['question'] 或检查 example['cot'] 之前
                if "multiarith" in self.data_name or "svamp" in self.data_name:
                    question = example['query'].strip() + '\n'
                    cot = example.get('reasoning', example.get('full_answer', '')).strip() + "\n"
                    answer = f"The answer is: {str(example['answer']).strip()}"
                    
                    # avoid OOM: remove very long data
                    token_num = len(tokenizer.encode(question + " " + cot + " " + answer))
                    if token_num > training_args.max_token_num: 
                        continue
                    questions.append(question)
                    cots.append(cot)
                    answers.append(answer)
                    continue
                
                # 其他数据集的 cot 字段处理
                if 'cot' not in example: 
                    example['cot'] = example['steps']
                    example['cot'] = ' '.join(example['cot'])
                
                question = f"{example['question']}"
                if "icot" in self.data_name and "full" in self.data_name: # icot-full (GSM8k-Aug-NL)
                    # bad data
                    if example.get("answer") is None or (example.get("response") is None and example.get("cot") is None):
                        continue
                    
                    # avoid OOM: remove very long data
                    token_num = len(tokenizer.encode(example["question"] + example["cot"] + example["answer"]))
                    if token_num > training_args.max_token_num:
                        continue
 
                    cot = f"{example['cot']}".split(". ")
                    if not (training_args.include_last_cot):
                        cot = cot[:-1]
                    answer = f"The answer is: {example['answer'].split(' ')[-1]}"
                    answer = answer.replace("####", "")
                    questions.append(question)
                    cots.append(". ".join(cot)+".\n")
                    answers.append(answer)
                elif "icot" in self.data_name: # icot (GSM8k-Aug)
                    # avoid OOM: remove very long data
                    token_num = len(tokenizer.encode(example["question"] + example["cot"] + example["answer"]))
                    if token_num > training_args.max_token_num:
                        continue

                    cot = f"{example['cot']}".split(" ")
                    if not training_args.include_last_cot:
                        cot = cot[:-1]

                    answer = example['answer'].split(' ')[-1]

                    # keep the historical safeguard used by the old icot pipeline
                    if not answer or not answer[0].isdigit():
                        continue

                    answer = f"The answer is: {answer}"
                    answer = answer.replace("####", "")
                    questions.append(question)
                    cots.append(" ".join(cot))
                    answers.append(answer)
                elif "commonsense" in self.data_name or "strategy" in self.data_name:
                    question = example['question'].strip() + '\n'
                    cot = example['cot'].strip() + "\n"
                    answer = f"The answer is: {str(example['answer']).strip()}"
                    
                    # avoid OOM: remove very long data
                    token_num = len(tokenizer.encode(question + " " + cot + " " + answer))
                    if token_num > training_args.max_token_num: 
                        continue
                    questions.append(question)
                    cots.append(cot)
                    answers.append(answer)
                elif "prontoqa" in data_args.data_name:
                    question = example['question'].strip() + '\n'
                    cot = '\n'.join(example['steps'][:-1]) + "\n"
                    answer = f"The answer is: {str(example['answer']).strip()}"
                    
                    # avoid OOM: remove very long data
                    token_num = len(tokenizer.encode(question + " " + cot + " " + answer))
                    if token_num > training_args.max_token_num: 
                        continue
                    questions.append(question)
                    cots.append(cot)
                    answers.append(answer)
                else:
                    raise NotImplementedError
            if training_args.exp_mode:
                questions = questions[:training_args.exp_data_num]
                cots = cots[:training_args.exp_data_num]
                answers = answers[:training_args.exp_data_num]
            
            print(f"{len(cots)} data in total...")
            logging.warning("Tokenizing inputs... This may take some time...")

            self.data_dict = preprocess(questions, cots, answers, tokenizer, bot, eot)
            self.keys = list(self.data_dict.keys())

            # save to cache for next run
            _save_tokenized_cache(cache_path, self.data_dict)


        def __len__(self):
            return len(self.data_dict["encoder_input_ids"])

        def __getitem__(self, i) -> Dict[str, torch.Tensor]:
            return {key: self.data_dict[key][i] for key in self.keys}

    @dataclass
    class DataCollatorForSupervisedDataset(object):
        """Collate examples for supervised fine-tuning."""
        tokenizer: transformers.PreTrainedTokenizer

        def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
            encoder_input_ids, decoder_input_ids, ref_input_ids, labels, ref_answer_position, model_answer_position, ref_labels= \
                tuple([instance[key] for instance in instances] for key in ("encoder_input_ids", "decoder_input_ids", "ref_input_ids", "labels", "ref_answer_position", "model_answer_position", "ref_labels"))
        
            # pad left
            reversed_input_ids = [seq.flip(0) for seq in encoder_input_ids]
            encoder_input_ids = torch.nn.utils.rnn.pad_sequence(reversed_input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id).flip(1)
            
            # pad
            ref_input_ids = torch.nn.utils.rnn.pad_sequence(ref_input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id)
            ref_labels = torch.nn.utils.rnn.pad_sequence(ref_labels, batch_first=True, padding_value=IGNORE_INDEX) 

            decoder_input_ids = torch.nn.utils.rnn.pad_sequence(decoder_input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id)
            labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)
          
            return dict(
                encoder_input_ids=encoder_input_ids,
                decoder_input_ids=decoder_input_ids,
                ref_input_ids=ref_input_ids,
                labels=labels,
                encoder_attention_mask=encoder_input_ids.ne(self.tokenizer.pad_token_id),
                ref_answer_position=torch.tensor(ref_answer_position, dtype=torch.long),
                model_answer_position=torch.tensor(model_answer_position, dtype=torch.long),
                ref_attention_mask=ref_input_ids.ne(self.tokenizer.pad_token_id),
                ref_labels=ref_labels,
            )

    def make_supervised_data_module(tokenizer, data_args) -> Dict:
        """Make dataset and collator for supervised fine-tuning."""
        logging.warning("Downloading Data")
        if "icot" in data_args.data_name:
            dataset = load_gsm8k_aug_dataset(split="train")
            train_dataset = SupervisedDataset(data_name=data_args.data_name, raw_data=dataset, tokenizer=tokenizer, bot=model.bot_id, eot=model.eot_id)
            data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
            return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)
        elif "strategy" in data_args.data_name:
            dataset = load_dataset("zen-E/StrategyQA_CoT_GPT4o")["train"]
            train_dataset = SupervisedDataset(data_name=data_args.data_name, raw_data=dataset, tokenizer=tokenizer, bot=model.bot_id, eot=model.eot_id)
            data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
            return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)
        elif "commonsense" in data_args.data_name:
            dataset = load_dataset("zen-E/CommonsenseQA-GPT4omini")["train"]
            train_dataset = SupervisedDataset(data_name=data_args.data_name, raw_data=dataset, tokenizer=tokenizer, bot=model.bot_id, eot=model.eot_id)
            data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
            return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)
        elif "prontoqa" in data_args.data_name:
            prontoqa_path = os.environ.get('CODI_PRONTOQA_PATH', '/home/ubuntu/coconut/data/prontoqa_train.json')
            with open(prontoqa_path) as f:
                dataset = json.load(f)
            train_dataset = SupervisedDataset(data_name=data_args.data_name, raw_data=dataset, tokenizer=tokenizer, bot=model.bot_id, eot=model.eot_id)
            data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
            return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)
        elif "coin_flip" in data_args.data_name:
            # coin_flip 数据集从本地 JSON 文件加载
            coin_flip_path = os.environ.get('CODI_COIN_FLIP_PATH', './local_datasets/coin_flip/train_42.json')
            with open(coin_flip_path) as f:
                dataset = json.load(f)
            train_dataset = SupervisedDataset(data_name=data_args.data_name, raw_data=dataset, tokenizer=tokenizer, bot=model.bot_id, eot=model.eot_id)
            data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
            return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)
        elif "multiarith" in data_args.data_name:
            # multiarith 数据集从本地 JSON 文件加载
            multiarith_path = os.environ.get('CODI_MULTIARITH_PATH', './local_datasets/multiarith/train_42.json')
            with open(multiarith_path) as f:
                dataset = json.load(f)
            train_dataset = SupervisedDataset(data_name=data_args.data_name, raw_data=dataset, tokenizer=tokenizer, bot=model.bot_id, eot=model.eot_id)
            data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
            return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)
        elif "svamp" in data_args.data_name:
            # svamp 数据集从本地 JSON 文件加载
            svamp_path = os.environ.get('CODI_SVAMP_PATH', './local_datasets/svamp/train_42.json')
            with open(svamp_path) as f:
                dataset = json.load(f)
            train_dataset = SupervisedDataset(data_name=data_args.data_name, raw_data=dataset, tokenizer=tokenizer, bot=model.bot_id, eot=model.eot_id)
            data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
            return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)
        else:
            raise NotImplementedError(f"Dataset {data_args.data_name} is not supported.")

    training_args.output_dir = os.path.join(
        training_args.output_dir,
        training_args.expt_name,
        model_args.model_name_or_path.split('/')[-1],
        f"ep_{int(training_args.num_train_epochs)}",
        f"lr_{training_args.learning_rate}",
        f"seed_{training_args.seed}",
    )

    data_module = make_supervised_data_module(tokenizer=tokenizer, data_args=data_args)
    callbacks = []
    if getattr(training_args, "run_test_on_save", False):
        callbacks.append(PeriodicTestCallback(model_args, data_args, training_args))
    trainer = CustomTrainer(model=model, tokenizer=tokenizer, args=training_args, callbacks=callbacks, **data_module)
    resume_from_checkpoint = _resolve_resume_from_checkpoint(training_args.output_dir)
    if resume_from_checkpoint is not None:
        print(f"Resuming Trainer state from checkpoint: {resume_from_checkpoint}")
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    # to avoid the error of saving the model
    #if "llama" in model_args.model_name_or_path:
    #    trainer.model.codi.model.model.embed_tokens.weight = torch.nn.Parameter(model.codi.model.lm_head.weight.clone())
    #if "gpt2" in model_args.model_name_or_path:
    #    trainer.model.codi.transformer.wte.weight = torch.nn.Parameter(model.codi.lm_head.weight.clone())
    #if "qwen" in model_args.model_name_or_path.lower():
    #    trainer.model.codi.base_model.model.model.embed_tokens.weight = torch.nn.Parameter(model.codi.base_model.model.lm_head.weight.clone())

    trainer.save_state()
    trainer.save_model(output_dir=training_args.output_dir)


if __name__ == "__main__":
    train()
