import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig, GPTNeoXForCausalLM
import logging
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from dataclasses import dataclass, field
from typing import Optional
from peft import (
    get_peft_model,
    PeftModel,
    PeftConfig
)
from torch.nn.functional import gelu
import math
from safetensors.torch import load_file
from transformers.modeling_outputs import ModelOutput
import random
import copy
from torch.amp import autocast
from typing import List, Sequence, Iterable, Union, Optional
from src.quadratic_center_loss import QuadraticCenterLoss
from src.trajectory_consistency import TrajectoryConsistencyLoss
from src.trajectory_acceleration import TrajectoryAccelerationLoss
from src.trajectory_action import TrajectoryActionLoss
from src.trajectory_geodesic import TrajectoryGeodesicDeviationLoss
from src.rank_diversity import RankDiversityLoss
from src.tokenizer_utils import load_tokenizer_with_fallback
from torch.profiler import record_function
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="mistralai/Mistral-7B-Instruct-v0.2")
    separate_decoder_name: str = field(default="")
    lora_r: int = field(default=128, metadata={"help": "lora rank"})
    lora_dropout: float = field(default=0.05, metadata={"help": "lora dropout"})
    full_precision: bool = field(default=True, metadata={"help": "whether use int4 for the base model"})
    use_decoder: bool = field(default=False, metadata={"help": 'use decoder'})
    decoder_path: str = field(default=None) 
    soft_weight: float = field(default=None, metadata={"help": "soft weight"})
    save_ablation: bool = field(
        default=False,
        metadata={"help": "Save ablation results. Only True when specified in command line."},
    )
    train: bool = field(
        default=True,
        metadata={
            "help": "if true, the model ckpt will be initialized for training; else, it's for inference"
        },
    )
    lora_init: bool = field(
        default=False,
        metadata={"help": "True: Use zero and gaussian initialization; False: Load adapters from LoftQ in HF hub."},
    )
    token: Optional[str] = field(
        default=None,
        metadata={"help": "HF token to access to private models, e.g., meta-llama"},
    )
    adapter_name_or_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the LoRA adapter. Used in evaluation or resuming from the checkpoint."},
    )
    lora_alpha: int = field(
        default=16,
        metadata={"help": "LoftQ does not require this config. Used for QLoRA."},
    )
    ckpt_dir: Optional[str] = field(default=None, metadata={"help": "checkpoint dir for inference."})

@dataclass
class DataArguments:
    data_name: str = field(
        default=None, metadata={"help": "Path to the training data."}
    )
    debug_data: bool = field(
        default=False,
        metadata={
            "help": "Enable debug dataset to quickly verify the training process"
        },
    )
    batch_size: int = field(default=1, metadata={"help": "batch size during inference"})

@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(
        default=28000,
        metadata={
            "help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    restore_from: str = field(
        default="",
        metadata={
            "help": "The checkpoint that should be restored from for fine-tuning"
        },
    )
    per_device_train_batch_size: int = field(
        default=1,
    )
    per_device_eval_batch_size: int = field(
        default=1,
    )
    expt_name: str = field(
        default="default",
        metadata={"help": "Experiment name"},
    )
    icot_train_path: str = field(default="", metadata={"help":"The training data path (deprecated, use env var CODI_GSM8K_AUG_PATH instead)"})
    num_latent: int = field(default=5, metadata={"help": "The number of latent for training or inference."})
    use_lora: bool = field(default=True, metadata={"help": "Use lora or not."})
    greedy: bool = field(default=False, metadata={"help": "Greedy decoding during inference."})
    exp_mode: bool = field(default=False, metadata={"help": "Use partial number of data. for debugging."})
    exp_data_num: int = field(default=10000, metadata={"help": "The number of data used in exp mode"}) 
    use_prj: bool = field(default=False, metadata={"help": "Use a prj module after the llm for latent generation."}) 
    prj_dim: int = field(default=2048, metadata={"help": "The hidden dim of the projection module."})
    prj_dropout: float = field(default=0.0, metadata={"help": "Dropout ratio of the projection module."})
    prj_no_ln: bool = field(default=False, metadata={"help": "Remove the Layer Norm layer for the projection module."})
    distill_loss_div_std: bool = field(default=False, metadata={"help": "Divide the distillation loss by a std for normallisation."})
    distill_loss_type: str = field(default="smooth_l1", metadata={"help": "Specify the distillation loss. Use smoothL1 by default."})
    distill_loss_factor: float = field(default=1.0, metadata={"help": "A multiplier of the distillation loss."})
    explain_loss_factor: float = field(default=1.0, metadata={"help": "A multiplier of the explain loss."})
    ref_loss_factor: float = field(default=1.0, metadata={"help": "A multiplier of the distillation loss."})
    inf_latent_iterations: int = field(default=1, metadata={"help": ""})
    inf_num_iterations: int = field(default=5, metadata={"help": "Run multiple times during inference"})
    latent_stats_only: bool = field(default=False, metadata={"help": "Only compute latent trajectory statistics/losses during evaluation and skip answer decoding."})
    remove_eos: bool = field(default=False, metadata={"help": "Do not add <eos> as a delimiter to split QA."})
    print_ref_model_stats: bool = field(default=False, metadata={"help": "Print some stats for the teacher task."})
    include_last_cot: bool = field(default=False, metadata={"help": "Include the last CoT step in the training data."})
    fix_attn_mask: bool = field(default=False, metadata={"help": "Correct a bug about attention mask."})
    log_full: bool = field(default=False, metadata={"help": "Log all losses."})
    print_loss: bool = field(default=False)
    max_token_num: int = field(default=1000, metadata={"help": "Limit the longest data to avoid OOM."})
    use_trajectory_consistency: bool = field(default=False, metadata={"help": "Use trajectory consistency loss based on Fréchet mean."})
    trajectory_loss_type: str = field(default="sircl", metadata={"help": "Trajectory center loss type: 'sircl', 'linear_center', or 'quadratic_center'."})
    trajectory_space_type: str = field(default="euclidean", metadata={"help": "Space type for trajectory consistency: 'euclidean' or 'hyperbolic'."})
    trajectory_radius_threshold: float = field(default=2.0, metadata={"help": "Radius threshold for trajectory consistency loss."})
    trajectory_loss_factor: float = field(default=0.1, metadata={"help": "A multiplier of the trajectory consistency loss."})
    trajectory_curvature: float = field(default=-1.0, metadata={"help": "Curvature constant for hyperbolic space (typically -1.0)."})
    use_trajectory_acceleration: bool = field(default=False, metadata={"help": "Use second-order smoothness (acceleration) loss."})
    trajectory_max_acceleration: float = field(default=1.0, metadata={"help": "Max acceleration magnitude for smoothness loss."})
    trajectory_acceleration_loss_factor: float = field(default=0.1, metadata={"help": "A multiplier of the acceleration smoothness loss."})
    use_trajectory_action: bool = field(default=False, metadata={"help": "Use least action (path energy) loss."})
    trajectory_action_lambda_energy: float = field(default=1.0, metadata={"help": "Weight for kinetic energy term."})
    trajectory_action_lambda_length: float = field(default=0.1, metadata={"help": "Weight for potential energy term."})
    trajectory_action_loss_factor: float = field(default=0.1, metadata={"help": "A multiplier of the least action loss."})
    use_trajectory_geodesic: bool = field(default=False, metadata={"help": "Use geodesic deviation loss."})
    trajectory_geodesic_loss_factor: float = field(default=0.1, metadata={"help": "A multiplier of the geodesic deviation loss."})
    trajectory_geodesic_deviation_threshold: float = field(default=0.0, metadata={"help": "Hinge threshold for geodesic deviation loss. Deviations within this range incur zero loss."})
    use_rank_diversity: bool = field(default=False, metadata={"help": "Use rank diversity loss to prevent latent token rank collapse."})
    rank_diversity_mode: str = field(default="svd_entropy", metadata={"help": "Rank diversity loss mode: 'svd_entropy', 'cosine', or 'combined'."})
    rank_diversity_loss_factor: float = field(default=0.1, metadata={"help": "A multiplier of the rank diversity loss."})
    rank_diversity_svd_weight: float = field(default=1.0, metadata={"help": "Weight for SVD entropy component in combined mode."})
    rank_diversity_cosine_weight: float = field(default=0.5, metadata={"help": "Weight for cosine component in combined mode."})
    rank_diversity_center: bool = field(default=True, metadata={"help": "Center latent matrix before SVD (recommended)."})
    run_test_on_save: bool = field(default=False, metadata={"help": "Run evaluation on the test set when saving the model checkpoint."})
    periodic_test_datasets: str = field(default="gsm8k", metadata={"help": "Space-separated dataset names to evaluate on every checkpoint save (used by PeriodicTestCallback)."})
    periodic_test_result_dir: str = field(default="", metadata={"help": "Result dir for in-training evaluation. Defaults to <output_dir>/eval_results."})
    periodic_test_batch_size: int = field(default=1, metadata={"help": "Inference batch size for in-training evaluation."})
    periodic_test_max_new_tokens: int = field(default=256, metadata={"help": "max_new_tokens for in-training evaluation."})

def print_trainable_parameters(model):
    trainable_parameters = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_parameters += param.numel()
    print(
        f"trainable params: {trainable_parameters} || all params: {all_param} || trainable%: {100 * trainable_parameters / all_param}"
    )
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(name, param.shape)


def freeze_model(model):
    for _, param in model.named_parameters():
        param.requires_grad = False

def _single_token_id(tokenizer, text: str) -> Optional[int]:
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) == 1:
        return token_ids[0]
    return None


def _marker_token_ids(tokenizer, texts: Iterable[str]) -> tuple[int, ...]:
    marker_ids: List[int] = []
    for text in texts:
        token_id = _single_token_id(tokenizer, text)
        if token_id is not None and token_id not in marker_ids:
            marker_ids.append(token_id)
    return tuple(marker_ids)

def get_steps(
    ref_input_ids: Union[torch.Tensor, Sequence[Sequence[int]]],
    latent_num: int = 2,
    start_ids: Iterable[int] = (2501, 1134),
    end_id: int = 2511,
    eot_id: int = 128009,
    pad_id: int = 128256,
    stop_ids: Iterable[int] = (128009, 128256),
    trim_at_first_stop: bool = True,
) -> List[List[List[int]]]:
    if isinstance(ref_input_ids, torch.Tensor):
        assert ref_input_ids.dim() == 2, "ref_input_ids 应为 [B, T] 的二维张量"
        batch = ref_input_ids
        B, T = batch.size()
        as_lists = batch.detach().cpu().tolist()
    else:
        as_lists = ref_input_ids
        B = len(as_lists)

    start_set = set(start_ids)
    stop_set = set(stop_ids)

    result: List[List[List[int]]] = []
    for b in range(B):
        seq: List[int] = list(as_lists[b])
        if trim_at_first_stop:
            for k, tok in enumerate(seq):
                if tok in stop_set:
                    seq = seq[:k]
                    break

        steps_for_sample: List[List[int]] = []
        i = 0
        n = len(seq)
        while i < n:
            tok = seq[i]
            if tok in start_set:
                j = i + 1
                end_pos: Optional[int] = None
                while j < n:
                    if seq[j] == end_id:
                        end_pos = j
                        break
                    if seq[j] in stop_set:
                        break
                    j += 1
                if end_pos is not None:
                    steps_for_sample.append(seq[i:end_pos + 1] + [eot_id])
                    i = end_pos + 1
                    continue
            i += 1
        # >
        max_steps = latent_num
        if len(steps_for_sample) > max_steps:
            kept = steps_for_sample[:max_steps - 1]
            merged: List[int] = []
            for s in steps_for_sample[max_steps - 1:]:
                if len(s) > 0 and s[-1] == eot_id:
                    merged.extend(s[:-1])
                else:
                    merged.extend(s)
            merged.append(eot_id)
            kept.append(merged)
            steps_for_sample = kept
        # <
        elif len(steps_for_sample) < max_steps:
            while len(steps_for_sample) < max_steps:
                steps_for_sample.append([pad_id])
        else:
        # =
            ...

        result.append(steps_for_sample)

    return result

def pad_steps(
    step_list,
    pad_id: int = 128256
):
    max_len = max(len(step) for steps in step_list for step in steps)
    # 最大的 step 数量
    S_max = max(len(steps) for steps in step_list)
    # 全局最长的 step 长度
    L_max = max(len(step) for steps in step_list for step in steps)
    
    result: List[List[List[int]]] = []
    for steps in step_list:
        padded_steps: List[List[int]] = []
        for step in steps:
            cur = list(step)
            pad_len = L_max - len(cur)
            if pad_len > 0:
                cur = cur + [pad_id] * pad_len
            padded_steps.append(cur)
        while len(padded_steps) < S_max:
            padded_steps.append([pad_id] * L_max)
        result.append(padded_steps)

    return result

def dedup_trailing_pads(explain_embds_list, pad_id=128256):
    if not explain_embds_list:
        return []

    max_len = len(explain_embds_list[0])

    while max_len > 1:
        if all(row[max_len - 2] == pad_id for row in explain_embds_list):
            max_len -= 1
        else:
            break

    return [row[:max_len] for row in explain_embds_list]


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int = 0) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _should_print_decoder_stats(step: Optional[int]) -> bool:
    if not _env_flag("CODI_PRINT_DECODER_STATS", default=False):
        return False
    limit = _env_int("CODI_DECODER_DIAG_STEPS", default=0)
    if limit <= 0:
        return True
    if step is None:
        return True
    return int(step) < limit


def _print_decoder_stats(
    step: Optional[int],
    latent_idx: int,
    indices: torch.Tensor,
    explain_labels: torch.Tensor,
    pad_id: int,
) -> None:
    if not _should_print_decoder_stats(step):
        return
    active_tokens = (indices != pad_id).sum(dim=1).float()
    label_tokens = (explain_labels != -100).sum(dim=1).float()
    step_display = -1 if step is None else int(step)
    print(
        "[diag][decoder] "
        f"train_step={step_display} latent_idx={latent_idx} "
        f"shape={tuple(indices.shape)} "
        f"active_tokens_mean={active_tokens.mean().item():.2f} "
        f"active_tokens_max={int(active_tokens.max().item())} "
        f"label_tokens_mean={label_tokens.mean().item():.2f} "
        f"label_tokens_max={int(label_tokens.max().item())}"
    )

class LowRankProjector(nn.Module):
    def __init__(self, input_dim, output_dim, rank=64):
        super(LowRankProjector, self).__init__()
        self.rank = rank
        self.U = nn.Parameter(torch.randn(input_dim, rank))
        self.V = nn.Parameter(torch.randn(rank, output_dim))

    def forward(self, x):
        return torch.matmul(torch.matmul(x, self.U), self.V)

class CODI(torch.nn.Module):
    def __init__(self, model_args, training_args, lora_config):
        super().__init__()
        self.model_args = model_args
        self.training_args = training_args
        self.model_name = model_args.model_name_or_path
        uniform_decoder_steps = os.environ.get(
            "CODI_FSDP_UNIFORM_DECODER_STEPS", "0"
        ).strip()
        if uniform_decoder_steps not in {"0", "1"}:
            raise ValueError("CODI_FSDP_UNIFORM_DECODER_STEPS must be 0 or 1")
        self.fsdp_uniform_decoder_steps = uniform_decoder_steps == "1"
        if self.fsdp_uniform_decoder_steps and not model_args.use_decoder:
            raise ValueError(
                "CODI_FSDP_UNIFORM_DECODER_STEPS=1 requires use_decoder=True"
            )
        if self.fsdp_uniform_decoder_steps:
            logging.warning(
                "FSDP decoder-step participation is uniform: empty-label "
                "steps execute with a logits-connected zero loss."
            )
        # import pdb; pdb.set_trace()
        model_wrapper_class = AutoModelForCausalLM 
        if model_args.full_precision:
            self.codi = model_wrapper_class.from_pretrained(
                    self.model_name,
                    torch_dtype=(
                        torch.float16 if training_args.bf16 is False else torch.bfloat16
                    ),
                    # use_flash_attention_2=False,
                    # resume_download=True,
                )
        else:
            self.codi = model_wrapper_class.from_pretrained(
                    self.model_name,
                    torch_dtype=(
                        torch.float16 if training_args.bf16 is False else torch.bfloat16
                    ),
                    # use_flash_attention_2=False,
                    resume_download=True,
                    quantization_config=transformers.BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.bfloat16,
                        bnb_4bit_use_double_quant=False,
                        bnb_4bit_quant_type='nf4',
                    )
                )
        # import pdb; pdb.set_trace()
        if model_args.use_decoder:
            if model_args.decoder_path:
                self.decoder = model_wrapper_class.from_pretrained(
                    model_args.decoder_path,
                    torch_dtype=(
                        torch.float16 if training_args.bf16 is False else torch.bfloat16
                    ),
                    # use_flash_attention_2=False,
                    resume_download=True,
                )
                if self.codi.lm_head.in_features == self.decoder.lm_head.in_features:
                    self.pj_in = nn.Identity()
                else:
                    self.pj_in = nn.Linear(self.codi.lm_head.in_features, self.decoder.lm_head.in_features)
                # self.pj_out = nn.Linear(self.decoder.lm_head.out_features, self.codi.lm_head.out_features)
                input_dim = self.decoder.lm_head.out_features
                output_dim = self.codi.lm_head.out_features
                if input_dim == output_dim:
                    self.pj_out = nn.Identity()
                else:
                    self.pj_out = LowRankProjector(input_dim, output_dim, rank=input_dim // 4)
            else:
                self.decoder = model_wrapper_class.from_pretrained(
                        self.model_name,
                        torch_dtype=(
                            torch.float16 if training_args.bf16 is False else torch.bfloat16
                        ),
                        # use_flash_attention_2=False,
                        resume_download=True,
                    )

        # import pdb; pdb.set_trace()

        # saved_weights = torch.load(
        #     '/fs-computility/mllm/shared/weixilin/coconut/ckpts/gsm_cot/gsm-cot/checkpoint_13', map_location=torch.device(self.codi.device)
        # )
        # self.codi.load_state_dict(saved_weights, strict=False)
        

        ori_vocab_size = self.codi.config.vocab_size
        self.training = self.model_args.train

        # special tokens to enclose the latent embeddings
        self.pad_token_id = ori_vocab_size
        self.bot_id = ori_vocab_size + 1
        self.eot_id = ori_vocab_size + 2

        self.codi.resize_token_embeddings(
            ori_vocab_size + 3
        )  # dummy values for mem tokens

        self.dim = self.codi.config.hidden_size
        self.num_latent = training_args.num_latent
        self.tokenizer = load_tokenizer_with_fallback(self.model_name, use_fast=False)

        # LoRA
        if training_args.use_lora:
            self.codi = get_peft_model(self.codi, lora_config)

        # Projection Layer
        self.use_prj = training_args.use_prj
        self.prj_no_ln = training_args.prj_no_ln
        if training_args.use_prj:
            self.prj = nn.Sequential(
                nn.Dropout(training_args.prj_dropout),
                nn.Linear(self.dim, training_args.prj_dim),
                nn.GELU(),
                nn.Linear(training_args.prj_dim, self.dim),
            )
            if not self.prj_no_ln:
                self.prj.add_module("ln", nn.LayerNorm(self.dim))
                
        # Losses
        self.print_loss = training_args.print_loss
        self.ref_loss_factor = training_args.ref_loss_factor

        # Cross Entropy Loss
        self.loss_fct = nn.CrossEntropyLoss(ignore_index=-100) 
        
        # Distillation Loss
        self.distill_loss_div_std = training_args.distill_loss_div_std
        self.distill_loss_type = training_args.distill_loss_type
        self.distill_loss_factor = training_args.distill_loss_factor
        if self.distill_loss_type == "smooth_l1":
            self.distill_loss_fct = nn.SmoothL1Loss()
        elif self.distill_loss_type == "l2":
            self.distill_loss_fct = nn.MSELoss()
        else:
            raise NotImplementedError

        # Explain Loss
        self.explain_loss_factor = training_args.explain_loss_factor
        # general 
        self.fix_attn_mask = training_args.fix_attn_mask

        # Trajectory Consistency Loss
        self.use_trajectory_consistency = training_args.use_trajectory_consistency
        self.trajectory_loss_type = training_args.trajectory_loss_type.lower()
        self.trajectory_loss_factor = training_args.trajectory_loss_factor
        valid_trajectory_loss_types = {
            "sircl",
            "linear_center",
            "quadratic_center",
        }
        if self.trajectory_loss_type not in valid_trajectory_loss_types:
            raise ValueError(
                "trajectory_loss_type must be one of "
                f"{sorted(valid_trajectory_loss_types)}, got "
                f"{training_args.trajectory_loss_type!r}"
            )
        if self.use_trajectory_consistency:
            if self.trajectory_loss_type == "quadratic_center":
                self.trajectory_consistency_loss = QuadraticCenterLoss(
                    space_type=training_args.trajectory_space_type,
                    curvature=training_args.trajectory_curvature,
                )
            else:
                radius_threshold = (
                    0.0
                    if self.trajectory_loss_type == "linear_center"
                    else training_args.trajectory_radius_threshold
                )
                self.trajectory_consistency_loss = TrajectoryConsistencyLoss(
                    space_type=training_args.trajectory_space_type,
                    radius_threshold=radius_threshold,
                    curvature=training_args.trajectory_curvature,
                )

        # Trajectory Acceleration Loss (Second-Order Smoothness)
        self.use_trajectory_acceleration = training_args.use_trajectory_acceleration
        self.trajectory_acceleration_loss_factor = training_args.trajectory_acceleration_loss_factor
        if self.use_trajectory_acceleration:
            self.trajectory_acceleration_loss = TrajectoryAccelerationLoss(
                max_acceleration=training_args.trajectory_max_acceleration
            )

        # Trajectory Least Action Loss (Path Energy)
        self.use_trajectory_action = training_args.use_trajectory_action
        self.trajectory_action_loss_factor = training_args.trajectory_action_loss_factor
        if self.use_trajectory_action:
            self.trajectory_action_loss = TrajectoryActionLoss(
                lambda_energy=training_args.trajectory_action_lambda_energy,
                lambda_length=training_args.trajectory_action_lambda_length,
            )

        # Trajectory Geodesic Deviation Loss
        self.use_trajectory_geodesic = training_args.use_trajectory_geodesic
        self.trajectory_geodesic_loss_factor = training_args.trajectory_geodesic_loss_factor
        if self.use_trajectory_geodesic:
            self.trajectory_geodesic_loss = TrajectoryGeodesicDeviationLoss(
                curvature=training_args.trajectory_curvature,
                deviation_threshold=training_args.trajectory_geodesic_deviation_threshold,
            )

        # Rank Diversity Loss (prevents latent token rank collapse)
        self.use_rank_diversity = training_args.use_rank_diversity
        self.rank_diversity_loss_factor = training_args.rank_diversity_loss_factor
        if self.use_rank_diversity:
            self.rank_diversity_loss = RankDiversityLoss(
                mode=training_args.rank_diversity_mode,
                svd_weight=training_args.rank_diversity_svd_weight,
                cosine_weight=training_args.rank_diversity_cosine_weight,
                center_before_svd=training_args.rank_diversity_center,
            )

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
            self.tokenizer.pad_token_id = self.pad_token_id

        self.step_start_ids, self.step_end_id = self._resolve_step_marker_ids()
        self.step_stop_ids = tuple(
            token_id
            for token_id in (self.tokenizer.eos_token_id, self.tokenizer.pad_token_id)
            if token_id is not None
        )

        if self.training:
            self.init()

    def _gradient_checkpointing_modules(self):
        modules = [self.codi]
        if getattr(self.model_args, "use_decoder", False) and hasattr(self, "decoder"):
            modules.append(self.decoder)
        return modules

    @property
    def is_gradient_checkpointing(self) -> bool:
        return any(
            bool(getattr(module, "is_gradient_checkpointing", False))
            for module in self._gradient_checkpointing_modules()
        )

    def _gradient_checkpointing_kwargs(self, gradient_checkpointing_kwargs=None):
        kwargs = dict(gradient_checkpointing_kwargs or {})
        env_value = os.environ.get("CODI_GC_USE_REENTRANT")
        if env_value is None:
            kwargs.setdefault("use_reentrant", False)
        else:
            kwargs["use_reentrant"] = env_value.lower() in {"1", "true", "yes", "on"}
        return kwargs

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        resolved_kwargs = self._gradient_checkpointing_kwargs(gradient_checkpointing_kwargs)
        enabled = False
        for module in self._gradient_checkpointing_modules():
            if hasattr(module, "gradient_checkpointing_enable"):
                module.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs=resolved_kwargs
                )
                if hasattr(module, "enable_input_require_grads"):
                    module.enable_input_require_grads()
                enabled = True
        if not enabled:
            raise AttributeError("No wrapped module supports gradient checkpointing")
        return self

    def gradient_checkpointing_disable(self):
        for module in self._gradient_checkpointing_modules():
            if hasattr(module, "gradient_checkpointing_disable"):
                module.gradient_checkpointing_disable()
        return self

    def _resolve_step_marker_ids(self):
        start_ids = _marker_token_ids(self.tokenizer, ("<<", " <<"))
        end_id = _single_token_id(self.tokenizer, ">>")
        if start_ids and end_id is not None:
            return start_ids, end_id

        model_name = self.model_name.lower()
        if "gpt" in model_name:
            return (16791, 9959), 4211
        if "llama" in model_name:
            return (2501, 1134), 2511

        raise ValueError(
            "Could not resolve single-token step markers for model "
            f"{self.model_name}. Expected tokenizer support for '<<' and '>>'."
        )

    def get_embd(self, model, model_name):
        try:
            if "pythia" in model_name.lower():
                return model.get_base_model().gpt_neox.embed_in
            elif "gpt2" in model_name.lower():
                try:
                    return model.get_base_model().transformer.wte
                except Exception: # no lora
                    return model.transformer.wte
            else:
                try:
                    return model.get_base_model().model.embed_tokens
                except Exception: # no lora
                    return model.model.embed_tokens
        except AttributeError:
            if "pythia" in model_name:
                return model.gpt_neox.embed_in
            raise NotImplementedError

    def init(self):
        # print_trainable_parameters(self)
        if (
            self.training_args.restore_from is not None
            and self.training_args.restore_from != ""
        ):
            print(
                f"Loading from the pretrained checkpoint: {self.training_args.restore_from}..."
            )
            state_dict = load_file(self.training_args.restore_from)
            self.load_state_dict(state_dict)
            print(f"Finished loading from {self.training_args.restore_from}")

    def forward(
        self,
        encoder_input_ids: torch.LongTensor = None,
        decoder_input_ids: torch.LongTensor = None,
        ref_input_ids: torch.LongTensor = None,
        labels: Optional[torch.LongTensor] = None,
        encoder_attention_mask: Optional[torch.LongTensor] = None,
        ref_answer_position: Optional[torch.LongTensor] = None,
        model_answer_position: Optional[torch.LongTensor] = None,
        ref_attention_mask: Optional[torch.LongTensor] = None,
        ref_labels: torch.LongTensor = None,
        step: int = None,
        step_ratio: float = None
    ):
        if not self.fix_attn_mask:
            ref_attention_mask = None
        
        # Encode the question
        past_key_values = None
        outputs = self.codi(input_ids=encoder_input_ids, use_cache=True, output_hidden_states=True, past_key_values=past_key_values, attention_mask=encoder_attention_mask)
        past_key_values = outputs.past_key_values
        latent_embd = outputs.hidden_states[-1][:, -1, :].unsqueeze(1) # as the next input
        # import pdb; pdb.set_trace()
        
        if self.model_args.use_decoder:
            forward_idx = 0
            explain_loss_total = 0.0
            effective_steps_cnt = 0
            decoder_tokens_mean_total = torch.tensor(0.0, device=latent_embd.device)
            decoder_tokens_max = torch.tensor(0.0, device=latent_embd.device)
            decoder_label_tokens_mean_total = torch.tensor(0.0, device=latent_embd.device)
            decoder_label_tokens_max = torch.tensor(0.0, device=latent_embd.device)
            decoder_diag_passes = 0
            steps_list = get_steps(
                ref_input_ids,
                self.num_latent + 1,
                start_ids=self.step_start_ids,
                end_id=self.step_end_id,
                eot_id=self.tokenizer.eos_token_id,
                pad_id=self.tokenizer.pad_token_id,
                stop_ids=self.step_stop_ids,
            )
            steps_pad_list = pad_steps(steps_list, pad_id=self.tokenizer.pad_token_id)
        
        if self.use_prj:
            with autocast("cuda",dtype=torch.bfloat16, enabled=True):
                latent_embd = self.prj(latent_embd)
            # latent_embd = self.prj(latent_embd)


        if self.model_args.use_decoder:
            
            bz = len(steps_pad_list)
            explain_embds_list = []
            for bz_idx in range(bz):
                explain_embds_list.append(steps_pad_list[bz_idx][forward_idx])
                explain_embds_list = dedup_trailing_pads(explain_embds_list, pad_id=self.tokenizer.pad_token_id)
            indices = torch.tensor(explain_embds_list, dtype=torch.long, device=self.codi.device)
            explain_embds = self.get_embd(self.codi, self.model_name)(indices)
            explain_embds = torch.concat([latent_embd, explain_embds], dim=1)
            
            prefix = torch.full((bz, 1), -570, dtype=indices.dtype, device=indices.device)
            indices_with_prefix = torch.cat([prefix, indices], dim=1)
            explain_attention_mask = (indices_with_prefix != self.tokenizer.pad_token_id)
            

            explain_labels = indices_with_prefix.clone()
            explain_labels = explain_labels.masked_fill(
                (explain_labels == -570) | (explain_labels == self.tokenizer.pad_token_id),
                -100
            )
            active_tokens = (indices != self.tokenizer.pad_token_id).sum(dim=1).float()
            label_tokens = (explain_labels != -100).sum(dim=1).float()
            decoder_tokens_mean_total += active_tokens.mean()
            decoder_tokens_max = torch.maximum(decoder_tokens_max, active_tokens.max())
            decoder_label_tokens_mean_total += label_tokens.mean()
            decoder_label_tokens_max = torch.maximum(decoder_label_tokens_max, label_tokens.max())
            decoder_diag_passes += 1
            _print_decoder_stats(step, forward_idx, indices, explain_labels, self.tokenizer.pad_token_id)
            forward_idx += 1

            if self.model_args.decoder_path:
                explain_embds = self.pj_in(explain_embds)


            has_explain_labels = bool((explain_labels != -100).any().item())
            if not has_explain_labels and not self.fsdp_uniform_decoder_steps:
                explain_loss_total += 0.0
            else:
                
                with autocast("cuda",dtype=torch.bfloat16):
                    explain_outputs = self.decoder(
                        inputs_embeds=explain_embds,
                        attention_mask=explain_attention_mask,
                        output_hidden_states=True
                    )

                
                # explain_outputs = self.decoder(
                #         inputs_embeds=explain_embds,
                #         attention_mask=explain_attention_mask,
                #         output_hidden_states=True
                #     )
                explain_logits = explain_outputs.logits

                if self.model_args.decoder_path:
                    explain_logits = self.pj_out(explain_logits)

                shift_explain_logits = explain_logits[..., :-1, :].contiguous()
                shift_explain_logits = shift_explain_logits.view(-1, shift_explain_logits.size(-1))

                shift_explain_labels = explain_labels[..., 1:].contiguous()
                shift_explain_labels = shift_explain_labels.view(-1)
                        
                valid_explain_labels = (shift_explain_labels != -100).sum()
                if valid_explain_labels.item() == 0:
                    if self.fsdp_uniform_decoder_steps:
                        explain_loss = F.cross_entropy(
                            shift_explain_logits,
                            shift_explain_labels,
                            ignore_index=-100,
                            reduction="sum",
                        ) / valid_explain_labels.clamp_min(1)
                    else:
                        explain_loss = torch.tensor(
                            0.0, device=shift_explain_logits.device
                        )
                else:    
                    explain_loss = self.loss_fct(shift_explain_logits, shift_explain_labels)
                    effective_steps_cnt += 1
                explain_loss_total += explain_loss
            # print(forward_idx, explain_loss, explain_loss_total)
            # import pdb; pdb.set_trace()
            # print()

        len_pred_loss = 0
        dynamic_mask = None
        if self.fix_attn_mask:
            dynamic_mask = torch.ones((encoder_attention_mask.size(0), self.num_latent), device=ref_labels.device)

        # Iterate over the latent embeddings
        distill_loss_total = 0
        ce_loss_total = 0
        trajectory_loss_total = 0
        acceleration_loss_total = 0
        action_loss_total = 0
        geodesic_loss_total = 0
        
        # Collect latent embeddings for trajectory consistency
        latent_embeddings_for_consistency = []

        with torch.no_grad():
            ref_outputs = self.codi(input_ids=ref_input_ids, output_hidden_states=True, attention_mask=ref_attention_mask)
        ref_outputs_with_grad = self.codi(input_ids=ref_input_ids, output_hidden_states=True, attention_mask=ref_attention_mask) 
        
        # Formatting for deprecated exps
        ref_outputs_list = [ref_outputs] 
        ref_input_ids = [ref_input_ids] 

        # Process the position tensor
        # Normalise the position definition 
        if "llama" in self.model_name.lower() or "qwen" in self.model_name.lower(): # there is one more token standing for " " 
            model_answer_position = model_answer_position + 1
            ref_answer_position = ref_answer_position + 1
       
        # For DEBUG: Print the probability of the teacher task to predict the correct answer
        if self.training_args.print_ref_model_stats:
            for i, (ref_inputs, ref_outputs) in enumerate(zip(ref_input_ids, ref_outputs_list)):
                # evalutae the reference model
                if len(ref_outputs_list) > 1:
                    pos = ref_answer_position[i]
                else:
                    pos = ref_answer_position
                ref_probs = torch.nn.functional.softmax(ref_outputs.logits, dim=-1)
                input_positions = (pos-1).unsqueeze(1).unsqueeze(1).expand(-1, -1, ref_probs.size(2))
                ref_probs_at_positions = ref_probs.gather(1, input_positions)
                probe_positions_positions = pos.unsqueeze(1)
                probe_positions = ref_inputs.gather(1, probe_positions_positions).unsqueeze(1)
                ref_probs_of_target = ref_probs_at_positions.gather(2, probe_positions)
                print(f'stage{i}: mean of the prob of the target token: {ref_probs_of_target.mean()}')
        
        # the model answer position is the position of the eot token to predict the first token of the response
        model_answer_position = model_answer_position - 1
        ref_answer_position = ref_answer_position -1
      
        num_latent = self.num_latent
        if self.num_latent != 0:
            for i in range(num_latent):
                # Implicit CoT generation
                # import pdb; pdb.set_trace()
                with autocast("cuda",dtype=torch.bfloat16):
                    outputs = self.codi(inputs_embeds=latent_embd, use_cache=True, output_hidden_states=True, past_key_values=past_key_values)
                # outputs = self.codi(inputs_embeds=latent_embd, use_cache=True, output_hidden_states=True, past_key_values=past_key_values)
                past_key_values = outputs.past_key_values
                latent_embd = outputs.hidden_states[-1][:, -1, :].unsqueeze(1)
                
                # Collect latent embeddings for all trajectory losses and rank diversity
                if self.use_trajectory_consistency or self.use_trajectory_acceleration or self.use_trajectory_action or self.use_trajectory_geodesic or self.use_rank_diversity:
                    latent_embeddings_for_consistency.append(latent_embd.squeeze(1))
                
                if self.use_prj:
                    with autocast("cuda",dtype=torch.bfloat16, enabled=True):
                        latent_embd = self.prj(latent_embd)
                    # latent_embd = self.prj(latent_embd)

                if self.model_args.use_decoder:
                    bz = len(steps_pad_list)
                    explain_embds_list = []
                    for bz_idx in range(bz):
                        explain_embds_list.append(steps_pad_list[bz_idx][forward_idx])
                        explain_embds_list = dedup_trailing_pads(explain_embds_list, pad_id=self.tokenizer.pad_token_id)
                    # import pdb; pdb.set_trace()
                    indices = torch.tensor(explain_embds_list, dtype=torch.long, device=self.codi.device)
                    explain_embds = self.get_embd(self.codi, self.model_name)(indices)
                    explain_embds = torch.concat([latent_embd, explain_embds], dim=1)
                    
                    prefix = torch.full((bz, 1), -570, dtype=indices.dtype, device=indices.device)
                    indices_with_prefix = torch.cat([prefix, indices], dim=1)
                    explain_attention_mask = (indices_with_prefix != self.tokenizer.pad_token_id)
                    

                    explain_labels = indices_with_prefix.clone()
                    explain_labels = explain_labels.masked_fill(
                        (explain_labels == -570) | (explain_labels == self.tokenizer.pad_token_id),
                        -100
                    )
                    active_tokens = (indices != self.tokenizer.pad_token_id).sum(dim=1).float()
                    label_tokens = (explain_labels != -100).sum(dim=1).float()
                    decoder_tokens_mean_total += active_tokens.mean()
                    decoder_tokens_max = torch.maximum(decoder_tokens_max, active_tokens.max())
                    decoder_label_tokens_mean_total += label_tokens.mean()
                    decoder_label_tokens_max = torch.maximum(decoder_label_tokens_max, label_tokens.max())
                    decoder_diag_passes += 1
                    _print_decoder_stats(step, forward_idx, indices, explain_labels, self.tokenizer.pad_token_id)

                    if self.model_args.decoder_path:
                        explain_embds = self.pj_in(explain_embds)

                    forward_idx += 1
                    has_explain_labels = bool((explain_labels != -100).any().item())
                    if (
                        not has_explain_labels
                        and not self.fsdp_uniform_decoder_steps
                    ):
                        explain_loss_total += 0.0
                    else:
                        with autocast("cuda",dtype=torch.bfloat16):
                            explain_outputs = self.decoder(
                                inputs_embeds=explain_embds,
                                attention_mask=explain_attention_mask,
                                output_hidden_states=True
                            )
                        # explain_outputs = self.decoder(
                        #     inputs_embeds=explain_embds,
                        #     attention_mask=explain_attention_mask,
                        #     output_hidden_states=True
                        # )
                        explain_logits = explain_outputs.logits

                        if self.model_args.decoder_path:
                            explain_logits = self.pj_out(explain_logits)

                        shift_explain_logits = explain_logits[..., :-1, :].contiguous()
                        shift_explain_logits = shift_explain_logits.view(-1, shift_explain_logits.size(-1))

                        shift_explain_labels = explain_labels[..., 1:].contiguous()
                        shift_explain_labels = shift_explain_labels.view(-1)
                        valid_explain_labels = (
                            shift_explain_labels != -100
                        ).sum()
                        if valid_explain_labels.item() == 0:
                            if self.fsdp_uniform_decoder_steps:
                                explain_loss = F.cross_entropy(
                                    shift_explain_logits,
                                    shift_explain_labels,
                                    ignore_index=-100,
                                    reduction="sum",
                                ) / valid_explain_labels.clamp_min(1)
                            else:
                                explain_loss = torch.tensor(
                                    0.0, device=shift_explain_logits.device
                                )
                        else:    
                            explain_loss = self.loss_fct(shift_explain_logits, shift_explain_labels)
                            effective_steps_cnt += 1
                        
                        explain_loss_total += explain_loss
                    # print(forward_idx, explain_loss, explain_loss_total)
                    # import pdb; pdb.set_trace()
                    # print()

                

                # Calculate the distillation loss
                if i == num_latent - 1: # the last latent embedding
                    # Decode the final answer in natural language
                    embds = self.get_embd(self.codi, self.model_name)(decoder_input_ids)
                  
                    if dynamic_mask is not None: # Prevent attending the paddings
                        decoder_mask = torch.ones((embds.size(0), embds.size(1)), dtype=torch.bool).to(dynamic_mask)
                        dynamic_mask = torch.cat((encoder_attention_mask, dynamic_mask, decoder_mask), dim=1)
                        dynamic_mask = dynamic_mask.bool()
                    # Student task's output

                    with autocast("cuda",dtype=torch.bfloat16):
                        outputs = self.codi(inputs_embeds=embds, use_cache=True, output_hidden_states=True, past_key_values=past_key_values, attention_mask=dynamic_mask) 
                    # outputs = self.codi(inputs_embeds=embds, use_cache=True, output_hidden_states=True, past_key_values=past_key_values, attention_mask=dynamic_mask) 
                    # Teacher task's output
                    ref_outputs = ref_outputs_list[0]
                    
                    distill_loss = 0
                    # Calculate distillation loss between the teacher's logits and the student's logits for every layer
                    for j, (out, ref_out) in enumerate(zip(outputs.hidden_states, ref_outputs.hidden_states)):
                        # import pdb; pdb.set_trace()
                        ref_selected = ref_out.gather(1, ref_answer_position.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, ref_out.size(-1)))
                        out_selected = out.gather(1, model_answer_position.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, out.size(-1)))

                        distill_loss_tmp = self.distill_loss_fct(out_selected, ref_selected.detach())
                        
                        if self.distill_loss_div_std:
                            if self.distill_loss_type == 'l2':
                                distill_loss_tmp /= ref_selected.std()
                            distill_loss_tmp /= ref_selected.std()
                        distill_loss += distill_loss_tmp
                    
                    distill_loss /= len(outputs.hidden_states)
                    
                    if self.print_loss:
                        print(f'latent{i}: distill_loss={distill_loss}')

                    distill_loss_total += distill_loss

                    # Calculate the CE loss for the student task
                    if i == num_latent - 1:
                        logits = outputs.logits
                        effective_logits = logits[:, :-1, :]
                        effective_logits = effective_logits.reshape(-1, logits.size(-1))
                        target_ids = labels[:, 1:].reshape(-1)                        
                        ce_loss = self.loss_fct(effective_logits, target_ids)
                        ce_loss_total += ce_loss

        # Calculate the CE loss for the teacher task
        ref_ce_loss = 0
        ref_logits = ref_outputs_with_grad.logits
        effective_ref_logits = ref_logits[:, :-1, :]
        effective_ref_logits = effective_ref_logits.reshape(-1, ref_logits.size(-1))
        ref_target_ids = ref_labels[:, 1:].reshape(-1)
        ref_ce_loss = self.loss_fct(effective_ref_logits, ref_target_ids)
        ref_ce_loss *= self.ref_loss_factor 

        # Calculate trajectory losses
        latent_embeddings_tensor = None
        if (self.use_trajectory_consistency or self.use_trajectory_acceleration or self.use_trajectory_action or self.use_trajectory_geodesic or self.use_rank_diversity) and len(latent_embeddings_for_consistency) > 0:
            latent_embeddings_tensor = torch.stack(latent_embeddings_for_consistency, dim=0)

        if self.use_trajectory_consistency and latent_embeddings_tensor is not None:
            # Debug info (only at step 0 and every 100 steps)
            if self.print_loss and (step == 0 or step % 100 == 0):
                print(f"\n[Trajectory] Device: {latent_embeddings_tensor.device}, "
                        f"Shape: {latent_embeddings_tensor.shape}, "
                        f"Space: {self.training_args.trajectory_space_type}, "
                        f"Loss type: {self.trajectory_loss_type}")

            trajectory_loss_total = self.trajectory_consistency_loss(latent_embeddings_tensor)
            trajectory_loss_total *= self.trajectory_loss_factor
        else:
            trajectory_loss_total = torch.tensor(0.0, device=ce_loss_total.device if ce_loss_total != 0 else ref_ce_loss.device)

        if self.use_trajectory_acceleration and latent_embeddings_tensor is not None:
            acceleration_loss_total = self.trajectory_acceleration_loss(latent_embeddings_tensor)
            acceleration_loss_total *= self.trajectory_acceleration_loss_factor
        else:
            acceleration_loss_total = torch.tensor(0.0, device=trajectory_loss_total.device)

        if self.use_trajectory_action and latent_embeddings_tensor is not None:
            action_loss_total = self.trajectory_action_loss(latent_embeddings_tensor)
            action_loss_total *= self.trajectory_action_loss_factor
        else:
            action_loss_total = torch.tensor(0.0, device=trajectory_loss_total.device)

        if self.use_trajectory_geodesic and latent_embeddings_tensor is not None:
            geodesic_loss_total = self.trajectory_geodesic_loss(latent_embeddings_tensor)
            geodesic_loss_total *= self.trajectory_geodesic_loss_factor
        else:
            geodesic_loss_total = torch.tensor(0.0, device=trajectory_loss_total.device)

        if self.use_rank_diversity and latent_embeddings_tensor is not None:
            rank_diversity_loss_total = self.rank_diversity_loss(latent_embeddings_tensor)
            rank_diversity_loss_total *= self.rank_diversity_loss_factor
        else:
            rank_diversity_loss_total = torch.tensor(0.0, device=trajectory_loss_total.device)
        
        # Weigh the distillation loss
        distill_loss_total_raw = distill_loss_total
        distill_loss *= self.distill_loss_factor
        distill_loss_total *= self.distill_loss_factor
        if self.model_args.use_decoder:
            explain_loss_total_raw = explain_loss_total
            explain_loss_total *= self.explain_loss_factor
            explain_loss_total /= max(1.0, effective_steps_cnt)
            explain_loss_raw = explain_loss_total_raw / max(1.0, effective_steps_cnt)
            if decoder_diag_passes > 0:
                decoder_tokens_mean = decoder_tokens_mean_total / decoder_diag_passes
                decoder_label_tokens_mean = decoder_label_tokens_mean_total / decoder_diag_passes
            else:
                decoder_tokens_mean = torch.tensor(0.0, device=decoder_tokens_mean_total.device)
                decoder_label_tokens_mean = torch.tensor(0.0, device=decoder_tokens_mean_total.device)
            decoder_effective_steps = torch.tensor(float(effective_steps_cnt), device=decoder_tokens_mean.device)

        if self.print_loss:
            if self.model_args.use_decoder:
                print(f'loss={ce_loss+distill_loss}, ce_loss={ce_loss}, distill_loss={distill_loss}, ce_loss_total={ce_loss_total}, distill_loss_total={distill_loss_total}, ref_ce_loss={ref_ce_loss}, explain_loss={explain_loss_total}, trajectory_loss={trajectory_loss_total}, acceleration_loss={acceleration_loss_total}, action_loss={action_loss_total}, geodesic_loss={geodesic_loss_total}, rank_diversity_loss={rank_diversity_loss_total}')    
            else:
                print(f'loss={ce_loss+distill_loss}, ce_loss={ce_loss}, distill_loss={distill_loss}, ce_loss_total={ce_loss_total}, distill_loss_total={distill_loss_total}, ref_ce_loss={ref_ce_loss}, trajectory_loss={trajectory_loss_total}, acceleration_loss={acceleration_loss_total}, action_loss={action_loss_total}, geodesic_loss={geodesic_loss_total}, rank_diversity_loss={rank_diversity_loss_total}')

        loss = ce_loss_total + distill_loss_total + ref_ce_loss + trajectory_loss_total + acceleration_loss_total + action_loss_total + geodesic_loss_total + rank_diversity_loss_total

        if self.model_args.use_decoder:
            explain_loss_total = torch.as_tensor(explain_loss_total, device=loss.device, dtype=loss.dtype)
            loss += explain_loss_total
        # import pdb; pdb.set_trace()
        if ce_loss_total != 0:
            ce_loss_total = ce_loss_total.detach()
        if distill_loss_total != 0:
            distill_loss_total = distill_loss_total.detach()
        if distill_loss_total_raw != 0:
            distill_loss_total_raw = distill_loss_total_raw.detach()
        if ref_ce_loss != 0:
            ref_ce_loss = ref_ce_loss.detach()
        if trajectory_loss_total != 0:
            trajectory_loss_total = trajectory_loss_total.detach()
        if acceleration_loss_total != 0:
            acceleration_loss_total = acceleration_loss_total.detach()
        if action_loss_total != 0:
            action_loss_total = action_loss_total.detach()
        if geodesic_loss_total != 0:
            geodesic_loss_total = geodesic_loss_total.detach()
        if rank_diversity_loss_total != 0:
            rank_diversity_loss_total = rank_diversity_loss_total.detach()
        if self.model_args.use_decoder:
            if explain_loss_total != 0:
                explain_loss_total = explain_loss_total.detach()
            if explain_loss_raw != 0:
                explain_loss_raw = explain_loss_raw.detach()
        # print(f"{ce_loss_total=}, {distill_loss_total=}, {ref_ce_loss=}, {explain_loss_total}")

        if self.model_args.use_decoder:
            return {
                "loss": loss,
                "logits": logits,
                "ce_loss": ce_loss_total,
                "distill_loss": distill_loss_total,
                "distill_loss_raw": distill_loss_total_raw,
                "ref_ce_loss": ref_ce_loss,
                "explain_loss": explain_loss_total,
                "explain_loss_raw": explain_loss_raw,
                "decoder_tokens_mean": decoder_tokens_mean,
                "decoder_tokens_max": decoder_tokens_max,
                "decoder_label_tokens_mean": decoder_label_tokens_mean,
                "decoder_label_tokens_max": decoder_label_tokens_max,
                "decoder_effective_steps": decoder_effective_steps,
                "trajectory_loss": trajectory_loss_total,
                "acceleration_loss": acceleration_loss_total,
                "action_loss": action_loss_total,
                "geodesic_loss": geodesic_loss_total,
                "rank_diversity_loss": rank_diversity_loss_total,
            }
        else:
            return {
                "loss": loss,
                "logits": logits,
                "ce_loss": ce_loss_total,
                "distill_loss": distill_loss_total,
                "distill_loss_raw": distill_loss_total_raw,
                "ref_ce_loss": ref_ce_loss,
                "trajectory_loss": trajectory_loss_total,
                "acceleration_loss": acceleration_loss_total,
                "action_loss": action_loss_total,
                "geodesic_loss": geodesic_loss_total,
                "rank_diversity_loss": rank_diversity_loss_total,
            }
