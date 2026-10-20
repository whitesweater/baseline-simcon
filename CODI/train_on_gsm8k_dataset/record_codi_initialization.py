"""Verify common, seeded initialization before any controlled-run updates."""

import fcntl
import hashlib
import json
import os
from pathlib import Path

import torch


def _update(digest, name, tensor):
    value = tensor.detach().cpu().contiguous()
    digest.update(name.encode())
    digest.update(str((tuple(value.shape), value.dtype)).encode())
    digest.update(value.view(torch.uint8).numpy().tobytes())


def record_initialization(model, training_args):
    destination = os.environ.get("CODI_INIT_AUDIT_DIR")
    reference_file = os.environ.get("CODI_INIT_REFERENCE_FILE")
    if not destination or not reference_file:
        raise RuntimeError("Controlled runs require initialization audit paths")
    digest = hashlib.sha256()
    count = numel = 0
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            _update(digest, name, parameter)
            count += 1
            numel += parameter.numel()
    token_digest = hashlib.sha256()
    token_ids = [model.pad_token_id, model.bot_id, model.eot_id]
    for name, module in [
        ("input", model.codi.get_input_embeddings()),
        ("output", model.codi.get_output_embeddings()),
    ]:
        _update(token_digest, name, module.weight[token_ids])
    signature = {
        "seed": training_args.seed,
        "trainable_sha256": digest.hexdigest(),
        "special_token_rows_sha256": token_digest.hexdigest(),
        "trainable_tensors": count,
        "trainable_numel": numel,
        "special_token_ids": token_ids,
    }
    reference = Path(reference_file)
    reference.parent.mkdir(parents=True, exist_ok=True)
    with reference.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if reference.exists():
            expected = json.loads(reference.read_text())
            if expected != signature:
                raise RuntimeError(
                    "Initialization differs from the shared reference: "
                    + json.dumps({"expected": expected, "actual": signature})
                )
        else:
            reference.write_text(json.dumps(signature, indent=2) + "\n")
    phase = "smoke" if "smoke_outputs" in training_args.output_dir else "formal"
    path = Path(destination)
    path.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ.get("RANK", "0"))
    (path / f"{phase}_rank{rank}.json").write_text(
        json.dumps({**signature, "phase": phase, "rank": rank}, indent=2) + "\n"
    )
    print(
        json.dumps(
            {"initialization_verified": True, "phase": phase, "rank": rank, **signature}
        ),
        flush=True,
    )
