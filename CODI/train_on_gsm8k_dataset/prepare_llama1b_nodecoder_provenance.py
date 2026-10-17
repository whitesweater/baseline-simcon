#!/usr/bin/env python3
"""Capture immutable provenance for the original seed-11 no-decoder models.

The source checkpoints are read in place and are never modified or renamed.
Only metadata and small reference artifacts are copied into the rebuttal run.
PyTorch is imported lazily so ``--help`` and ``--dry-run`` work in a lightweight
login-node Python environment.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as dt
import enum
import hashlib
import json
import os
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping


DEFAULT_CHECKPOINT_ROOT = Path(
    "/hpc2hdd/home/yhao481/baidu/downloads/checkpoints/CODI/"
    "final_use_model_codi_sim_sircl"
)
DEFAULT_CODI_RESULT = Path(
    "/hpc2hdd/home/yhao481/jhupload/proj/baseline/"
    "latent_sweep_gsm8k/latent_6/summary/all_results.csv"
)
DEFAULT_SIRCL_RESULT = Path(
    "/hpc2hdd/home/yhao481/jhupload/proj/baseline/"
    "latent_sweep_gsm8k/latent_5/summary/all_results.csv"
)
DEFAULT_OUTPUT = Path(
    "CODI_rebuttal_runs/rebuttal_20260325/"
    "llama1b_nodecoder_multiseed_v1/provenance/original_seed11"
)
IMPORTANT_FILES = ("pytorch_model.bin", "training_args.bin", "trainer_state.json")
CODI_DIR = Path(__file__).resolve().parents[1]

# Historical training_args.bin files pickle classes as ``src.model.*``.
# Make that package resolvable regardless of the caller's working directory.
if str(CODI_DIR) not in sys.path:
    sys.path.insert(0, str(CODI_DIR))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build provenance for the original seed-11 LLaMA-1B CODI and "
            "CODI+SIRCL checkpoints without changing the source files."
        )
    )
    parser.add_argument(
        "--codi-checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_ROOT / "codi",
        help="Original CODI checkpoint directory.",
    )
    parser.add_argument(
        "--codi-sircl-checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT_ROOT / "codi_sircl",
        help="Original CODI+SIRCL checkpoint directory.",
    )
    parser.add_argument(
        "--codi-result-csv",
        type=Path,
        default=DEFAULT_CODI_RESULT,
        help="Legacy result CSV containing the CODI reference result.",
    )
    parser.add_argument(
        "--codi-sircl-result-csv",
        type=Path,
        default=DEFAULT_SIRCL_RESULT,
        help="Legacy result CSV containing the CODI+SIRCL reference result.",
    )
    parser.add_argument(
        "--paper-table",
        type=Path,
        default=Path("finalversion/r2.md"),
        help="Markdown file containing the paper result table.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination provenance directory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print the planned layout without hashing or writing.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing files under output-root (never changes source files).",
    )
    parser.add_argument(
        "--allow-decoder-keys",
        action="store_true",
        help="Record decoder keys instead of failing when any are detected.",
    )
    return parser.parse_args()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(path: Path, *, must_exist: bool = True) -> Path:
    return path.expanduser().resolve(strict=must_exist)


def is_relative_to(path: Path, parent: Path) -> bool:
    """Python 3.8-compatible equivalent of Path.is_relative_to()."""
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def assert_safe_destination(output_root: Path, sources: Iterable[Path]) -> None:
    """Reject a destination equal to, inside, or containing any source."""
    destination = canonical(output_root, must_exist=False)
    for raw_source in sources:
        source = canonical(raw_source)
        if (
            destination == source
            or is_relative_to(destination, source)
            or is_relative_to(source, destination)
        ):
            raise ValueError(
                f"Unsafe output root {destination}: it overlaps source {source}"
            )


def validate_checkpoint(path: Path) -> None:
    if not path.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {path}")
    missing = [name for name in IMPORTANT_FILES if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{path} is missing required files: {missing}")


def source_entries(root: Path) -> list[dict[str, Any]]:
    """Return a deterministic manifest including files, directories and symlinks."""
    entries: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix()
        stat_result = path.lstat()
        common: dict[str, Any] = {
            "path": relative,
            "mode": oct(stat_result.st_mode & 0o7777),
            "mtime_ns": stat_result.st_mtime_ns,
        }
        if path.is_symlink():
            common.update(
                {
                    "type": "symlink",
                    "size_bytes": stat_result.st_size,
                    "link_target": os.readlink(path),
                }
            )
        elif path.is_file():
            common.update(
                {
                    "type": "file",
                    "size_bytes": stat_result.st_size,
                    "sha256": sha256_file(path),
                }
            )
        elif path.is_dir():
            common.update({"type": "directory", "size_bytes": stat_result.st_size})
        else:
            common.update({"type": "other", "size_bytes": stat_result.st_size})
        entries.append(common)
    return entries


def jsonable(value: Any, seen: set[int] | None = None) -> Any:
    """Best-effort conversion of training arguments to stable JSON values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, enum.Enum):
        return jsonable(value.value, seen)
    if isinstance(value, bytes):
        return {"type": "bytes", "hex": value.hex()}

    seen = set() if seen is None else seen
    identity = id(value)
    if identity in seen:
        return {"type": type(value).__qualname__, "repr": "<recursive reference>"}

    if isinstance(value, Mapping):
        seen.add(identity)
        result = {str(key): jsonable(item, seen) for key, item in value.items()}
        seen.remove(identity)
        return result
    if isinstance(value, (list, tuple, set, frozenset)):
        seen.add(identity)
        result = [jsonable(item, seen) for item in value]
        seen.remove(identity)
        return result
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        seen.add(identity)
        result = {
            field.name: jsonable(getattr(value, field.name), seen)
            for field in dataclasses.fields(value)
        }
        seen.remove(identity)
        return result
    if hasattr(value, "to_dict") and callable(value.to_dict):
        try:
            return jsonable(value.to_dict(), seen)
        except Exception:
            pass
    if hasattr(value, "__dict__"):
        seen.add(identity)
        result = {
            str(key): jsonable(item, seen)
            for key, item in vars(value).items()
            if not str(key).startswith("__")
        }
        seen.remove(identity)
        return result
    return {"type": type(value).__qualname__, "repr": repr(value)}


def import_torch() -> Any:
    try:
        import torch
    except ImportError as error:
        raise RuntimeError(
            "PyTorch is required for training_args.bin and pytorch_model.bin "
            "inspection. Activate the CODI training environment and retry."
        ) from error
    return torch


def load_training_args(path: Path, torch: Any) -> tuple[Any, dict[str, Any]]:
    # This is a trusted, user-owned historical checkpoint. Explicit
    # weights_only=False is needed because TrainingArguments is a Python object.
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        # Compatibility with PyTorch versions predating the weights_only option.
        obj = torch.load(path, map_location="cpu")
    payload = jsonable(obj)
    if not isinstance(payload, dict):
        payload = {"value": payload}
    metadata = {
        "python_type": f"{type(obj).__module__}.{type(obj).__qualname__}",
        "use_decoder": payload.get("use_decoder"),
        "seed": payload.get("seed"),
        "num_train_epochs": payload.get("num_train_epochs"),
        "per_device_train_batch_size": payload.get("per_device_train_batch_size"),
        "gradient_accumulation_steps": payload.get("gradient_accumulation_steps"),
        "learning_rate": payload.get("learning_rate"),
    }
    return payload, metadata


def load_state_dict(path: Path, torch: Any) -> Mapping[str, Any]:
    # mmap avoids eagerly allocating another multi-GB copy of the checkpoint.
    try:
        state = torch.load(
            path, map_location="cpu", weights_only=True, mmap=True
        )
    except TypeError:
        # Compatibility with older PyTorch; the checkpoint is a trusted source.
        state = torch.load(path, map_location="cpu")
    except RuntimeError:
        # Some valid legacy pickle layouts cannot use mmap.
        state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, Mapping) and isinstance(state.get("state_dict"), Mapping):
        state = state["state_dict"]
    if not isinstance(state, Mapping):
        raise TypeError(f"Expected a state dict in {path}, got {type(state)!r}")
    if not all(isinstance(key, str) for key in state):
        raise TypeError(f"Non-string state-dict key found in {path}")
    return state


def is_decoder_key(key: str) -> bool:
    components = key.lower().split(".")
    return any(
        component == "decoder"
        or component.startswith("decoder_")
        or component.endswith("_decoder")
        for component in components
    )


def inspect_weights(path: Path, torch: Any) -> dict[str, Any]:
    state = load_state_dict(path, torch)
    decoder_keys = sorted(key for key in state if is_decoder_key(key))
    prefixes = Counter(key.split(".", 1)[0] for key in state)
    tensors: list[dict[str, Any]] = []
    total_numel = 0
    for key in sorted(state):
        value = state[key]
        shape = list(value.shape) if hasattr(value, "shape") else None
        numel = int(value.numel()) if hasattr(value, "numel") else None
        if numel is not None:
            total_numel += numel
        tensors.append(
            {
                "key": key,
                "shape": shape,
                "dtype": str(getattr(value, "dtype", type(value).__qualname__)),
                "numel": numel,
            }
        )
    return {
        "weight_file": str(canonical(path)),
        "key_count": len(state),
        "tensor_numel": total_numel,
        "top_level_prefix_counts": dict(sorted(prefixes.items())),
        "decoder_key_rule": (
            "dot-separated component equals decoder, starts with decoder_, "
            "or ends with _decoder (case-insensitive)"
        ),
        "decoder_keys_count": len(decoder_keys),
        "decoder_keys": decoder_keys,
        "tensors": tensors,
    }


def summarize_trainer_state(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        state = json.load(handle)
    log_history = state.get("log_history") or []
    return {
        "source": str(canonical(path)),
        "global_step": state.get("global_step"),
        "epoch": state.get("epoch"),
        "max_steps": state.get("max_steps"),
        "num_train_epochs": state.get("num_train_epochs"),
        "best_global_step": state.get("best_global_step"),
        "best_metric": state.get("best_metric"),
        "best_model_checkpoint": state.get("best_model_checkpoint"),
        "is_local_process_zero": state.get("is_local_process_zero"),
        "is_world_process_zero": state.get("is_world_process_zero"),
        "log_history_entries": len(log_history),
        "first_log_history_entry": log_history[0] if log_history else None,
        "last_log_history_entry": log_history[-1] if log_history else None,
    }


def matching_csv_rows(path: Path, model_name: str) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    return [row for row in rows if row.get("model") == model_name]


def extract_paper_table(path: Path) -> str:
    lines = path.read_text(encoding="utf-8").splitlines()
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in lines + [""]:
        if line.lstrip().startswith("|"):
            current.append(line)
        elif current:
            if any("| CODI |" in item for item in current) and any(
                "| CODI+SIRCL |" in item for item in current
            ):
                blocks.append(current)
            current = []
    if not blocks:
        raise ValueError(f"No table containing CODI and CODI+SIRCL found in {path}")
    return "\n\n".join("\n".join(block) for block in blocks) + "\n"


def write_bytes(path: Path, content: bytes, *, force: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        if path.is_file() and path.read_bytes() == content:
            return
        raise FileExistsError(f"Refusing to replace {path}; pass --force to refresh")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def write_json(path: Path, payload: Any, *, force: bool) -> None:
    content = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )
    write_bytes(path, content, force=force)


def copy_reference(source: Path, destination: Path, *, force: bool) -> dict[str, Any]:
    content = source.read_bytes()
    write_bytes(destination, content, force=force)
    digest = hashlib.sha256(content).hexdigest()
    return {
        "source": str(canonical(source)),
        "destination": str(canonical(destination, must_exist=False)),
        "size_bytes": len(content),
        "source_sha256": digest,
        "copied_sha256": sha256_file(destination),
    }


def build_checkpoint_provenance(
    label: str,
    checkpoint: Path,
    destination: Path,
    *,
    force: bool,
    allow_decoder_keys: bool,
    torch: Any,
) -> dict[str, Any]:
    checkpoint = canonical(checkpoint)
    manifest = source_entries(checkpoint)
    manifest_files = {
        entry["path"]: entry for entry in manifest if entry["type"] == "file"
    }
    important_hashes = {
        name: {
            "absolute_path": str(checkpoint / name),
            "size_bytes": manifest_files[name]["size_bytes"],
            "sha256": manifest_files[name]["sha256"],
        }
        for name in IMPORTANT_FILES
    }
    args_payload, args_metadata = load_training_args(
        checkpoint / "training_args.bin", torch
    )
    trainer_summary = summarize_trainer_state(checkpoint / "trainer_state.json")
    weight_structure = inspect_weights(checkpoint / "pytorch_model.bin", torch)
    if weight_structure["decoder_keys_count"] and not allow_decoder_keys:
        raise RuntimeError(
            f"{label} contains {weight_structure['decoder_keys_count']} decoder "
            "state-dict keys; pass --allow-decoder-keys only if this is expected"
        )

    write_json(destination / "source_manifest.json", manifest, force=force)
    write_json(destination / "important_hashes.json", important_hashes, force=force)
    write_json(
        destination / "extracted_training_args.json", args_payload, force=force
    )
    write_json(
        destination / "training_args_summary.json", args_metadata, force=force
    )
    write_json(
        destination / "trainer_state_summary.json", trainer_summary, force=force
    )
    write_json(
        destination / "weight_structure.json", weight_structure, force=force
    )
    summary = {
        "label": label,
        "seed_role": "original_seed11",
        "absolute_source_path": str(checkpoint),
        "source_is_directory": True,
        "source_was_modified": False,
        "manifest_entry_count": len(manifest),
        "manifest_file_count": sum(
            entry["type"] == "file" for entry in manifest
        ),
        "important_hashes": important_hashes,
        "training_args_summary": args_metadata,
        "trainer_state_summary": trainer_summary,
        "weight_key_count": weight_structure["key_count"],
        "decoder_keys": weight_structure["decoder_keys_count"],
    }
    write_json(destination / "checkpoint_provenance.json", summary, force=force)
    return summary


def provenance_markdown(
    codi: Mapping[str, Any],
    sircl: Mapping[str, Any],
    references: list[Mapping[str, Any]],
) -> str:
    reference_lines = "\n".join(
        f"- `{item['destination']}` copied from `{item['source']}` "
        f"(SHA256 `{item['source_sha256']}`)"
        for item in references
    )
    return f"""# Original seed11 no-decoder provenance

This directory records the two historical LLaMA-3.2-1B-Instruct checkpoints
used as seed11. The source directories were read in place and were not copied,
renamed, or modified.

## Checkpoints

- CODI: `{codi['absolute_source_path']}`
  - state-dict keys: {codi['weight_key_count']}
  - decoder_keys: **{codi['decoder_keys']}**
  - final global step: {codi['trainer_state_summary']['global_step']}
- CODI+SIRCL: `{sircl['absolute_source_path']}`
  - state-dict keys: {sircl['weight_key_count']}
  - decoder_keys: **{sircl['decoder_keys']}**
  - final global step: {sircl['trainer_state_summary']['global_step']}

Each checkpoint subdirectory contains a complete source manifest with SHA256
for every regular file, hashes for the three critical files, JSON-converted
training arguments, a trainer-state summary, and a complete state-dict key and
tensor-structure report.

## Historical references

{reference_lines}

`paper_reference/paper_table_excerpt.md` is extracted verbatim from the copied
paper Markdown file. New unified T=6 evaluations belong under the experiment's
`evaluation/` tree and must not overwrite these legacy references.
"""


def dry_run_report(args: argparse.Namespace) -> None:
    checkpoints = {
        "codi": canonical(args.codi_checkpoint),
        "codi_sircl": canonical(args.codi_sircl_checkpoint),
    }
    output_root = canonical(args.output_root, must_exist=False)
    print("DRY RUN: no files will be hashed, copied, or written")
    print(f"output_root={output_root}")
    for label, checkpoint in checkpoints.items():
        count = sum(1 for path in checkpoint.rglob("*") if path.is_file())
        print(f"{label}: source={checkpoint} files={count}")
        print(f"{label}: destination={output_root / label}")
    print(f"paper_reference={output_root / 'paper_reference'}")


def main() -> int:
    args = parse_args()
    checkpoint_sources = [args.codi_checkpoint, args.codi_sircl_checkpoint]
    reference_sources = [
        args.codi_result_csv,
        args.codi_sircl_result_csv,
        args.paper_table,
    ]
    for checkpoint in checkpoint_sources:
        validate_checkpoint(checkpoint)
    for reference in reference_sources:
        if not reference.is_file():
            raise FileNotFoundError(f"Reference file does not exist: {reference}")
    assert_safe_destination(args.output_root, checkpoint_sources + reference_sources)

    if args.dry_run:
        dry_run_report(args)
        return 0

    output_root = canonical(args.output_root, must_exist=False)
    if output_root.exists() and any(output_root.iterdir()) and not args.force:
        raise FileExistsError(
            f"{output_root} is not empty; pass --force to refresh generated provenance"
        )

    torch = import_torch()
    codi_summary = build_checkpoint_provenance(
        "CODI",
        args.codi_checkpoint,
        output_root / "codi",
        force=args.force,
        allow_decoder_keys=args.allow_decoder_keys,
        torch=torch,
    )
    sircl_summary = build_checkpoint_provenance(
        "CODI+SIRCL",
        args.codi_sircl_checkpoint,
        output_root / "codi_sircl",
        force=args.force,
        allow_decoder_keys=args.allow_decoder_keys,
        torch=torch,
    )

    paper_dir = output_root / "paper_reference"
    copied = [
        copy_reference(
            args.codi_result_csv,
            paper_dir / "codi_latent6_all_results.csv",
            force=args.force,
        ),
        copy_reference(
            args.codi_sircl_result_csv,
            paper_dir / "codi_sircl_latent5_all_results.csv",
            force=args.force,
        ),
        copy_reference(
            args.paper_table,
            paper_dir / args.paper_table.name,
            force=args.force,
        ),
    ]
    excerpt = extract_paper_table(args.paper_table)
    write_bytes(
        paper_dir / "paper_table_excerpt.md",
        excerpt.encode("utf-8"),
        force=args.force,
    )
    copied.append(
        {
            "source": str(canonical(args.paper_table)),
            "destination": str(
                canonical(paper_dir / "paper_table_excerpt.md", must_exist=False)
            ),
            "size_bytes": len(excerpt.encode("utf-8")),
            "source_sha256": hashlib.sha256(excerpt.encode("utf-8")).hexdigest(),
            "copied_sha256": sha256_file(paper_dir / "paper_table_excerpt.md"),
            "source_document_sha256": sha256_file(args.paper_table),
            "note": "verbatim table block extracted from the source Markdown",
        }
    )
    write_json(paper_dir / "copied_artifacts_manifest.json", copied, force=args.force)
    write_json(
        paper_dir / "legacy_result_rows.json",
        {
            "codi": matching_csv_rows(args.codi_result_csv, "codi"),
            "codi_sircl": matching_csv_rows(
                args.codi_sircl_result_csv, "codi_sircl"
            ),
        },
        force=args.force,
    )
    write_json(
        output_root / "provenance_index.json",
        {
            "schema_version": 1,
            "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "source_policy": "read-only; sources were not copied, renamed, or modified",
            "codi": codi_summary,
            "codi_sircl": sircl_summary,
            "reference_artifacts": copied,
        },
        force=args.force,
    )
    write_bytes(
        output_root / "PROVENANCE.md",
        provenance_markdown(codi_summary, sircl_summary, copied).encode("utf-8"),
        force=args.force,
    )
    print(f"Provenance written to {output_root}")
    print(f"CODI decoder_keys={codi_summary['decoder_keys']}")
    print(f"CODI+SIRCL decoder_keys={sircl_summary['decoder_keys']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, FileExistsError, RuntimeError, TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
