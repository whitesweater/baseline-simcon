#!/usr/bin/env python3
"""Materialize the cached CommonsenseQA-CoT dataset in Coconut JSON format."""

import argparse
import hashlib
import json
from pathlib import Path
import re

from datasets import load_dataset


DATASET_ID = "zen-E/CommonsenseQA-GPT4omini"


def absolute_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path.cwd() / path


def split_cot(cot):
    cot = str(cot).strip()
    if not cot:
        return []
    segments = re.split(r"(?<=[.!?])\s+|\n+", cot)
    return [segment.strip() for segment in segments if segment.strip()]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as in_f:
        for chunk in iter(lambda: in_f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    output_dir = absolute_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(DATASET_ID, cache_dir=args.cache_dir)

    manifest = {
        "source": DATASET_ID,
        "cache_dir": str(absolute_path(args.cache_dir)),
        "splits": {},
        "step_segmentation": r"(?<=[.!?])\s+|\n+",
    }
    split_names = {"train": "train", "validation": "validation"}
    for source_split, output_split in split_names.items():
        rows = [
            {
                "question": str(row["question"]).strip(),
                "steps": split_cot(row.get("cot", "")),
                "answer": str(row["answer"]).strip(),
            }
            for row in dataset[source_split]
        ]
        output_path = output_dir / f"commonsense_{output_split}.json"
        output_path.write_text(
            json.dumps(rows, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        step_counts = [len(row["steps"]) for row in rows]
        manifest["splits"][output_split] = {
            "path": str(output_path),
            "rows": len(rows),
            "sha256": sha256(output_path),
            "empty_cot_rows": sum(count == 0 for count in step_counts),
            "rows_with_at_least_3_steps": sum(count >= 3 for count in step_counts),
        }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
