#!/usr/bin/env python3
"""Split the 2x2 distance-to-final-token boxplot figure into four PNG files."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

from PIL import Image


REFERENCE_SIZE = (2085, 1477)

# Boxes are measured on REFERENCE_SIZE and scaled for matching layouts rendered
# at a different resolution. They keep per-panel titles, axes, labels, and ticks.
DEFAULT_CROPS = {
    "codi": (0, 90, 1040, 790),
    "codi_sircl": (1038, 90, 2085, 790),
    "simcot": (0, 790, 1040, 1477),
    "simcot_sircl": (1038, 790, 2085, 1477),
}


Box = Tuple[int, int, int, int]
Size = Tuple[int, int]


def scale_box(box: Box, size: Size) -> Box:
    ref_w, ref_h = REFERENCE_SIZE
    width, height = size
    left, top, right, bottom = box
    return (
        round(left * width / ref_w),
        round(top * height / ref_h),
        round(right * width / ref_w),
        round(bottom * height / ref_h),
    )


def parse_crop(value: str) -> Tuple[str, Box]:
    try:
        name, coords = value.split(":", 1)
        left, top, right, bottom = (int(part) for part in coords.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "crop must use format name:left,top,right,bottom"
        ) from exc
    if not name:
        raise argparse.ArgumentTypeError("crop name cannot be empty")
    if left >= right or top >= bottom:
        raise argparse.ArgumentTypeError("crop box must have left < right and top < bottom")
    return name, (left, top, right, bottom)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Split a 2x2 distance-to-final-token boxplot PNG into four panels."
    )
    parser.add_argument(
        "input",
        nargs="?",
        default="02_distance_to_final_boxplots.png",
        type=Path,
        help="Input PNG path.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        help="Directory for split PNGs. Defaults to '<input stem>_split'.",
    )
    parser.add_argument(
        "--crop",
        action="append",
        type=parse_crop,
        help="Override/add a crop as name:left,top,right,bottom. Repeat as needed.",
    )
    args = parser.parse_args()

    input_path = args.input
    output_dir = args.output_dir or input_path.with_name(f"{input_path.stem}_split")

    crops = dict(DEFAULT_CROPS)
    if args.crop:
        crops = dict(args.crop)

    output_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(input_path) as image:
        for name, box in crops.items():
            scaled_box = scale_box(box, image.size)
            panel = image.crop(scaled_box)
            output_path = output_dir / f"{input_path.stem}_{name}.png"
            panel.save(output_path)
            print(f"wrote {output_path} {panel.size[0]}x{panel.size[1]}")


if __name__ == "__main__":
    main()
