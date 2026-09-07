#!/usr/bin/env python3
"""Rasterize Aachen polygon JSONL into image-level masks and splits."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def split_for(sample_id: str) -> str:
    x = int(hashlib.sha1(sample_id.encode()).hexdigest()[:8], 16) % 100
    return "test" if x < 15 else "val" if x < 25 else "train"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mask-dir", type=Path, required=True)
    args = p.parse_args()
    groups = defaultdict(list)
    with args.input.open(encoding="utf-8") as f:
        for row in map(json.loads, f):
            groups[row["image"]].append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.mask_dir.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        for image_path, rows in sorted(groups.items()):
            image = Image.open(image_path)
            mask = Image.new("L", image.size, 0)
            draw = ImageDraw.Draw(mask)
            for row in rows:
                polygon = [tuple(x) for x in row["polygon"]]
                draw.polygon(polygon, fill=255)
            mask_path = args.mask_dir / f"{Path(image_path).stem}_mask.png"
            mask.save(mask_path)
            sample_id = Path(image_path).stem
            # Use the largest annotated polygon as a deterministic exemplar
            # box while retaining the union of all polygons as the target.
            exemplar = max(rows, key=lambda r: len(r["polygon"]))["polygon"]
            xs = [p[0] for p in exemplar]
            ys = [p[1] for p in exemplar]
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            exemplar_box = [
                ((x0 + x1) / 2) / image.width,
                ((y0 + y1) / 2) / image.height,
                (x1 - x0) / image.width,
                (y1 - y0) / image.height,
            ]
            result = {
                "sample_id": sample_id,
                "image": image_path,
                "mask": str(mask_path.resolve()),
                "class_name": "martensite-austenite",
                "specimen_id": sample_id,
                "split": split_for(sample_id),
                "label_type": "semantic_mask",
                "label_quality": "expert",
                "source": "Aachen-Heerlen",
                "polygon_count": len(rows),
                "exemplar_box": exemplar_box,
            }
            out.write(json.dumps(result) + "\n")
    print(f"wrote {len(groups)} image-level samples to {args.output}")


if __name__ == "__main__":
    main()
