#!/usr/bin/env python3
"""Convert public materials datasets into the MatSAM3-VL JSONL manifest.

The converter is intentionally conservative: it never invents masks and marks
missing/weak labels explicitly. Run with
``--dataset emps|aachen|uhcs|metaldam|niwc``.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re
from pathlib import Path


def write_jsonl(rows, output: Path) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        count = 0
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def convert_emps(root: Path):
    metadata = root / "metadata.csv"
    if not metadata.exists():
        raise FileNotFoundError(f"missing {metadata}")
    with metadata.open(newline="", encoding="utf-8") as f:
        for item in csv.DictReader(f):
            filename = item["filename"]
            image = root / "images" / filename
            mask = root / "segmaps" / filename
            if not image.exists() or not mask.exists():
                continue
            yield {
                "sample_id": Path(filename).stem,
                "image": str(image.resolve()),
                "mask": str(mask.resolve()),
                "class_name": "particle",
                "specimen_id": item.get("doi", "unknown"),
                "split": "unassigned",
                "label_type": "instance_mask",
                "label_quality": "expert",
                "source": "EMPS",
                "regions": ast.literal_eval(item["regions"]),
            }


def convert_aachen(root: Path):
    # Figshare exports vary slightly; identify the annotation CSV by columns.
    for table in sorted(root.rglob("*.csv")):
        with table.open(newline="", encoding="utf-8-sig") as f:
            sample = f.read(4096)
            f.seek(0)
            first_line = sample.splitlines()[0] if sample.splitlines() else ""
            delimiter = ";" if ";" in first_line else ","
            rows = list(csv.DictReader(f, delimiter=delimiter))
        if not rows:
            continue
        keys = {k for k in rows[0] if k}
        image_key = next((k for k in keys if k.lower() in {"image_url", "filename", "image"}), None)
        polygon_key = next((k for k in keys if k.lower() in {"polygon", "points", "poi"}), None)
        if not image_key or not polygon_key:
            continue
        for i, row in enumerate(rows):
            image_ref = root / row[image_key]
            if not image_ref.exists():
                matches = list(root.rglob(Path(row[image_key]).name))
                image_ref = matches[0] if matches else image_ref
            try:
                polygon = ast.literal_eval(row[polygon_key])
            except (ValueError, SyntaxError):
                continue
            yield {
                "sample_id": f"aachen_{i:06d}",
                "image": str(image_ref.resolve()),
                "mask": None,
                "class_name": "martensite-austenite",
                "specimen_id": row.get("sample", row.get("image_url", "unknown")),
                "split": "unassigned",
                "label_type": "polygon",
                "label_quality": "expert",
                "source": "Aachen-Heerlen",
                "polygon": polygon,
            }


def convert_uhcs(root: Path):
    # Supports extracted NIST/UHCS layouts where image and mask share a stem.
    image_ext = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    files = [p for p in root.rglob("*") if p.suffix.lower() in image_ext]
    for image in sorted(files):
        stem = image.stem.lower()
        if any(x in stem for x in ("mask", "label", "seg")):
            continue
        candidates = [
            image.with_name(image.stem + suffix + image.suffix)
            for suffix in ("_mask", "_label", "_seg", "-mask", "-label")
        ]
        mask = next((p for p in candidates if p.exists()), None)
        if mask is None:
            continue
        yield {
            "sample_id": image.stem,
            "image": str(image.resolve()),
            "mask": str(mask.resolve()),
            "class_name": "microstructure",
            "specimen_id": image.parent.name,
            "split": "unassigned",
            "label_type": "semantic_mask",
            "label_quality": "expert",
            "source": "UHCS/NIST",
        }


def convert_metaldam(root: Path, target: str = "austenite"):
    """Convert MetalDAM semantic class labels to binary concept manifests."""
    base = root / "labeled" / "MetalDAM" if (root / "labeled" / "MetalDAM").exists() else root
    values = {"matrix": 0, "austenite": 1, "martensite-austenite": 2,
              "precipitate": 3, "defect": 4}
    if target not in values:
        raise ValueError(f"unknown MetalDAM target {target}; choose from {sorted(values)}")
    images = sorted((base / "images").glob("*.jpg"))
    n = len(images)
    for i, image in enumerate(images):
        label = base / "labels" / f"{image.stem}.png"
        if not label.exists():
            continue
        yield {
            "sample_id": f"metaldam_{image.stem}_{target.replace('-', '_')}",
            "image": str(image.resolve()),
            "mask": str(label.resolve()),
            "mask_value": values[target],
            "class_name": target,
            "specimen_id": image.stem,
            "split": "val" if i >= max(1, int(0.8 * n)) else "train",
            "label_type": "semantic_mask",
            "label_quality": "expert",
            "source": "MetalDAM",
            "modality": "SEM",
            "crop_bottom": 65,
        }


def convert_niwc(root: Path, target: str, augmentation: str = "HorizontalFlip"):
    """Convert the Zenodo Ni-WC SEM masks without treating augmentations as samples.

    The release has four parent SEM images, 45 overlapping crops, and nine
    augmentations per crop. Selecting exactly one augmentation prevents the
    manifest from multiplying identical annotated fields of view by nine.
    Raw mask values follow the Supervisely export order used by the paper; the
    training pipeline subtracts one via ``reduce_zero_label=True``.
    """
    values = {
        "matrix": 1,
        "porosity": 2,
        "carbide-particle": 3,
        "dilution-band": 4,
        "reprecipitated-carbide": 5,
    }
    if target not in values:
        raise ValueError(f"unknown Ni-WC target {target}; choose from {sorted(values)}")
    image_dir = root / "AugmentedImages"
    mask_dir = root / "AugmentedMasks"
    pattern = re.compile(
        rf"^(sem\d+)_x(\d+)_y(\d+)_{re.escape(augmentation)}\.bmp$",
        re.IGNORECASE,
    )
    for image in sorted(image_dir.glob(f"*_{augmentation}.bmp")):
        match = pattern.match(image.name)
        if not match:
            continue
        mask = mask_dir / image.name
        if not mask.exists():
            continue
        parent, x, y = match.groups()
        crop_id = f"{parent}_x{x}_y{y}"
        yield {
            "sample_id": f"niwc_{crop_id}_{target.replace('-', '_')}",
            "image": str(image.resolve()),
            "mask": str(mask.resolve()),
            "mask_value": values[target],
            "class_name": target,
            "specimen_id": parent.lower(),
            "field_of_view_id": crop_id.lower(),
            "split": "external-pilot",
            "label_type": "semantic_mask",
            "label_quality": "expert",
            "source": "Ni-WC Zenodo 17315241",
            "source_doi": "10.5281/zenodo.17315241",
            "license": "CC-BY-4.0",
            "modality": "SEM-BSE",
            "augmentation": augmentation,
        }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=("emps", "aachen", "uhcs", "metaldam", "niwc"), required=True)
    p.add_argument("--target", default="austenite", help="Dataset-specific class target")
    p.add_argument("--augmentation", default="HorizontalFlip", help="Ni-WC augmentation to retain")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.dataset == "metaldam":
        fn = lambda root: convert_metaldam(root, args.target)
    elif args.dataset == "niwc":
        fn = lambda root: convert_niwc(root, args.target, args.augmentation)
    else:
        fn = {"emps": convert_emps, "aachen": convert_aachen, "uhcs": convert_uhcs}[args.dataset]
    count = write_jsonl(fn(args.root), args.output)
    print(f"wrote {count} samples to {args.output}")


if __name__ == "__main__":
    main()
