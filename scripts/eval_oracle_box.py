#!/usr/bin/env python3
"""Measure SAM3's mask ceiling using one GT-derived visual-exemplar box.

The largest connected target component supplies a positive box. We report both
full-class retrieval IoU and an oracle-selected local component IoU. The latter
separates mask quality from the ability to retrieve every instance in an image.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from matsam3 import binary_metrics
from scripts.eval_terminology_gap import load_samples, prepare_sample


def largest_component(target: np.ndarray) -> tuple[np.ndarray, list[float]]:
    labels, count = ndimage.label(target)
    if count == 0:
        raise ValueError("target mask is empty")
    areas = np.bincount(labels.ravel())[1:]
    component = labels == int(np.argmax(areas) + 1)
    ys, xs = np.nonzero(component)
    height, width = target.shape
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    # Processor boxes are normalized [center_x, center_y, width, height].
    box = [
        ((x0 + x1) / 2) / width,
        ((y0 + y1) / 2) / height,
        (x1 - x0) / width,
        (y1 - y0) / height,
    ]
    return component, box


def bootstrap_parent_mean(rows: list[dict], key: str, seed: int, bootstrap: int) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[row["specimen_id"]].append(float(row[key]))
    values = np.asarray([np.mean(items) for items in groups.values()], dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(bootstrap, len(values)))
    low, high = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
    return {
        "mean": float(values.mean()),
        "bootstrap_95ci": [float(low), float(high)],
        "parent_images": len(values),
        "parent_values": {unit: float(np.mean(items)) for unit, items in groups.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    samples = load_samples(args.manifest, None, set(), None)
    # load_samples requires a concept filter; this benchmark accepts every row.
    if not samples:
        with args.manifest.open(encoding="utf-8") as stream:
            samples = [json.loads(line) for line in stream if line.strip()]

    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    model = build_sam3_image_model(
        checkpoint_path=str(args.checkpoint), load_from_HF=False, device="cuda",
        eval_mode=True, compile=False,
    )
    processor = Sam3Processor(model, confidence_threshold=0.0)
    rows = []
    for index, sample in enumerate(samples, 1):
        image, target = prepare_sample(sample)
        if not target.any():
            continue
        component, box = largest_component(target)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = processor.set_image(image)
            output = processor.add_geometric_prompt(box, True, state)
        masks = output["masks"].detach().cpu().numpy().reshape(-1, image.height, image.width).astype(bool)
        scores = output["scores"].detach().float().cpu().numpy()
        keep = scores >= args.threshold
        union = masks[keep].any(axis=0) if keep.any() else np.zeros_like(target)
        top_index = int(np.argmax(scores)) if len(scores) else None
        top = masks[top_index] if top_index is not None else np.zeros_like(target)
        component_ious = [binary_metrics(mask, component)["iou"] for mask in masks]
        row = {
            "sample_id": sample["sample_id"],
            "specimen_id": sample.get("specimen_id", "unknown"),
            "concept_id": sample["class_name"],
            "candidate_queries": int(len(scores)),
            "above_threshold": int(keep.sum()),
            "max_presence_score": float(scores.max()) if len(scores) else 0.0,
            "component_area_fraction": float(component.mean()),
            "target_area_fraction": float(target.mean()),
            "box_cxcywh": box,
            "class_union_iou": binary_metrics(union, target)["iou"],
            "top1_class_iou": binary_metrics(top, target)["iou"],
            "top1_component_iou": binary_metrics(top, component)["iou"],
            "best_component_iou": float(max(component_ious, default=0.0)),
        }
        rows.append(row)
        print(json.dumps({"sample": index, "total": len(samples), **row}))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "per_sample.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    with (args.output_dir / "per_sample.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = {
        "schema_version": 1,
        "oracle": "largest-target-component-positive-box",
        "threshold": args.threshold,
        "samples": len(rows),
        "class_union_iou": bootstrap_parent_mean(rows, "class_union_iou", args.seed, args.bootstrap),
        "top1_class_iou": bootstrap_parent_mean(rows, "top1_class_iou", args.seed, args.bootstrap),
        "top1_component_iou": bootstrap_parent_mean(rows, "top1_component_iou", args.seed, args.bootstrap),
        "best_component_iou": bootstrap_parent_mean(rows, "best_component_iou", args.seed, args.bootstrap),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
