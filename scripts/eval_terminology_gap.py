#!/usr/bin/env python3
"""Evaluate the SAM3 materials terminology-to-visual grounding gap.

Each image is evaluated with every scientific and visual prompt registered for
its concept.  The primary comparison is paired within image: mean visual-prompt
IoU minus mean scientific-term IoU.  This prevents image composition from
confounding the terminology comparison.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from matsam3 import (
    binary_metrics,
    consensus_masks,
    load_concepts,
    paired_gap_summary,
    visual_quality_summary,
)


def load_samples(path: Path, split: str | None, concepts: set[str], max_samples: int | None):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    rows = [row for row in rows if row.get("class_name") in concepts]
    if split:
        rows = [row for row in rows if row.get("split") == split]
    return rows if max_samples is None else rows[:max_samples]


def prepare_sample(sample: dict) -> tuple[Image.Image, np.ndarray]:
    image = Image.open(sample["image"]).convert("RGB")
    labels = np.asarray(Image.open(sample["mask"]))
    if labels.ndim == 3:
        # A small number of MetalDAM PNGs are RGB files containing the same
        # integer class map in every channel. Collapse only when lossless.
        if labels.shape[2] in (3, 4) and np.all(labels[..., :3] == labels[..., :1]):
            labels = labels[..., 0]
        else:
            raise ValueError(
                f"{sample['sample_id']}: multi-channel label is not a repeated class map"
            )
    if labels.ndim != 2:
        raise ValueError(f"{sample['sample_id']}: expected a 2-D class map, got {labels.shape}")
    if sample.get("crop_bottom"):
        crop_bottom = int(sample["crop_bottom"])
        image = image.crop((0, 0, image.width, image.height - crop_bottom))
    if labels.shape[:2] != (image.height, image.width):
        # MetalDAM has two masks that are one row shorter than the nominal
        # scale-bar crop. Preserve labels and remove the extra image row.
        if labels.shape[1] == image.width and 0 <= image.height - labels.shape[0] <= 2:
            image = image.crop((0, 0, image.width, labels.shape[0]))
        else:
            raise ValueError(
                f"{sample['sample_id']}: image/label mismatch "
                f"{(image.height, image.width)} vs {labels.shape}"
            )
    target = labels == int(sample["mask_value"]) if "mask_value" in sample else labels > 0
    return image, target


def mask_union(output: dict, height: int, width: int, args):
    masks = output["masks"].detach().cpu().numpy()
    scores = output["scores"].detach().float().cpu().numpy()
    candidate_queries = int(len(scores))
    if candidate_queries:
        best_index = int(np.argmax(scores))
        top1 = masks[best_index].reshape(height, width).astype(bool)
        max_score = float(scores[best_index])
    else:
        top1 = np.zeros((height, width), dtype=bool)
        max_score = 0.0
    keep = scores >= float(args.threshold)
    masks, scores = masks[keep], scores[keep]
    above_threshold = int(len(scores))
    merged, _, _ = consensus_masks(
        masks,
        scores,
        iou_threshold=args.consensus_iou,
        min_support=1,
        score_threshold=args.consensus_score_threshold,
        min_area_fraction=args.consensus_min_area_fraction,
        max_area_fraction=args.consensus_max_area_fraction,
    )
    pred = merged.any(axis=0) if len(merged) else np.zeros((height, width), dtype=bool)
    return pred, candidate_queries, above_threshold, int(len(merged)), max_score, top1


def write_outputs(rows: list[dict], summary: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "per_prompt.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (output_dir / "per_prompt.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    overall = summary["overall"]
    low, high = overall["gap_bootstrap_95ci"]
    quality = summary["quality_guard"]
    top1 = summary["top1_overall"]
    verdict = "SUPPORTED" if summary["milestone0_passed"] else "NOT YET SUPPORTED"
    lines = [
        "# SAM3 terminology-gap pilot",
        "",
        f"**Decision: {verdict}**",
        "",
        "| Paired samples | Scientific IoU | Visual IoU | Gap | Bootstrap 95% CI |",
        "|---:|---:|---:|---:|---:|",
        f"| {overall['paired_samples']} | {overall['scientific_mean_iou']:.4f} | "
        f"{overall['visual_mean_iou']:.4f} | {overall['visual_minus_scientific_iou']:.4f} | "
        f"[{low:.4f}, {high:.4f}] |",
        "",
        "## Threshold-free top-1 diagnostic",
        "",
        "| Independent units | Scientific top-1 IoU | Visual top-1 IoU | Gap | Bootstrap 95% CI |",
        "|---:|---:|---:|---:|---:|",
        f"| {top1['paired_samples']} | {top1['scientific_mean_iou']:.4f} | "
        f"{top1['visual_mean_iou']:.4f} | {top1['visual_minus_scientific_iou']:.4f} | "
        f"[{top1['gap_bootstrap_95ci'][0]:.4f}, {top1['gap_bootstrap_95ci'][1]:.4f}] |",
        "",
        "## Trivial-mask quality guard",
        "",
        "| Best visual IoU | All-foreground IoU | Improvement | Bootstrap 95% CI |",
        "|---:|---:|---:|---:|",
        f"| {quality['best_visual_mean_iou']:.4f} | {quality['all_foreground_mean_iou']:.4f} | "
        f"{quality['best_visual_minus_all_foreground_iou']:.4f} | "
        f"[{quality['improvement_bootstrap_95ci'][0]:.4f}, {quality['improvement_bootstrap_95ci'][1]:.4f}] |",
        "",
        "The decision rule is deliberately strict: the sample-level paired bootstrap interval for "
        "visual-minus-scientific IoU must be entirely above zero.",
        "",
        "## Prompt-family robustness",
        "",
        "| Concept | Family | N prompts | Mean IoU | Within-image prompt SD |",
        "|---|---|---:|---:|---:|",
    ]
    for item in summary["robustness"]:
        lines.append(
            f"| {item['concept_id']} | {item['prompt_family']} | {item['prompt_count']} | "
            f"{item['mean_iou']:.4f} | {item['mean_within_image_sd']:.4f} |"
        )
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def robustness_summary(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    per_image = defaultdict(list)
    for row in rows:
        key = (row["concept_id"], row["prompt_family"])
        groups[key].append(float(row["iou"]))
        per_image[(row["concept_id"], row["prompt_family"], row["sample_id"])].append(float(row["iou"]))
    output = []
    for (concept_id, family), values in sorted(groups.items()):
        sds = [np.std(v) for (c, f, _), v in per_image.items() if c == concept_id and f == family]
        prompts = {row["prompt"] for row in rows if row["concept_id"] == concept_id and row["prompt_family"] == family}
        output.append({
            "concept_id": concept_id,
            "prompt_family": family,
            "prompt_count": len(prompts),
            "observations": len(values),
            "mean_iou": float(np.mean(values)),
            "mean_within_image_sd": float(np.mean(sds)),
        })
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--concepts", type=Path, default=Path("configs/materials_concepts.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", default=None)
    parser.add_argument("--concept", action="append", default=[])
    parser.add_argument("--families", nargs="+", choices=("scientific", "visual", "negative"), default=("scientific", "visual"))
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--save-masks", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--consensus-iou", type=float, default=0.5)
    parser.add_argument("--consensus-score-threshold", type=float, default=0.0)
    parser.add_argument("--consensus-min-area-fraction", type=float, default=1e-4)
    parser.add_argument("--consensus-max-area-fraction", type=float, default=1.0)
    parser.add_argument("--minimum-pairs", type=int, default=10)
    parser.add_argument(
        "--resampling-unit", choices=("sample_id", "specimen_id"), default="sample_id",
        help="Independent unit for paired bootstrap; use specimen_id for overlapping crops",
    )
    parser.add_argument("--include-empty-targets", action="store_true")
    args = parser.parse_args()

    concepts = load_concepts(args.concepts)
    selected = set(args.concept) if args.concept else set(concepts)
    missing = selected - set(concepts)
    if missing:
        raise SystemExit(f"concepts absent from dictionary: {sorted(missing)}")
    samples = load_samples(args.manifest, args.split, selected, args.max_samples)
    if not samples:
        raise SystemExit("no eligible samples in manifest")
    if not {"scientific", "visual"}.issubset(args.families):
        raise SystemExit("primary gap evaluation requires both scientific and visual families")

    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    model = build_sam3_image_model(
        checkpoint_path=str(args.checkpoint),
        load_from_HF=False,
        device="cuda",
        eval_mode=True,
        compile=False,
    )
    # Keep every query so we can diagnose failures below the operating
    # threshold. Thresholding is applied explicitly in mask_union.
    processor = Sam3Processor(model, confidence_threshold=0.0)
    rows = []
    mask_dir = args.output_dir / "masks"
    if args.save_masks:
        mask_dir.mkdir(parents=True, exist_ok=True)

    for sample_index, sample in enumerate(samples, 1):
        concept_id = sample["class_name"]
        image, target = prepare_sample(sample)
        if not target.any() and not args.include_empty_targets:
            print(json.dumps({"sample_id": sample["sample_id"], "skipped": "empty_target"}))
            continue
        prompt_count = sum(1 for _ in concepts[concept_id].prompts(args.families))
        print(json.dumps({"sample": sample_index, "total": len(samples), "sample_id": sample["sample_id"], "prompts": prompt_count}))
        # The image backbone is prompt-independent. Reuse it across every text
        # variant so the benchmark measures terminology rather than wasting six
        # identical image encodes. set_text_prompt replaces language features.
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            state = processor.set_image(image)
        for family, prompt_index, prompt in concepts[concept_id].prompts(args.families):
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = processor.set_text_prompt(prompt, state)
            pred, candidate_queries, raw_instances, instances, max_score, top1 = mask_union(
                output, image.height, image.width, args
            )
            row = {
                "sample_id": sample["sample_id"],
                "specimen_id": sample.get("specimen_id", "unknown"),
                "source": sample.get("source", "unknown"),
                "split": sample.get("split", "unknown"),
                "concept_id": concept_id,
                "prompt_family": family,
                "prompt_index": prompt_index,
                "prompt": prompt,
                "confidence_threshold": args.threshold,
                "candidate_queries": candidate_queries,
                "max_presence_score": max_score,
                "raw_predicted_instances": raw_instances,
                "predicted_instances": instances,
                **{f"top1_{key}": value for key, value in binary_metrics(top1, target).items()},
                **binary_metrics(pred, target),
            }
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False))
            if args.save_masks:
                safe_family = family.replace("/", "_")
                Image.fromarray((pred * 255).astype(np.uint8)).save(
                    mask_dir / f"{sample['sample_id']}__{safe_family}_{prompt_index}.png"
                )

    overall = paired_gap_summary(
        rows,
        seed=args.seed,
        bootstrap=args.bootstrap,
        minimum_pairs=args.minimum_pairs,
        unit_field=args.resampling_unit,
    )
    quality = visual_quality_summary(
        rows,
        seed=args.seed,
        bootstrap=args.bootstrap,
        minimum_pairs=args.minimum_pairs,
        unit_field=args.resampling_unit,
    )
    top1_rows = []
    for row in rows:
        item = dict(row)
        for metric in ("iou", "dice", "precision", "recall", "pred_area_fraction"):
            item[metric] = row[f"top1_{metric}"]
        top1_rows.append(item)
    top1_overall = paired_gap_summary(
        top1_rows,
        seed=args.seed,
        bootstrap=args.bootstrap,
        minimum_pairs=args.minimum_pairs,
        unit_field=args.resampling_unit,
    )
    top1_quality = visual_quality_summary(
        top1_rows,
        seed=args.seed,
        bootstrap=args.bootstrap,
        minimum_pairs=args.minimum_pairs,
        unit_field=args.resampling_unit,
    )
    summary = {
        "schema_version": 1,
        "manifest": str(args.manifest),
        "checkpoint": str(args.checkpoint),
        "concept_dictionary": str(args.concepts),
        "threshold": args.threshold,
        "overall": {key: value for key, value in overall.items() if key != "pairs"},
        "quality_guard": quality,
        "milestone0_passed": bool(overall["hypothesis_supported"] and quality["quality_supported"]),
        "top1_overall": {key: value for key, value in top1_overall.items() if key != "pairs"},
        "top1_quality_guard": top1_quality,
        "top1_milestone0_passed": bool(
            top1_overall["hypothesis_supported"] and top1_quality["quality_supported"]
        ),
        "paired_results": overall["pairs"],
        "robustness": robustness_summary(rows),
    }
    write_outputs(rows, summary, args.output_dir)
    print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
