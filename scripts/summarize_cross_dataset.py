#!/usr/bin/env python3
"""Aggregate cross-dataset SAM3 metrics into JSON and Markdown tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    args = p.parse_args()
    rows = []
    for metrics in sorted(args.root.glob("*/metrics.jsonl")):
        records = [json.loads(line) for line in metrics.open() if line.strip()]
        if not records:
            continue
        name = metrics.parent.name
        dataset, method = name.split("_", 1)
        rows.append({
            "dataset": dataset,
            "method": method,
            "samples": len(records),
            "mean_binary_iou": float(np.mean([r["binary_iou"] for r in records])),
            "mean_raw_instances": float(np.mean([r.get("raw_predicted_instances", r["predicted_instances"]) for r in records])),
            "mean_consensus_instances": float(np.mean([r["predicted_instances"] for r in records])),
            "mean_gt_instances": float(np.mean([r["ground_truth_instances"] for r in records])),
        })
    (args.root / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    header = "| Dataset | Method | N | Mean Binary IoU | Raw instances | Consensus instances | GT instances |\n|---|---|---:|---:|---:|---:|---:|\n"
    body = "".join(
        f"| {r['dataset']} | {r['method']} | {r['samples']} | {r['mean_binary_iou']:.4f} | "
        f"{r['mean_raw_instances']:.2f} | {r['mean_consensus_instances']:.2f} | {r['mean_gt_instances']:.2f} |\n"
        for r in rows
    )
    (args.root / "summary.md").write_text(header + body, encoding="utf-8")
    print(header + body)


if __name__ == "__main__":
    main()
