"""Materials terminology benchmark schema and aggregation utilities."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class ConceptPrompts:
    concept_id: str
    scientific_terms: tuple[str, ...]
    visual_prompts: tuple[str, ...]
    hard_negatives: tuple[str, ...] = ()

    def prompts(self, families: Iterable[str] = ("scientific", "visual")):
        for family in families:
            values = {
                "scientific": self.scientific_terms,
                "visual": self.visual_prompts,
                "negative": self.hard_negatives,
            }.get(family)
            if values is None:
                raise ValueError(f"unknown prompt family: {family}")
            for index, prompt in enumerate(values):
                yield family, index, prompt


def load_concepts(path: str | Path) -> dict[str, ConceptPrompts]:
    """Load a JSON-compatible YAML file without requiring PyYAML."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = payload.get("concepts", payload)
    concepts = {}
    for concept_id, item in raw.items():
        scientific = tuple(str(x).strip() for x in item.get("scientific_terms", []) if str(x).strip())
        visual = tuple(str(x).strip() for x in item.get("visual_prompts", []) if str(x).strip())
        negatives = tuple(str(x).strip() for x in item.get("hard_negatives", []) if str(x).strip())
        if not scientific or not visual:
            raise ValueError(f"{concept_id} needs scientific_terms and visual_prompts")
        concepts[concept_id] = ConceptPrompts(concept_id, scientific, visual, negatives)
    if not concepts:
        raise ValueError("concept dictionary is empty")
    return concepts


def binary_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    pred, target = np.asarray(pred, dtype=bool), np.asarray(target, dtype=bool)
    if pred.shape != target.shape:
        raise ValueError("prediction and target shapes differ")
    tp = int(np.logical_and(pred, target).sum())
    fp = int(np.logical_and(pred, ~target).sum())
    fn = int(np.logical_and(~pred, target).sum())
    union = tp + fp + fn
    return {
        "iou": tp / union if union else 1.0,
        "dice": (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0,
        "precision": tp / (tp + fp) if (tp + fp) else (1.0 if not target.any() else 0.0),
        "recall": tp / (tp + fn) if (tp + fn) else 1.0,
        "pred_area_fraction": float(pred.mean()),
        "target_area_fraction": float(target.mean()),
    }


def paired_gap_summary(
    rows: list[dict], *, seed: int = 2026, bootstrap: int = 5000,
    minimum_pairs: int = 10, unit_field: str = "sample_id",
) -> dict:
    """Summarize visual-minus-scientific IoU using independent-unit pairs."""
    grouped: dict[tuple[str, str], dict[str, list[float]]] = {}
    for row in rows:
        if row["prompt_family"] not in {"scientific", "visual"}:
            continue
        if unit_field not in row:
            raise ValueError(f"row is missing resampling unit field: {unit_field}")
        key = (row["concept_id"], row[unit_field])
        grouped.setdefault(key, {"scientific": [], "visual": []})[row["prompt_family"]].append(float(row["iou"]))
    pairs = []
    for (concept_id, unit_id), scores in grouped.items():
        if scores["scientific"] and scores["visual"]:
            scientific = float(np.mean(scores["scientific"]))
            visual = float(np.mean(scores["visual"]))
            pairs.append({
                "concept_id": concept_id,
                "unit_id": unit_id,
                "scientific_iou": scientific,
                "visual_iou": visual,
                "gap": visual - scientific,
            })
    if not pairs:
        raise ValueError("no paired scientific/visual results")
    gaps = np.asarray([x["gap"] for x in pairs], dtype=np.float64)
    rng = np.random.default_rng(seed)
    if bootstrap > 0:
        indices = rng.integers(0, len(gaps), size=(bootstrap, len(gaps)))
        boot_means = gaps[indices].mean(axis=1)
        low, high = np.quantile(boot_means, [0.025, 0.975])
    else:
        low = high = float("nan")
    return {
        "paired_samples": len(pairs),
        "resampling_unit": unit_field,
        "scientific_mean_iou": float(np.mean([x["scientific_iou"] for x in pairs])),
        "visual_mean_iou": float(np.mean([x["visual_iou"] for x in pairs])),
        "visual_minus_scientific_iou": float(gaps.mean()),
        "gap_bootstrap_95ci": [float(low), float(high)],
        "gap_positive_fraction": float((gaps > 0).mean()),
        "minimum_pairs": int(minimum_pairs),
        "hypothesis_supported": bool(len(pairs) >= minimum_pairs and low > 0),
        "pairs": pairs,
    }


def visual_quality_summary(
    rows: list[dict], *, seed: int = 2026, bootstrap: int = 5000,
    minimum_pairs: int = 10, unit_field: str = "sample_id",
) -> dict:
    """Test the best visual prompt against the all-foreground trivial mask."""
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        if row["prompt_family"] == "visual":
            if unit_field not in row:
                raise ValueError(f"row is missing resampling unit field: {unit_field}")
            grouped.setdefault((row["concept_id"], row[unit_field]), []).append(row)
    deltas, best_scores, baselines = [], [], []
    for unit_rows in grouped.values():
        by_prompt: dict[str, list[float]] = {}
        by_sample: dict[str, float] = {}
        for row in unit_rows:
            prompt_key = str(row.get("prompt", row.get("prompt_index", "default")))
            by_prompt.setdefault(prompt_key, []).append(float(row["iou"]))
            by_sample[row["sample_id"]] = float(row["target_area_fraction"])
        best = max(float(np.mean(values)) for values in by_prompt.values())
        foreground = float(np.mean(list(by_sample.values())))
        best_scores.append(best)
        baselines.append(foreground)
        deltas.append(best - foreground)
    if not deltas:
        raise ValueError("no visual-prompt results")
    values = np.asarray(deltas, dtype=np.float64)
    rng = np.random.default_rng(seed)
    if bootstrap > 0:
        indices = rng.integers(0, len(values), size=(bootstrap, len(values)))
        low, high = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
    else:
        low = high = float("nan")
    visual_rows = [row for row in rows if row["prompt_family"] == "visual"]
    return {
        "paired_samples": len(values),
        "resampling_unit": unit_field,
        "best_visual_mean_iou": float(np.mean(best_scores)),
        "all_foreground_mean_iou": float(np.mean(baselines)),
        "best_visual_minus_all_foreground_iou": float(values.mean()),
        "improvement_bootstrap_95ci": [float(low), float(high)],
        "improvement_positive_fraction": float((values > 0).mean()),
        "visual_response_rate": float(np.mean([float(row["pred_area_fraction"]) > 0 for row in visual_rows])),
        "near_full_frame_rate": float(np.mean([float(row["pred_area_fraction"]) > 0.9 for row in visual_rows])),
        "minimum_pairs": int(minimum_pairs),
        "quality_supported": bool(len(values) >= minimum_pairs and low > 0),
    }


__all__ = [
    "ConceptPrompts", "binary_metrics", "load_concepts", "paired_gap_summary",
    "visual_quality_summary",
]
