"""Prompt-ensemble mask consensus and duplicate suppression."""

from __future__ import annotations

import numpy as np


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def consensus_masks(
    masks: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.5,
    min_support: int = 1,
    score_threshold: float = 0.0,
    min_area_fraction: float = 1e-4,
    max_area_fraction: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge masks proposed by different prompts into consensus instances.

    Masks with IoU >= ``iou_threshold`` form one cluster.  Pixels are merged
    by a score-weighted vote, and low-confidence clusters are discarded. The
    returned support count makes ensemble agreement measurable.
    """
    arr = np.asarray(masks).astype(bool)
    if arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim != 3:
        raise ValueError("masks must have shape [N,H,W] or [N,1,H,W]")
    sc = np.asarray(scores, dtype=np.float32).reshape(-1)
    if len(sc) != len(arr):
        raise ValueError("scores and masks must have matching first dimension")
    if len(arr) == 0:
        return arr.astype(bool), np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32)
    area_fraction = arr.reshape(len(arr), -1).mean(axis=1)
    keep = np.flatnonzero(
        (sc >= float(score_threshold))
        & (area_fraction >= float(min_area_fraction))
        & (area_fraction <= float(max_area_fraction))
    )
    if len(keep) == 0:
        return np.zeros((0,) + arr.shape[1:], dtype=bool), np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32)
    order = keep[np.argsort(sc[keep])[::-1]]
    clusters: list[list[int]] = []
    for idx in order:
        for cluster in clusters:
            if any(_iou(arr[idx], arr[j]) >= iou_threshold for j in cluster):
                cluster.append(int(idx))
                break
        else:
            clusters.append([int(idx)])
    merged, merged_scores, supports = [], [], []
    for cluster in clusters:
        if len(cluster) < int(min_support):
            continue
        weights = np.maximum(sc[cluster], 1e-6)
        vote = np.average(arr[cluster].astype(np.float32), axis=0, weights=weights)
        # A permissive 0.5 vote keeps a target visible to one prompt while
        # reducing duplicate masks from neighboring prompts.
        merged.append(vote >= 0.5)
        merged_scores.append(float(np.average(sc[cluster], weights=weights)))
        supports.append(len(cluster))
    if not merged:
        return np.zeros((0,) + arr.shape[1:], dtype=bool), np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32)
    return np.stack(merged), np.asarray(merged_scores, dtype=np.float32), np.asarray(supports, dtype=np.int32)


__all__ = ["consensus_masks"]
