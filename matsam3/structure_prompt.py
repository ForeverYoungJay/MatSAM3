"""MatSAM-inspired, training-free proposal generation for SAM3.

The original MatSAM uses Canny/OTSU centroids plus grids.  This module keeps
that idea but returns normalized boxes that can be consumed by SAM3's released
geometric-prompt API.  It is deliberately model-agnostic so the material LLM
can choose ``polycrystalline`` or ``multiphase`` from image metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class StructureProposal:
    """A normalized SAM3 box proposal and its provenance."""

    box: tuple[float, float, float, float]  # cx, cy, w, h
    source: str
    score: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _grid(side: int) -> np.ndarray:
    side = max(1, int(side))
    offset = 0.5 / side
    values = np.linspace(offset, 1.0 - offset, side)
    xx, yy = np.meshgrid(values, values)
    return np.stack([xx.ravel(), yy.ravel()], axis=1)


def _box_from_contour(contour: np.ndarray, width: int, height: int) -> tuple[float, float, float, float]:
    x, y, w, h = contour
    cx, cy = (x + 0.5 * w) / width, (y + 0.5 * h) / height
    return (float(cx), float(cy), float(w / width), float(h / height))


def generate_structure_proposals(
    image: np.ndarray,
    category: str = "multiphase",
    grid_side: int = 4,
    max_regions: int = 24,
    min_area_fraction: float = 0.002,
    edge_margin: float = 0.03,
) -> list[StructureProposal]:
    """Generate MatSAM-style boxes from a microscopy image.

    ``category`` is either ``polycrystalline`` (Canny regions) or
    ``multiphase`` (Otsu regions).  The output is deterministic and safe to
    use as one member of a prompt ensemble; it is not a replacement for the
    material LLM or SAM3.
    """

    if image.ndim == 3:
        gray = np.mean(image[..., :3], axis=2).astype(np.uint8)
    elif image.ndim == 2:
        gray = image.astype(np.uint8)
    else:
        raise ValueError("image must be HxW or HxWx3")
    height, width = gray.shape
    try:
        import cv2
    except ImportError:  # pragma: no cover - lightweight Raven fallback
        cv2 = None

    category = category.lower().strip()
    if category not in {"polycrystalline", "multiphase"}:
        raise ValueError("category must be 'polycrystalline' or 'multiphase'")
    if category == "polycrystalline":
        if cv2 is not None:
            binary = cv2.Canny(gray, 80, 130)
            binary = cv2.dilate(binary, np.ones((5, 5), np.uint8), iterations=1)
        else:
            from scipy import ndimage
            gx = ndimage.sobel(gray.astype(np.float32), axis=1)
            gy = ndimage.sobel(gray.astype(np.float32), axis=0)
            binary = (np.hypot(gx, gy) > np.percentile(np.hypot(gx, gy), 80)).astype(np.uint8) * 255
            binary = ndimage.binary_dilation(binary > 0, iterations=2).astype(np.uint8) * 255
        source = "matsam-canny"
    else:
        if cv2 is not None:
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            from scipy import ndimage
            blurred = ndimage.gaussian_filter(gray.astype(np.float32), sigma=1.2)
            hist, edges = np.histogram(blurred, bins=256, range=(0, 255))
            weight = np.cumsum(hist)
            mean = np.cumsum(hist * np.arange(256))
            between = (mean[-1] * weight - mean) ** 2 / (weight * (weight[-1] - weight) + 1e-8)
            threshold = int(np.nanargmax(between))
            binary = (blurred > threshold).astype(np.uint8) * 255
        source = "matsam-otsu"

    min_area = float(height * width) * float(min_area_fraction)
    regions: list[StructureProposal] = []
    if cv2 is not None:
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        components = [(cv2.boundingRect(c), cv2.contourArea(c)) for c in contours]
    else:
        from scipy import ndimage
        labels, count = ndimage.label(binary > 0)
        components = []
        for slc in ndimage.find_objects(labels):
            if slc is None:
                continue
            y0, y1 = slc[0].start, slc[0].stop
            x0, x1 = slc[1].start, slc[1].stop
            components.append(((x0, y0, x1 - x0, y1 - y0), float((y1 - y0) * (x1 - x0))))
    for (x, y, w, h), area in components:
        if area < min_area or w < 2 or h < 2:
            continue
        box = _box_from_contour((x, y, w, h), width, height)
        # Prefer compact, non-border regions while retaining edge objects.
        touches_edge = x <= edge_margin * width or y <= edge_margin * height or x + w >= (1 - edge_margin) * width or y + h >= (1 - edge_margin) * height
        score = float(area / (w * h + 1e-6)) * (0.85 if touches_edge else 1.0)
        regions.append(StructureProposal(box, source + ("-edge" if touches_edge else ""), score))
    regions.sort(key=lambda p: p.score, reverse=True)
    regions = regions[: max(0, int(max_regions))]

    # Add a small grid to recover regions missed by coarse pre-segmentation.
    cell_w, cell_h = 1.0 / max(1, grid_side), 1.0 / max(1, grid_side)
    grid_props = [StructureProposal((float(cx), float(cy), cell_w, cell_h), "matsam-grid", 0.0) for cx, cy in _grid(grid_side)]
    return regions + grid_props


def deduplicate_proposals(proposals: Iterable[StructureProposal], iou_threshold: float = 0.85) -> list[StructureProposal]:
    """Greedy NMS for normalized cxcywh proposals."""
    ordered = sorted(proposals, key=lambda p: p.score, reverse=True)
    kept: list[StructureProposal] = []
    for candidate in ordered:
        cx, cy, w, h = candidate.box
        a = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        duplicate = False
        for other in kept:
            ox, oy, ow, oh = other.box
            b = (ox - ow / 2, oy - oh / 2, ox + ow / 2, oy + oh / 2)
            inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            union = w * h + ow * oh - inter
            if union > 0 and inter / union >= iou_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return kept


__all__ = ["StructureProposal", "generate_structure_proposals", "deduplicate_proposals"]
