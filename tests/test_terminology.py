import numpy as np

from matsam3.terminology import binary_metrics, paired_gap_summary, visual_quality_summary


def test_binary_metrics_exact_and_disjoint():
    target = np.array([[1, 0], [0, 0]], dtype=bool)
    assert binary_metrics(target, target)["iou"] == 1.0
    pred = np.array([[0, 1], [0, 0]], dtype=bool)
    assert binary_metrics(pred, target)["iou"] == 0.0


def test_paired_gap_averages_prompts_within_sample():
    rows = []
    for sample in ("a", "b"):
        rows.extend([
            {"concept_id": "x", "sample_id": sample, "prompt_family": "scientific", "iou": 0.1},
            {"concept_id": "x", "sample_id": sample, "prompt_family": "scientific", "iou": 0.3},
            {"concept_id": "x", "sample_id": sample, "prompt_family": "visual", "iou": 0.6},
        ])
    result = paired_gap_summary(rows, bootstrap=100, minimum_pairs=2)
    assert result["paired_samples"] == 2
    assert np.isclose(result["visual_minus_scientific_iou"], 0.4)
    assert result["hypothesis_supported"]


def test_visual_quality_guard_rejects_full_foreground_equivalent():
    rows = [
        {"concept_id": "x", "sample_id": str(i), "prompt_family": "visual",
         "iou": 0.2, "target_area_fraction": 0.2, "pred_area_fraction": 1.0}
        for i in range(3)
    ]
    result = visual_quality_summary(rows, bootstrap=100, minimum_pairs=3)
    assert result["best_visual_minus_all_foreground_iou"] == 0.0
    assert not result["quality_supported"]


def test_specimen_resampling_averages_over_crops_before_pairing():
    rows = []
    for sample, scientific, visual in (("crop1", 0.1, 0.5), ("crop2", 0.3, 0.7)):
        rows.extend([
            {"concept_id": "x", "sample_id": sample, "specimen_id": "parent",
             "prompt_family": "scientific", "iou": scientific},
            {"concept_id": "x", "sample_id": sample, "specimen_id": "parent",
             "prompt_family": "visual", "iou": visual},
        ])
    result = paired_gap_summary(
        rows, bootstrap=100, minimum_pairs=1, unit_field="specimen_id"
    )
    assert result["paired_samples"] == 1
    assert result["resampling_unit"] == "specimen_id"
    assert np.isclose(result["visual_minus_scientific_iou"], 0.4)
