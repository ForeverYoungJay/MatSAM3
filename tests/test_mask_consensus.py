import numpy as np

from matsam3.mask_consensus import consensus_masks


def test_consensus_merges_duplicate_masks():
    masks = np.zeros((3, 8, 8), dtype=bool)
    masks[0, 1:4, 1:4] = 1
    masks[1, 1:4, 1:4] = 1
    masks[2, 6:8, 6:8] = 1
    merged, scores, support = consensus_masks(masks, np.array([.9, .8, .7]), iou_threshold=.5)
    assert merged.shape[0] == 2
    assert sorted(support.tolist()) == [1, 2]
