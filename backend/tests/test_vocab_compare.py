"""asl_ml.vocab_compare: class mapping and the restricted / open scorings."""

import numpy as np
import pytest

from asl_ml.vocab_compare import class_map, open_topk, scores, topk

SMALL = [
    {"id": 0, "gloss": "SAIL", "asl_citizen_glosses": ["SAIL1", "SAIL2"]},
    {"id": 1, "gloss": "TOY", "asl_citizen_glosses": ["TOY"]},
]
FULL = [
    {"id": i, "gloss": g, "asl_citizen_glosses": [g]}
    for i, g in enumerate(["APPLE", "SAIL1", "SAIL2", "TOY"])
]


def test_class_map_and_scorings():
    cmap = class_map(SMALL, FULL)
    assert cmap == [[1, 2], [3]]
    # clip 0: true SAIL, the full model prefers APPLE (an outside sign) but SAIL beats TOY.
    # clip 1: true TOY, predicted TOY.
    p = np.array([[0.5, 0.2, 0.1, 0.2], [0.1, 0.1, 0.1, 0.7]])
    labels = np.array([0, 1])
    restricted, open_ = scores(p, cmap)
    assert restricted[0] == pytest.approx([0.6, 0.4])
    assert open_[0] == pytest.approx([0.3, 0.2, 0.5])
    assert topk(restricted, labels, 1).tolist() == [True, True]
    assert open_topk(p, labels, cmap, 1).tolist() == [False, True]
    assert open_topk(p, labels, cmap, 2).tolist() == [True, True]


def test_class_map_rejects_unmapped_entries():
    with pytest.raises(ValueError, match="no full-vocab class"):
        class_map([{"id": 0, "gloss": "ZEBRA", "asl_citizen_glosses": ["ZEBRA"]}], FULL)
