import numpy as np
import pytest

from asl_ml.signer_groups import group_rows


def test_groups_with_too_few_signers_are_not_reported():
    signer = np.array(["a", "a", "b", "c", "d"])
    correct = np.array([1, 0, 1, 1, 0], bool)
    demo = {"a": {"gender": "F"}, "b": {"gender": "F"}, "c": {"gender": "F"}, "d": {"gender": "M"}}

    rows = group_rows(correct, signer, demo, ["gender"], min_signers=3)

    assert [(r[0], r[1], r[2], r[3]) for r in rows] == [("gender", "F", 3, 4)]
    assert rows[0][4] == pytest.approx(0.75)


def test_a_missing_value_is_not_a_group():
    signer = np.array(["a", "b", "c"])
    demo = {"a": {"age": ""}, "b": {"age": ""}, "c": {"age": ""}}

    assert group_rows(np.ones(3, bool), signer, demo, ["age"], min_signers=1) == []
