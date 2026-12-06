import numpy as np
import pytest

from asl_ml.evaluate import select_threshold
from asl_ml.selective import Scored, apply_tau, aurc, choose_tau, confidence


def scored(score, correct, signer):
    return Scored(np.array(score, float), np.array(correct, bool), np.array(signer))


def test_aurc_is_the_mean_risk_over_coverages():
    # Risk after accepting 1..4 clips in score order: 0, 0, 1/3, 1/2.
    assert aurc(np.array([0.9, 0.8, 0.7, 0.6]), np.array([1, 1, 0, 0], bool)) == pytest.approx(
        (0 + 0 + 1 / 3 + 1 / 2) / 4
    )


def test_margin_is_top1_minus_top2_probability():
    logits = np.log(np.array([[0.6, 0.3, 0.1]]))

    assert confidence(logits, "margin")[0] == pytest.approx(0.3)


@pytest.mark.parametrize("t", [0.5, 2.0])
def test_pnorm_does_not_change_with_temperature(t):
    logits = np.array([[3.0, 1.0, -2.0], [0.5, 0.4, 0.1]])

    assert confidence(logits / t, "pnorm", 2.0) == pytest.approx(confidence(logits, "pnorm", 2.0))


def test_pooled_tau_is_the_lowest_score_that_reaches_the_target():
    d = scored([0.9, 0.8, 0.7, 0.6, 0.5], [1, 1, 1, 0, 0], [0] * 5)

    # Precision at tau 0.6 is 3/4, at 0.7 it is 3/3.
    assert choose_tau([d], 0.75) == 0.6
    assert choose_tau([d], 0.9) == 0.7


def test_no_tau_when_the_target_is_out_of_reach():
    d = scored([0.9, 0.8], [0, 1], [0, 0])

    assert choose_tau([d], 0.99) is None


def test_signer_bound_rejects_scores_where_one_signer_is_wrong():
    # Signer "a" is always right; signer "b" is wrong on every clip scored below 0.75. Pooled
    # precision at tau 0.5 is 14/16 = 0.875 (target 0.85 met), but "b" alone has 2/4 there.
    good = [0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.52, 0.58, 0.62]
    bad_scores, bad_correct = [0.95, 0.9, 0.6, 0.55], [1, 1, 0, 0]
    d = scored(good + bad_scores, [1] * 12 + bad_correct, ["a"] * 12 + ["b"] * 4)

    assert choose_tau([d], 0.85, "pooled") == 0.5
    assert choose_tau([d], 0.85, "signer_lcb", alpha=0.05, n_boot=500) > 0.6


def test_a_tau_for_several_conditions_holds_on_the_hardest_one():
    easy = scored([0.9, 0.8, 0.7, 0.6], [1, 1, 1, 1], [0] * 4)
    hard = scored([0.9, 0.8, 0.7, 0.6], [1, 1, 0, 0], [0] * 4)

    assert choose_tau([easy, hard], 0.95) == 0.8


def test_apply_tau_counts_the_signers_that_reach_the_target():
    d = scored([0.9, 0.9, 0.9, 0.9], [1, 1, 1, 0], ["a", "a", "b", "b"])

    m = apply_tau(d, 0.5, 0.9)

    assert (m["precision"], m["coverage"], m["signers_ok"], m["signers"]) == (0.75, 1.0, 1, 2)
    assert m["worst_signer_precision"] == 0.5


def test_evaluate_select_threshold_returns_precision_and_coverage_on_val():
    tau, precision, coverage = select_threshold(
        np.array([0.9, 0.8, 0.7, 0.6]), np.array([1, 1, 0, 1], bool), 0.75
    )

    assert (tau, precision, coverage) == (0.6, 0.75, 1.0)
