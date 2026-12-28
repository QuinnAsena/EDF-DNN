"""Tests for edf_dnn.train.thresholds on made-up probabilities: each rule against an answer worked out another way.

Run with:  pixi run test
"""

import numpy as np
import pytest

from edf_dnn.train.metrics import compute_metrics
from edf_dnn.train.thresholds import (OUTCOMES, RULES, TSS_CANDIDATES, choose_threshold, confusion_counts, flagged,
                                      outcomes, scores_at, threshold_rules)


def made_up(n_pixels=5000, seed=1984):
    """Labels about 20% burned and probabilities that rank burned pixels higher, with overlap."""
    random = np.random.default_rng(seed)
    labels = (random.random(n_pixels) < 0.2).astype(float)
    probabilities = np.clip(0.15 + 0.3 * labels + random.normal(0, 0.15, n_pixels), 0.001, 0.999)
    return labels, probabilities


def test_the_fixed_rules_need_no_pixels():
    labels, probabilities = made_up()
    assert choose_threshold(labels, probabilities, "0.5") == 0.5
    # A missed burn worth c false alarms: flag above 1 / (1 + c)
    assert choose_threshold(labels, probabilities, "cost ratio", cost_ratio=4) == pytest.approx(0.2)
    assert choose_threshold(labels, probabilities, "cost ratio", cost_ratio=1) == pytest.approx(0.5)


@pytest.mark.parametrize("cost_ratio", [None, 0, -2])
def test_the_cost_ratio_rule_needs_a_positive_ratio(cost_ratio):
    labels, probabilities = made_up()
    with pytest.raises(ValueError, match="cost_ratio > 0"):
        choose_threshold(labels, probabilities, "cost ratio", cost_ratio=cost_ratio)


def test_an_unknown_rule_is_refused():
    labels, probabilities = made_up()
    with pytest.raises(ValueError, match="Unknown threshold rule"):
        choose_threshold(labels, probabilities, "youden")


@pytest.mark.parametrize("rule", ["as many as burned", "maximum TSS"])
def test_the_rules_that_learn_from_pixels_need_both_classes(rule):
    _, probabilities = made_up()
    with pytest.raises(ValueError, match="both burned and unburned"):
        choose_threshold(np.zeros(len(probabilities)), probabilities, rule)


def test_as_many_as_burned_flags_exactly_the_burned_count():
    labels, probabilities = made_up()
    threshold = choose_threshold(labels, probabilities, "as many as burned")
    assert flagged(probabilities, threshold).sum() == labels.sum()


def test_maximum_tss_is_the_best_candidate_by_compute_metrics():
    labels, probabilities = made_up()
    # By brute force: compute_metrics' TSS at every candidate, the first best
    tss = [compute_metrics(labels, probabilities, threshold)["true_skill_statistic"] for threshold in TSS_CANDIDATES]
    assert choose_threshold(labels, probabilities, "maximum TSS") == TSS_CANDIDATES[int(np.argmax(tss))]


@pytest.mark.parametrize("threshold", [0.2, 0.5, 0.9, 0.9999])
def test_scores_at_a_threshold_agree_with_compute_metrics(threshold):
    labels, probabilities = made_up()
    scores, metrics = scores_at(labels, probabilities, threshold), compute_metrics(labels, probabilities, threshold)
    for key in ["recall", "precision", "specificity", "true_skill_statistic"]:
        assert scores[key] == pytest.approx(metrics[key]), key
    assert scores["flagged_share"] == pytest.approx(np.mean(probabilities > threshold))
    counts = confusion_counts(labels, probabilities, threshold)
    assert sum(counts.values()) == len(labels)


def test_threshold_rules_choose_on_one_set_and_score_on_another():
    choose_labels, choose_probabilities = made_up(seed=1)
    score_labels, score_probabilities = made_up(seed=2)
    table = threshold_rules(choose_labels, choose_probabilities, score_labels, score_probabilities, cost_ratio=4)
    assert table["rule"].tolist() == ["0.5", "as many as burned", "maximum TSS", "cost ratio 4"]
    for rule, row in zip(RULES, table.itertuples()):
        # The threshold comes from the choosing pixels only ...
        assert row.threshold == choose_threshold(choose_labels, choose_probabilities, rule, cost_ratio=4)
        # ... and the scores from the scoring pixels only
        expected = scores_at(score_labels, score_probabilities, row.threshold)
        assert row.recall == pytest.approx(expected["recall"])
        assert row.true_skill_statistic == pytest.approx(expected["true_skill_statistic"])
    assert (table["burned_share"] == score_labels.mean()).all()
    # Other scoring pixels: the same thresholds
    other_labels, other_probabilities = made_up(seed=3)
    again = threshold_rules(choose_labels, choose_probabilities, other_labels, other_probabilities, cost_ratio=4)
    assert again["threshold"].tolist() == table["threshold"].tolist()


def test_outcomes_name_each_cell_as_a_confusion_matrix_would():
    labels = np.array([1, 1, 0, 0])
    flags = np.array([True, False, True, False])
    assert outcomes(labels, flags).tolist() == list(OUTCOMES)
    # Counted cell by cell, they are the confusion matrix
    labels, probabilities = made_up()
    named = outcomes(labels, flagged(probabilities, 0.3))
    counts = confusion_counts(labels, probabilities, 0.3)
    assert (named == "caught").sum() == counts["true_positives"]
    assert (named == "false alarm").sum() == counts["false_positives"]
