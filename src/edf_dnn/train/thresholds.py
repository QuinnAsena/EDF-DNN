"""Thresholds: from a burn-probability map to a yes/no map, when one is wanted.

The calibrated probability is the main map; a threshold turns it into
flagged / not flagged for one stated use (reports/modelling_process.qmd,
"From probabilities to maps"). A cell is flagged when its probability is
above the threshold, as compute_metrics counts it. Four rules choose the
threshold from validation predictions (compared for species distribution
models by Liu et al. 2005 and Freeman & Moisen 2008):

- "0.5"               : flag a burn that is more likely than not;
- "as many as burned" : flag as many cells as burned (prevalence matching):
                        the flagged area is right, the cells only partly;
- "maximum TSS"       : the threshold with the highest true skill statistic
                        (recall + specificity - 1; Allouche et al. 2006);
- "cost ratio"        : if missing a burn costs c times a false alarm, flag
                        p > 1 / (1 + c) (Elkan 2001). The threshold means
                        this only for calibrated probabilities.

Choose a threshold on one set of pixels and score it on another (half 1 and
half 2), so the score doesn't flatter the choice. For the future maps, the
threshold is chosen once on the validation pixels and then kept fixed, so
the flagged area can grow or shrink with the climate; a rule re-applied to
each future map (e.g. "as many as burned" there) would hide that.
"""

import numpy as np
import pandas as pd

RULES = ("0.5", "as many as burned", "maximum TSS", "cost ratio")
# The thresholds "maximum TSS" tries: round numbers are easier to report and
# reuse than the exact maximiser, and the TSS curve is flat near its top
TSS_CANDIDATES = np.round(np.arange(0.005, 1, 0.005), 3)
# What happened to each cell at a threshold, in the maps' order
OUTCOMES = ("caught", "missed", "false alarm", "correctly left out")


def flagged(probabilities, threshold):
    """Which cells a threshold flags as burned: those with a probability above it (compute_metrics' rule)."""
    return np.asarray(probabilities, dtype=float).ravel() > threshold


def confusion_counts(labels, probabilities, threshold=0.5):
    """The confusion matrix at one threshold, counted as compute_metrics counts it.

    Returns a dict of true_positives (burned, caught), false_positives (false
    alarms), false_negatives (burned, missed) and true_negatives.
    Like table(observed, predicted) in R.
    """
    burned = np.asarray(labels).ravel() == 1
    predicted_burned = flagged(probabilities, threshold)
    return {"true_positives": int(np.sum(predicted_burned & burned)),
            "false_positives": int(np.sum(predicted_burned & ~burned)),
            "false_negatives": int(np.sum(~predicted_burned & burned)),
            "true_negatives": int(np.sum(~predicted_burned & ~burned))}


def scores_at(labels, probabilities, threshold):
    """What one threshold flags: the share of cells flagged, and recall, precision, specificity and TSS.

    compute_metrics' definitions (precision 0 when nothing is flagged), without
    the ranking scores, which don't depend on the threshold.
    """
    counts = confusion_counts(labels, probabilities, threshold)
    caught, false_alarms = counts["true_positives"], counts["false_positives"]
    n_burned = caught + counts["false_negatives"]
    n_unburned = false_alarms + counts["true_negatives"]
    recall, specificity = caught / n_burned, counts["true_negatives"] / n_unburned
    return {"flagged_share": (caught + false_alarms) / (n_burned + n_unburned),
            "recall": recall,
            "precision": caught / (caught + false_alarms) if caught + false_alarms else 0.0,
            "specificity": specificity,
            "true_skill_statistic": recall + specificity - 1}


def choose_threshold(labels, probabilities, rule, cost_ratio=None):
    """The threshold one rule gives on these pixels (see the module docstring for the rules).

    labels, probabilities : the pixels to choose on (both classes needed,
                            except for the two fixed rules)
    rule                  : one of RULES
    cost_ratio            : for "cost ratio": how many false alarms one missed
                            burn is worth (4 gives 0.2)
    """
    if rule not in RULES:
        raise ValueError(f"Unknown threshold rule {rule!r}; the rules are {RULES}")
    if rule == "0.5":
        return 0.5
    if rule == "cost ratio":
        if cost_ratio is None or cost_ratio <= 0:
            raise ValueError("The cost ratio rule needs cost_ratio > 0: how many false alarms a missed burn is worth")
        return 1 / (1 + cost_ratio)

    burned = np.asarray(labels).ravel() == 1
    probabilities = np.asarray(probabilities, dtype=float).ravel()
    if burned.all() or not burned.any():
        raise ValueError(f"The {rule!r} rule needs both burned and unburned pixels to choose on")
    if rule == "as many as burned":
        # Halfway between the n-th and the (n+1)-th highest probability, with
        # n the number burned: flags exactly n cells unless those two are equal
        descending = np.sort(probabilities)[::-1]
        n_burned = burned.sum()
        return float((descending[n_burned - 1] + descending[n_burned]) / 2)

    # "maximum TSS": TSS = recall - false positive rate at every candidate at
    # once. Sorting each class once, searchsorted counts the cells at or below
    # a threshold, so the cells above it are the rest
    burned_sorted, unburned_sorted = np.sort(probabilities[burned]), np.sort(probabilities[~burned])
    caught = len(burned_sorted) - np.searchsorted(burned_sorted, TSS_CANDIDATES, side="right")
    false_alarms = len(unburned_sorted) - np.searchsorted(unburned_sorted, TSS_CANDIDATES, side="right")
    tss = caught / len(burned_sorted) - false_alarms / len(unburned_sorted)
    return float(TSS_CANDIDATES[np.argmax(tss)])


def threshold_rules(choose_labels, choose_probabilities, score_labels, score_probabilities, cost_ratio=4):
    """Every rule's threshold, chosen on one set of pixels and scored on another: one row per rule.

    Columns: rule, threshold, burned_share (of the scored pixels), and
    scores_at's flagged_share, recall, precision, specificity, true_skill_statistic.
    """
    score_labels = np.asarray(score_labels).ravel()
    rows = []
    for rule in RULES:
        threshold = choose_threshold(choose_labels, choose_probabilities, rule, cost_ratio)
        rows.append({"rule": f"cost ratio {cost_ratio:g}" if rule == "cost ratio" else rule,
                     "threshold": threshold, "burned_share": np.mean(score_labels == 1),
                     **scores_at(score_labels, score_probabilities, threshold)})
    return pd.DataFrame(rows)


def outcomes(labels, flags):
    """Each cell's outcome at a threshold, by name: caught, missed, false alarm or correctly left out.

    flags: which cells are flagged (flagged()). Like a confusion matrix, cell
    by cell, so the outcomes can be mapped.
    """
    burned = np.asarray(labels).ravel() == 1
    flags = np.asarray(flags, dtype=bool).ravel()
    return np.select([burned & flags, burned & ~flags, ~burned & flags], OUTCOMES[:3], OUTCOMES[3])
