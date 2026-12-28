"""The reports' figures: each function takes numbers (edf_dnn.report.runs) and returns a matplotlib figure.

The colours are the scratch figures' (manual_zone/scratch/figures_folds.py):
a dark surface and one colour per role, checked there for colour-blind
readers. Each figure uses its role's colour: training blue, validation
orange, test green; everything else in greys. Call use_report_style() once
before drawing, as a report's setup chunk does.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from sklearn.metrics import precision_recall_curve, roc_curve

from edf_dnn.data.grid import grid_array
from edf_dnn.report.runs import METRIC_LABELS, confusion_counts, describe_setting, repeat_offsets_km
from edf_dnn.train.thresholds import OUTCOMES

SURFACE, INK, INK_SECONDARY, FRAME_LINE = "#191919", "#efefef", "#9c9c9c", "#5a5a5a"
TRAINING, VALIDATION, TEST = "#338ced", "#e76624", "#00a888"

STYLE = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.edgecolor": FRAME_LINE,
    "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#2e2e2e", "grid.linewidth": 0.6,
    "legend.frameon": False, "font.size": 9, "figure.dpi": 110,
}


def use_report_style():
    """The dark style for every figure drawn after this (like theme_set() in ggplot2)."""
    plt.rcParams.update(STYLE)


# ---------------------------------------------------------------------------
# The split
# ---------------------------------------------------------------------------

def _draw_block_lines(axis, grid, block_size_km, offset_km):
    """The edges of one repeat's blocks: multiples of the block size shifted by offset_km in x and y (assign_blocks)."""
    size_m, offset_m, cell_size_m = block_size_km * 1000, offset_km * 1000, grid["cell_size_m"]
    x_low = grid["x_first_column"] - cell_size_m / 2
    x_high = x_low + grid["n_columns"] * cell_size_m
    y_high = grid["y_top_row"] + cell_size_m / 2
    y_low = y_high - grid["n_rows"] * cell_size_m
    # In the image, an x or y in metres sits at (x - x_first_column) / cell
    # size and (y_top_row - y) / cell size
    for edge in np.arange((x_low - offset_m) // size_m, (x_high - offset_m) // size_m + 1) * size_m + offset_m:
        axis.axvline((edge - grid["x_first_column"]) / cell_size_m, color=FRAME_LINE, linewidth=0.3)
    for edge in np.arange((y_low - offset_m) // size_m, (y_high - offset_m) // size_m + 1) * size_m + offset_m:
        axis.axhline((grid["y_top_row"] - edge) / cell_size_m, color=FRAME_LINE, linewidth=0.3)


def fold_maps(splits, folds, data, repeat):
    """One repeat's rounds as maps: which pixels train, validate and wait as the test set.

    splits : a run's splits.csv (cell_id, split = pool/test); folds: its folds.parquet.
    Each cell is painted at its place on the grid: cell_id - 1 is its position
    in the grid read row by row from the top left (data.yaml's numbering).
    """
    grid, n_folds = data["grid"], data["n_folds"]
    n_rows, n_columns = grid["n_rows"], grid["n_columns"]
    offset_km = repeat_offsets_km(data)[repeat - 1]
    test_positions = splits.loc[splits["split"] == "test", "cell_id"].to_numpy() - 1
    # Zoom to the pixels, with a margin of a few cells
    positions = splits["cell_id"].to_numpy() - 1
    rows, columns = positions // n_columns, positions % n_columns
    pool = folds[folds["repeat"] == repeat]
    role_colours = ListedColormap([SURFACE, TRAINING, VALIDATION, TEST])    # 0 = no pixel

    figure, axes = plt.subplots(1, n_folds, figsize=(10, 3.2))
    for axis, fold in zip(np.atleast_1d(axes), range(1, n_folds + 1)):
        codes = np.zeros(n_rows * n_columns, dtype=np.int8)
        codes[pool["cell_id"].to_numpy() - 1] = np.where(pool["fold"].to_numpy() == fold, 2, 1)
        codes[test_positions] = 3
        axis.imshow(codes.reshape(n_rows, n_columns), cmap=role_colours, vmin=0, vmax=3, interpolation="nearest")
        _draw_block_lines(axis, grid, data["block_size_km"], offset_km)
        axis.set_xlim(columns.min() - 10, columns.max() + 10)
        axis.set_ylim(rows.max() + 10, rows.min() - 10)     # row 0 at the top, like plot() of a SpatRaster
        axis.set_axis_off()
        validation = pool[pool["fold"] == fold]
        axis.set_title(f"Round {fold}: fold {fold} validates", fontsize=9)
        axis.text(0.5, -0.02, f"{len(validation):,} pixels, {validation['block_id'].nunique()} blocks",
                  transform=axis.transAxes, ha="center", va="top", color=INK_SECONDARY, fontsize=8)
    figure.legend(handles=[Patch(color=TRAINING, label="training"), Patch(color=VALIDATION, label="validation"),
                           Patch(color=TEST, label="test (held out, the same in every repeat)")],
                  loc="lower center", ncols=3)
    figure.subplots_adjust(bottom=0.08)
    return figure


# ---------------------------------------------------------------------------
# Cross-validation
# ---------------------------------------------------------------------------

def settings_vs_places(cv_folds, ranked):
    """Every training's half-2 ROC AUC, the settings in rank order: one grey line per fold of each repeat.

    If the lines run roughly parallel, where a model is scored matters more
    than its setting. cv_folds: a run's cv_folds.csv; ranked: ranked_settings().
    """
    rank_of_setting = dict(zip(ranked["setting"], ranked["rank"]))
    figure, axis = plt.subplots(figsize=(8, 3.4))
    for _, rows in cv_folds.groupby(["repeat", "fold"]):
        rows = rows.assign(rank=rows["setting"].map(rank_of_setting)).sort_values("rank")
        axis.plot(rows["rank"], rows["validation_roc_auc"], color=INK_SECONDARY, linewidth=0.8, alpha=0.6)
    axis.plot(ranked["rank"], ranked["validation_roc_auc_mean"], "o", color=VALIDATION, markersize=6, zorder=3)
    axis.set_xticks(ranked["rank"])
    axis.set(xlabel="setting, by rank (table above)", ylabel="ROC AUC on half 2")
    axis.set_title("Every training's score on half 2 of its validation fold", loc="left")
    axis.legend(handles=[Line2D([], [], color=INK_SECONDARY, linewidth=0.8, label="one fold of one repeat"),
                         Line2D([], [], color=VALIDATION, marker="o", linestyle="", label="setting mean")],
                loc="lower left", ncols=2)
    return figure


def learning_curves(cv_history, cv_folds, setting, hyperparameters):
    """One setting's learning curves, every fold of every repeat: training loss, and half 1's ROC AUC.

    setting: a row of ranked_settings(); the dots mark each training's best
    epoch, whose weights the model kept.
    """
    history = cv_history[cv_history["setting"] == setting["setting"]]
    best = (cv_folds[cv_folds["setting"] == setting["setting"]][["repeat", "fold", "best_epoch"]]
            .merge(history[["repeat", "fold", "epoch", "stopping_half_roc_auc"]],
                   left_on=["repeat", "fold", "best_epoch"], right_on=["repeat", "fold", "epoch"]))
    figure, (loss_axis, auc_axis) = plt.subplots(1, 2, figsize=(9, 3.4))
    for _, rows in history.groupby(["repeat", "fold"]):
        loss_axis.plot(rows["epoch"], rows["training_loss"], color=TRAINING, linewidth=1, alpha=0.7)
        auc_axis.plot(rows["epoch"], rows["stopping_half_roc_auc"], color=VALIDATION, linewidth=1, alpha=0.7)
    auc_axis.plot(best["epoch"], best["stopping_half_roc_auc"], "o", color=INK, markersize=4,
                  label="best epoch (the weights kept)")
    loss_axis.set(xlabel="epoch", ylabel="loss", title="Training loss (on the 1:1 training pixels)")
    auc_axis.set(xlabel="epoch", ylabel="ROC AUC", title="ROC AUC on half 1 (what early stopping watches)")
    auc_axis.legend(loc="lower right")
    figure.suptitle(f"Learning curves of setting {int(setting['setting'])} ({describe_setting(setting, hyperparameters)}), "
                    f"{len(best)} trainings", x=0.01, ha="left", fontsize=10)
    figure.tight_layout()
    return figure


def learning_curves_by_rate(cv_history, cv_folds, ranked, hyperparameters):
    """Half 1's ROC AUC by epoch, one panel per learning rate: that rate's best setting, every training.

    Smaller learning rates take smaller steps, so they need more epochs to
    reach their best; the dotted line is the median best epoch.
    """
    rates = sorted(ranked["learning_rate"].unique(), reverse=True)
    others = [name for name in hyperparameters if name != "learning_rate"]
    figure, axes = plt.subplots(1, len(rates), figsize=(10, 3.4), sharey=True)
    for axis, rate in zip(np.atleast_1d(axes), rates):
        best = ranked[ranked["learning_rate"] == rate].iloc[0]    # this rate's best-ranked setting
        history = cv_history[cv_history["setting"] == best["setting"]]
        for _, rows in history.groupby(["repeat", "fold"]):
            axis.plot(rows["epoch"], rows["stopping_half_roc_auc"], color=VALIDATION, linewidth=1, alpha=0.6)
        median_best = cv_folds.loc[cv_folds["setting"] == best["setting"], "best_epoch"].median()
        axis.axvline(median_best, color=INK, linestyle=":", linewidth=1.2)
        axis.set_title(f"learning rate {rate:g}: median best epoch {median_best:g}\n"
                       f"(setting {int(best['setting'])}: {describe_setting(best, others)})", fontsize=8.5)
        axis.set_xlabel("epoch")
    np.atleast_1d(axes)[0].set_ylabel("ROC AUC on half 1")
    figure.tight_layout()
    return figure


# ---------------------------------------------------------------------------
# Metrics on the test set
# ---------------------------------------------------------------------------

def confusion_matrix_figure(counts):
    """The 2 x 2 confusion matrix: counts and shares of all pixels; rows = what happened, columns = predicted.

    counts: confusion_counts(). The correct cells (true positives and
    negatives) are filled in the test colour, the mistakes left dark.
    """
    total = sum(counts.values())
    cells = [  # (row, column, name, what it means, count, correct?)
        (0, 0, "true positives", "burned, predicted burned", counts["true_positives"], True),
        (0, 1, "false negatives", "burned, missed", counts["false_negatives"], False),
        (1, 0, "false positives", "unburned, predicted burned", counts["false_positives"], False),
        (1, 1, "true negatives", "unburned, predicted unburned", counts["true_negatives"], True),
    ]
    figure, axis = plt.subplots(figsize=(6, 3.6))
    for row, column, name, meaning, count, correct in cells:
        axis.add_patch(Rectangle((column, 1 - row), 1, 1, facecolor=TEST if correct else SURFACE,
                                 alpha=0.35 if correct else 1, edgecolor=FRAME_LINE, linewidth=1.5))
        axis.text(column + 0.5, 1.5 - row, f"{name}\n{meaning}\n{count:,} ({count / total:.1%})",
                  ha="center", va="center", color=INK, fontsize=9)
    axis.set_xlim(0, 2)
    axis.set_ylim(0, 2)
    axis.set_xticks([0.5, 1.5], ["predicted burned", "predicted unburned"])
    axis.set_yticks([1.5, 0.5], ["burned", "unburned"])
    axis.tick_params(length=0)
    axis.grid(False)
    for side in ["left", "bottom"]:
        axis.spines[side].set_visible(False)
    axis.set_title(f"Confusion matrix, {total:,} pixels", loc="left")
    return figure


def roc_figure(labels, probabilities, threshold=0.5):
    """The ROC curve: true positive rate (recall) against false positive rate at every threshold; one marked."""
    false_positive_rate, true_positive_rate, _ = roc_curve(labels, probabilities)
    counts = confusion_counts(labels, probabilities, threshold)
    figure, axis = plt.subplots(figsize=(4.6, 4.2))
    axis.plot(false_positive_rate, true_positive_rate, color=TEST, linewidth=2)
    axis.plot([0, 1], [0, 1], color=FRAME_LINE, linestyle="--", linewidth=1, label="no skill (coin toss)")
    axis.plot(counts["false_positives"] / (counts["false_positives"] + counts["true_negatives"]),
              counts["true_positives"] / (counts["true_positives"] + counts["false_negatives"]),
              "o", color=INK, markersize=6, label=f"threshold {threshold:g}")
    axis.set(xlabel="false positive rate (1 − specificity)", ylabel="true positive rate (recall)",
             title="ROC curve", xlim=(0, 1), ylim=(0, 1))
    axis.legend(loc="lower right")
    return figure


def precision_recall_figure(labels, probabilities, threshold=0.5):
    """The precision-recall curve at every threshold, with one threshold marked and the no-skill line."""
    precision, recall, _ = precision_recall_curve(labels, probabilities)
    # scikit-learn ends the curve with a point no threshold gives (recall 0,
    # precision 1), drawn as a false vertical line: leave it out
    precision, recall = precision[:-1], recall[:-1]
    counts = confusion_counts(labels, probabilities, threshold)
    figure, axis = plt.subplots(figsize=(4.6, 4.2))
    axis.plot(recall, precision, color=TEST, linewidth=2)
    axis.axhline(np.mean(np.asarray(labels) == 1), color=FRAME_LINE, linestyle="--", linewidth=1,
                 label="no skill (the burned share)")
    axis.plot(counts["true_positives"] / (counts["true_positives"] + counts["false_negatives"]),
              counts["true_positives"] / (counts["true_positives"] + counts["false_positives"]),
              "o", color=INK, markersize=6, label=f"threshold {threshold:g}")
    axis.set(xlabel="recall", ylabel="precision", title="Precision-recall curve", xlim=(0, 1), ylim=(0, 1))
    axis.legend(loc="upper right")
    return figure


def threshold_figure(sweep, highlight, threshold=0.5):
    """Recall, specificity, precision and TSS against the threshold, one of them highlighted.

    sweep: threshold_sweep(); highlight: one of its metric columns. The other
    three stay in grey, named at their right ends; the dotted line is the
    threshold the metrics are reported at.
    """
    figure, axis = plt.subplots(figsize=(7, 3.6))
    for metric in ["recall", "specificity", "precision", "true_skill_statistic"]:
        is_highlight = metric == highlight
        axis.plot(sweep["threshold"], sweep[metric], color=TEST if is_highlight else INK_SECONDARY,
                  linewidth=2.5 if is_highlight else 1, zorder=3 if is_highlight else 2)
        # Name the line where it is farthest from the other three, between
        # thresholds 0.1 and 0.9, so the names don't collide
        inner = sweep[(sweep["threshold"] >= 0.1) & (sweep["threshold"] <= 0.9)].dropna()
        others = [name for name in ["recall", "specificity", "precision", "true_skill_statistic"] if name != metric]
        gap = inner[others].sub(inner[metric], axis=0).abs().min(axis=1)
        place = inner.loc[gap.idxmax()]
        axis.annotate(METRIC_LABELS[metric], (place["threshold"], place[metric]), xytext=(0, 5),
                      textcoords="offset points", ha="center", fontsize=8,
                      color=INK if is_highlight else INK_SECONDARY)
    at_threshold = sweep.loc[np.isclose(sweep["threshold"], threshold), highlight]
    if len(at_threshold):
        axis.plot(threshold, at_threshold.iloc[0], "o", color=INK, markersize=6, zorder=4)
        axis.annotate(f"{at_threshold.iloc[0]:.2f}", (threshold, at_threshold.iloc[0]), xytext=(6, 6),
                      textcoords="offset points", color=INK)
    axis.axvline(threshold, color=INK, linestyle=":", linewidth=1)
    axis.set(xlabel="threshold (a pixel counts as predicted burned above it)", ylabel="score",
             xlim=(0, 1), ylim=(-0.05, 1.08))
    axis.set_xticks(np.linspace(0, 1, 6))
    axis.set_title(f"{METRIC_LABELS[highlight].capitalize()} at every threshold", loc="left")
    return figure


def calibration_figure(table, labels, probabilities):
    """Calibration: observed against predicted burned share by bin, beside the spread of the predictions.

    table: calibration_table(). On the diagonal, a predicted 0.3 burns 30% of
    the time; below it, the probabilities are too high.
    """
    burned_share = np.mean(np.asarray(labels) == 1)
    figure, (reliability_axis, spread_axis) = plt.subplots(1, 2, figsize=(9, 3.8))
    reliability_axis.plot([0, 1], [0, 1], color=FRAME_LINE, linestyle="--", linewidth=1, label="perfectly calibrated")
    reliability_axis.plot(table["predicted"], table["observed"], "o-", color=TEST, linewidth=2, markersize=5)
    reliability_axis.set(xlabel="mean predicted probability (bins of 0.1)", ylabel="share that burned",
                         title="Reliability diagram", xlim=(0, 1), ylim=(0, 1))
    reliability_axis.legend(loc="upper left")
    spread_axis.hist(probabilities, bins=np.linspace(0, 1, 41), color=TEST, alpha=0.8)
    spread_axis.axvline(np.mean(probabilities), color=INK, linewidth=1.2,
                        label=f"mean predicted probability {np.mean(probabilities):.2f}")
    spread_axis.axvline(burned_share, color=INK, linestyle=":", linewidth=1.2,
                        label=f"share that burned {burned_share:.2f}")
    spread_axis.set(xlabel="predicted probability", ylabel="pixels", title="The predicted probabilities", xlim=(0, 1))
    spread_axis.legend(loc="upper right")
    figure.tight_layout()
    return figure


def log_loss_figure(model_log_loss, no_skill_log_loss):
    """What one prediction costs in log loss: -ln(p) for a burned pixel, -ln(1 - p) for an unburned one.

    The horizontal lines are the model's mean over the test set and a
    no-skill model's (the burned share predicted everywhere).
    """
    probability = np.linspace(0.001, 0.999, 500)
    figure, axis = plt.subplots(figsize=(7, 3.6))
    axis.plot(probability, -np.log(probability), color=INK, linewidth=1.5)
    axis.plot(probability, -np.log(1 - probability), color=INK_SECONDARY, linewidth=1.5, linestyle="--")
    axis.text(0.03, 4.2, "a burned pixel:\n−ln(p)", color=INK, fontsize=8, va="top")
    axis.text(0.97, 4.2, "an unburned pixel:\n−ln(1 − p)", color=INK_SECONDARY, fontsize=8, va="top", ha="right")
    axis.axhline(model_log_loss, color=TEST, linewidth=2, label=f"the model's mean: {model_log_loss:.3f}")
    axis.axhline(no_skill_log_loss, color=FRAME_LINE, linewidth=1.2, linestyle=":",
                 label=f"no skill: {no_skill_log_loss:.3f}")
    axis.set(xlabel="predicted probability p", ylabel="log loss of one pixel", ylim=(0, 4.5), xlim=(0, 1))
    axis.set_title("The cost of one prediction", loc="left")
    axis.legend(loc="upper center")
    return figure


# ---------------------------------------------------------------------------
# Comparing models
# ---------------------------------------------------------------------------

def fold_scores_by_model(fold_scores, metric_rows, metric="roc_auc", test_label="test set (final model)"):
    """Each model's chosen setting on every fold (half 2), the mean over the folds, and its test score.

    A grey line joins one fold's scores across the models: the same pixels,
    so lines that run roughly level mean that the place sets the score more
    than the model does. fold_scores: chosen_fold_scores(); metric_rows:
    metric_table() for the same metric, in the order to draw the models;
    test_label: the legend's name for the test diamond (which model scored it).
    """
    models = list(metric_rows["model"])
    position = {model: index for index, model in enumerate(models)}
    figure, axis = plt.subplots(figsize=(8, 3.8))
    # One fold of one repeat, across the models
    for _, rows in fold_scores.groupby(["repeat", "fold"]):
        rows = rows.assign(x=rows["model"].map(position)).sort_values("x")
        axis.plot(rows["x"], rows["score"], color=INK_SECONDARY, linewidth=0.8, alpha=0.5)
    axis.plot(fold_scores["model"].map(position), fold_scores["score"], "o", color=VALIDATION,
              markersize=4, alpha=0.8)
    # The mean over the folds, what chose the setting; the test diamond a
    # little to the right, so it doesn't hide behind the fold dots
    axis.plot(range(len(models)), metric_rows["cross_validation_mean"], "_", color=INK, markersize=26,
              markeredgewidth=2)
    axis.plot([x + 0.18 for x in range(len(models))], metric_rows["test"], "D", color=TEST, markersize=7)
    axis.set_xticks(range(len(models)), models)
    axis.set(ylabel=f"{METRIC_LABELS[metric]}")
    axis.set_title(f"{METRIC_LABELS[metric]} of each model's chosen setting, fold by fold", loc="left")
    axis.legend(handles=[Line2D([], [], color=INK_SECONDARY, linewidth=0.8, label="one fold (the same pixels)"),
                         Line2D([], [], color=VALIDATION, marker="o", linestyle="", label="fold score, half 2"),
                         Line2D([], [], color=INK, marker="_", markersize=12, markeredgewidth=2, linestyle="",
                                label="mean over the folds"),
                         Line2D([], [], color=TEST, marker="D", linestyle="", label=test_label)],
                loc="upper left", bbox_to_anchor=(1.01, 1))
    return figure


def paired_differences_figure(differences, reference, metric="roc_auc", order=None):
    """Each model minus the reference, fold by fold: dots right of 0 are folds where the model scored higher.

    differences: paired_differences(); order: the models from top to bottom
    (default: as they come). Beside each row: on how many folds the model
    scored higher, and the mean difference.
    """
    models = order or list(differences["model"].unique())
    figure, axis = plt.subplots(figsize=(8, 1.2 + 0.6 * len(models)))
    axis.axvline(0, color=FRAME_LINE, linewidth=1.2)
    for row, model in enumerate(models):
        values = differences.loc[differences["model"] == model, "difference"]
        axis.plot(values, np.full(len(values), row), "o", color=VALIDATION, markersize=5, alpha=0.8)
        axis.plot(values.mean(), row, "|", color=INK, markersize=18, markeredgewidth=2)
        # x in axes units (just right of the panel), y in data units (the row).
        # Rounded first, then + 0.0, so a tiny negative mean shows as +0.000, not -0.000
        mean = round(values.mean(), 3) + 0.0
        axis.text(1.01, row, f"higher on {(values > 0).sum()} of {len(values)}, mean {mean:+.3f}",
                  transform=axis.get_yaxis_transform(), va="center", fontsize=8, color=INK_SECONDARY)
    axis.set_yticks(range(len(models)), models)
    axis.set_ylim(len(models) - 0.5, -0.5)   # the first model at the top
    axis.set(xlabel=f"{METRIC_LABELS[metric]} minus {reference}'s, on the same fold (half 2)")
    axis.set_title(f"Each model against {reference}, fold by fold", loc="left")
    axis.legend(handles=[Line2D([], [], color=VALIDATION, marker="o", linestyle="", label="one fold"),
                         Line2D([], [], color=INK, marker="|", markersize=10, markeredgewidth=2, linestyle="",
                                label="mean")],
                loc="lower left", ncols=2)
    return figure


# ---------------------------------------------------------------------------
# Maps
# ---------------------------------------------------------------------------
# Colours from the same reference palette as the role colours above (its dark
# steps), checked with its validator for colour-blind readers (2026-12-28):
# - probability: its sequential blue ramp, from dark (low) to light (high),
#   so low values sit back on the dark surface and high ones stand out;
# - probability classes: steps of that ramp as an ordered scale, starting
#   light enough that the lowest class still shows (four classes checked);
# - outcomes: its first three categorical colours, the only three that stay
#   apart for every pair, as they must on a map, where any two can touch;
#   the cells correctly left out in a grey that recedes;
# - change: blue (lower) to red (higher) through a grey midpoint (no change).
# Cells without a pixel (too little forest, outside the domain, or not in the
# set mapped, like the test blocks) keep the colour of the surface.
PROBABILITY_RAMP = ["#0e3d7e", "#0f4a96", "#1757ac", "#1b64be", "#2370cd", "#257de0", "#338ced",
                    "#519ced", "#6aabf1", "#84b9f3", "#9dc8f7", "#b6d5f8", "#cce3fd"]    # steps 700 to 100
CLASS_RAMP = PROBABILITY_RAMP[2:]                                                       # steps 600 to 100
OUTCOME_COLOURS = {"caught": "#00a888", "missed": "#e76624", "false alarm": "#338ced",
                   "correctly left out": "#383838"}
CHANGE_COLOURS = ["#338ced", "#383838", "#eb6263"]
PROBABILITY_LABEL = "probability of burning (more than half of the cell, within 15 years)"


def _grid_extent_km(grid):
    """The grid's outer edges in km, (left, right, bottom, top): imshow's extent, so the axes read km in the grid's CRS."""
    cell_size = grid["cell_size_m"]
    left = grid["x_first_column"] - cell_size / 2
    top = grid["y_top_row"] + cell_size / 2
    return (left / 1000, (left + grid["n_columns"] * cell_size) / 1000,
            (top - grid["n_rows"] * cell_size) / 1000, top / 1000)


def _window_around(cell_ids, grid, margin_km=12):
    """The smallest window (x_min, x_max, y_min, y_max, in km) that holds these cells, plus a margin."""
    positions = np.asarray(cell_ids) - 1
    x = (grid["x_first_column"] + (positions % grid["n_columns"]) * grid["cell_size_m"]) / 1000
    y = (grid["y_top_row"] - (positions // grid["n_columns"]) * grid["cell_size_m"]) / 1000
    return (x.min() - margin_km, x.max() + margin_km, y.min() - margin_km, y.max() + margin_km)


def _map_panels(panels, grid, window, panel_width=4.0):
    """One map axis per panel, shaped like the window: up to three in a row, four as 2 x 2.

    The window defaults to all the cells drawn. Returns the figure, the axes
    in use (in the panels' order) and the window.
    """
    if window is None:
        window = _window_around(np.unique(np.concatenate([values.index.to_numpy() for values in panels.values()])),
                                grid)
    width, height = window[1] - window[0], window[3] - window[2]
    n_panels = len(panels)
    n_columns = 2 if n_panels == 4 else min(n_panels, 3)
    n_rows = -(-n_panels // n_columns)     # rounded up
    figure, axes = plt.subplots(n_rows, n_columns, squeeze=False, layout="constrained",
                                figsize=(panel_width * n_columns, (panel_width * height / width + 0.7) * n_rows + 0.6))
    figure.set_dpi(150)    # 1.2 km cells: more pixels than the report's other figures
    for row in axes:
        row[0].set_ylabel("y (km)", fontsize=8)
    for unused in axes.ravel()[n_panels:]:
        unused.set_visible(False)
    return figure, axes.ravel()[:n_panels], window


def _draw_map(axis, values, grid, window, title, **imshow_options):
    """One panel: the values (a Series indexed by cell_id) painted at their cells, zoomed to the window.

    Shrunk to fit the page, several cells share one screen pixel: their
    colours are blended (interpolation_stage="rgba"), never their values,
    so a blend of two outcomes can't turn into a third.
    """
    image = axis.imshow(grid_array(values.index, values.to_numpy(dtype=float), grid), extent=_grid_extent_km(grid),
                        interpolation="antialiased", interpolation_stage="rgba", **imshow_options)
    axis.set_xlim(window[0], window[1])
    axis.set_ylim(window[2], window[3])
    axis.grid(False)
    axis.tick_params(labelsize=7)
    axis.set_xlabel("x (km)", fontsize=8)
    axis.set_title(title, loc="left", fontsize=9)
    return image


def probability_map(panels, grid, classes=None, vmax=0.6, window=None):
    """Burn-probability maps side by side, one per entry of `panels`, on one colour scale.

    panels  : {title: pandas Series of probabilities indexed by cell_id}. A
              0/1 Series of what burned draws in the scale's two end colours,
              so it can sit beside the models.
    classes : None for a continuous scale from 0 to vmax (values above it in
              the top colour), or class limits, e.g. (0.05, 0.15, 0.3) for the
              classes below 5%, 5-15%, 15-30% and above 30%.
    window  : (x_min, x_max, y_min, y_max) in km in the grid's CRS
              (ESRI:102001), like terra::ext() in km; default: all the cells drawn.
    """
    figure, axes, window = _map_panels(panels, grid, window)
    if classes is None:
        colours, norm = LinearSegmentedColormap.from_list("probability", PROBABILITY_RAMP), Normalize(0, vmax)
    else:
        limits = [0, *classes, 1]
        # Steps spread evenly over the ramp, one per class
        steps = np.round(np.linspace(0, len(CLASS_RAMP) - 1, len(limits) - 1)).astype(int)
        colours = ListedColormap([CLASS_RAMP[step] for step in steps])
        norm = BoundaryNorm(limits, colours.N)
    colours = colours.with_extremes(bad=SURFACE)
    for axis, (title, values) in zip(axes, panels.items()):
        image = _draw_map(axis, values, grid, window, title, cmap=colours, norm=norm)
    bar = figure.colorbar(image, ax=list(axes), location="bottom", shrink=0.6, aspect=45,
                          extend="max" if classes is None else "neither")
    if classes is not None:
        bar.set_ticks(limits, labels=[f"{limit:.0%}" for limit in limits])
    bar.set_label(PROBABILITY_LABEL, fontsize=8)
    bar.ax.tick_params(labelsize=7)
    return figure


def outcome_map(panels, grid, window=None):
    """Where a yes/no map is right and wrong, cell by cell: caught, missed, false alarm or correctly left out.

    panels: {title: pandas Series of outcome names (outcomes() in
    train/thresholds.py) indexed by cell_id}. Under each title: the share of
    the burned cells it caught and of all its cells it flagged, counted over
    every cell in the Series, not only the window.
    """
    figure, axes, window = _map_panels(panels, grid, window)
    colours = ListedColormap([OUTCOME_COLOURS[outcome] for outcome in OUTCOMES]).with_extremes(bad=SURFACE)
    codes = {outcome: code for code, outcome in enumerate(OUTCOMES)}
    for axis, (title, values) in zip(axes, panels.items()):
        counts = values.value_counts()
        caught, missed, false_alarms = (counts.get(outcome, 0) for outcome in OUTCOMES[:3])
        summary = (f"caught {caught / (caught + missed):.0%} of the burned cells\n" if caught + missed else "") + \
                  f"flagged {(caught + false_alarms) / len(values):.0%} of all cells"
        _draw_map(axis, values.map(codes), grid, window, f"{title}\n{summary}", cmap=colours, vmin=-0.5,
                  vmax=len(OUTCOMES) - 0.5)
    figure.legend(handles=[Patch(color=OUTCOME_COLOURS[outcome], label=outcome) for outcome in OUTCOMES],
                  loc="outside lower center", ncols=len(OUTCOMES), fontsize=8)
    return figure


def change_map(panels, grid, limit=0.2, window=None):
    """How the burn probability changes, one panel per entry: e.g. future minus historical.

    panels: {title: pandas Series of differences indexed by cell_id}. Blue is
    lower, red higher, grey about the same; the scale runs from -limit to
    +limit, beyond which the end colours hold. The limits are fixed, so maps
    of several climate models or periods compare directly.
    """
    figure, axes, window = _map_panels(panels, grid, window)
    colours = LinearSegmentedColormap.from_list("change", CHANGE_COLOURS).with_extremes(bad=SURFACE)
    for axis, (title, values) in zip(axes, panels.items()):
        image = _draw_map(axis, values, grid, window, title, cmap=colours, norm=Normalize(-limit, limit))
    bar = figure.colorbar(image, ax=list(axes), location="bottom", shrink=0.6, aspect=45, extend="both")
    bar.set_label("change in the probability of burning", fontsize=8)
    bar.ax.tick_params(labelsize=7)
    return figure
