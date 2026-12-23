"""Step 0 of the U-Net plan: does the CNN's lead over the MLP hold far from training? ROC AUC by distance to training.

From the ensembles' saved validation predictions and folds.parquet's
distance_km (each pixel's distance to the nearest training pixel when its
fold validates). Half 2 only, the half that chose nothing. Per fold and
distance bin, the ROC AUC of the starts' averaged probability; then the mean
over the folds. Bins as in the comparison of rungs (NOTES 2026-12-17), where
the CNNs led within 5 km and fell behind from 25 km out. No retraining; the
test set is not read.

Panel 1: the 5-start ensembles, all 12 folds. Panel 2: repeat 1 only, 3
starts each, beside the U-Net prototype's 3 seeds (runs/scratch_unet/,
prototype_unet_folds.py) once they exist.
    pixi run python manual_zone/scratch/distance_curves_ensembles.py
Writes runs/scratch_unet/distance_curves.csv (per model, fold and bin) and
distance_curves.png.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

OUT_DIR = Path("runs/scratch_unet")
BINS = [0, 5, 25, 50, 100, np.inf]
BIN_NAMES = ["0-5", "5-25", "25-50", "50-100", "100+"]
RUNS = {"FeedforwardSingle": "mlp_single", "FeedforwardTwo": "mlp_two_layer",
        "FeedforwardTapered": "mlp_tapered", "PatchCNN": "cnn_patch"}
# The prototype's settings, each from three starts; the figure shows the plan's (tile 64, 16 maps)
UNET_SETS = {"U-Net (prototype)": ["base", "seed_1985", "seed_1986"],
             "U-Net tile 32": ["tile_32", "tile_32_seed_1985", "tile_32_seed_1986"],
             "U-Net maps 32": ["maps_32", "maps_32_seed_1985", "maps_32_seed_1986"]}
# The reference palette's first three categorical slots (validated for line charts), text inks
COLOURS = {"FeedforwardTwo": "#257de0", "PatchCNN": "#f47230", "U-Net (prototype)": "#00b894"}
TEXT, TEXT_SECONDARY = "#191919", "#666666"

OUT_DIR.mkdir(exist_ok=True)
# Every run dealt the same folds (one split, one seed): checked, then one copy used
fold_map = pd.read_parquet("runs/cnn_patch/folds.parquet", columns=["repeat", "cell_id", "fold", "half",
                                                                     "distance_km"])
for run in RUNS.values():
    other = pd.read_parquet(f"runs/{run}/folds.parquet", columns=fold_map.columns.tolist())
    assert other.sort_values(["repeat", "cell_id"]).reset_index(drop=True).equals(
        fold_map.sort_values(["repeat", "cell_id"]).reset_index(drop=True)), f"{run} dealt other folds"


def averaged(predictions, starts):
    """Each validation pixel's probability averaged over the given starts (one row per repeat, fold and pixel)."""
    chosen = predictions[predictions["start"].isin(starts)]
    return chosen.groupby(["repeat", "fold", "cell_id"], as_index=False).agg(
        label=("label", "first"), probability=("probability", "mean"))


def by_distance(predictions, model, starts):
    """ROC AUC per fold and distance bin, on half 2; a bin needs 200 pixels with 20 of each class."""
    placed = averaged(predictions, starts).merge(fold_map, on=["repeat", "fold", "cell_id"])
    placed = placed[placed["half"] == 2]
    placed["bin"] = pd.cut(placed["distance_km"], BINS, labels=BIN_NAMES, right=False)
    rows = []
    for (repeat, fold, distance_bin), group in placed.groupby(["repeat", "fold", "bin"], observed=True):
        burned = int(group["label"].sum())
        if len(group) >= 200 and min(burned, len(group) - burned) >= 20:
            rows.append({"model": model, "starts": len(starts), "repeat": repeat, "fold": fold,
                         "bin": distance_bin, "pixels": len(group),
                         "roc_auc": roc_auc_score(group["label"], group["probability"])})
    return pd.DataFrame(rows)


curves = []
for model, run in RUNS.items():
    predictions = pd.read_parquet(f"runs/{run}/ensemble_predictions.parquet")
    curves.append(by_distance(predictions, model, [1, 2, 3, 4, 5]).assign(panel="all folds, 5 starts"))
    curves.append(by_distance(predictions[predictions["repeat"] == 1], model, [1, 2, 3])
                  .assign(panel="repeat 1, 3 starts"))
for model, variants in UNET_SETS.items():
    paths = {(start, fold): OUT_DIR / f"{variant}_fold{fold}_predictions.parquet"
             for start, variant in enumerate(variants, start=1) for fold in range(1, 5)}
    if all(path.exists() for path in paths.values()):   # all three starts on all four folds
        parts = [pd.read_parquet(path).assign(repeat=1, fold=fold, start=start)
                 for (start, fold), path in paths.items()]
        curves.append(by_distance(pd.concat(parts), model, [1, 2, 3]).assign(panel="repeat 1, 3 starts"))
curves = pd.concat(curves, ignore_index=True)
# Bins in distance order, not alphabetical (concat turns them back into plain text),
# like factor(levels = ) in R
curves["bin"] = pd.Categorical(curves["bin"], categories=BIN_NAMES, ordered=True)
curves.to_csv(OUT_DIR / "distance_curves.csv", index=False)

# The mean over folds per model and bin, with how many folds had enough pixels
summary = (curves.groupby(["panel", "model", "bin"], observed=True)
           .agg(roc_auc=("roc_auc", "mean"), folds=("fold", "size"), pixels=("pixels", "sum")).reset_index())
print(summary.pivot_table(index=["panel", "model"], columns="bin", values="roc_auc", observed=True).round(3))
# Share of the scored pixels in each bin (all folds, half 2)
shares = (summary[(summary["panel"] == "all folds, 5 starts") & (summary["model"] == "PatchCNN")]
          .set_index("bin")["pixels"])
shares = shares / shares.sum()
print((shares * 100).round(1))

# PatchCNN against FeedforwardTwo on the same folds and bins: the mean gap, and on how many folds the CNN leads
for panel in curves["panel"].unique():
    paired = (curves[(curves["panel"] == panel) & curves["model"].isin(["PatchCNN", "FeedforwardTwo"])]
              .pivot_table(index=["repeat", "fold", "bin"], columns="model", values="roc_auc", observed=True)
              .dropna())
    paired["gap"] = paired["PatchCNN"] - paired["FeedforwardTwo"]
    print(panel, "| PatchCNN minus FeedforwardTwo")
    print(paired.groupby("bin", observed=True)["gap"].agg(mean="mean", cnn_leads=lambda gap: (gap > 0).sum(),
                                                          folds="size").round(3))

# ---------------------------------------------------------------------------
# The figure: one line per model, ROC AUC by distance; labels at the line ends
# ---------------------------------------------------------------------------
figure, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for axis, panel in zip(axes, ["all folds, 5 starts", "repeat 1, 3 starts"]):
    ends = []                                  # (end value, model) for the labels
    for model, colour in COLOURS.items():
        line = summary[(summary["panel"] == panel) & (summary["model"] == model)]
        if line.empty:
            continue
        positions = [BIN_NAMES.index(name) for name in line["bin"]]
        axis.plot(positions, line["roc_auc"], color=colour, linewidth=2, marker="o", markersize=7,
                  markeredgecolor="white", markeredgewidth=1.5)
        ends.append([line["roc_auc"].iloc[-1], model, positions[-1]])
    # Labels at the line ends, pushed apart where two ends nearly meet (at
    # least 0.005 between labels, in ROC AUC), so they never overlap
    ends.sort()
    for lower, upper in zip(ends, ends[1:]):
        upper[0] = max(upper[0], lower[0] + 0.005)
    for value, model, position in ends:
        axis.annotate(model, (position, value), xytext=(8, 0), textcoords="offset points", va="center",
                      color=TEXT, fontsize=9)
    axis.set_xticks(range(len(BIN_NAMES)),
                    [f"{name} km\n{shares.get(name, 0) * 100:.0f}% of pixels" for name in BIN_NAMES])
    axis.set_xlim(-0.3, len(BIN_NAMES) + 0.9)   # room for the labels at the line ends
    axis.set_title(panel.replace("all folds", "All 12 folds").replace("repeat 1", "Repeat 1 (4 folds)"),
                   color=TEXT, fontsize=10, loc="left")
    axis.set_xlabel("Distance to the nearest training pixel", color=TEXT_SECONDARY, fontsize=9)
    axis.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.tick_params(colors=TEXT_SECONDARY, labelsize=8)
axes[0].set_ylabel("ROC AUC on half 2 (mean over folds)", color=TEXT_SECONDARY, fontsize=9)
figure.suptitle("Does the CNN's lead hold away from training? Averaged starts, half 2", color=TEXT, fontsize=11,
                x=0.01, ha="left")
figure.tight_layout()
figure.savefig(OUT_DIR / "distance_curves.png", dpi=150)
print("written", OUT_DIR / "distance_curves.png")
