"""The U-Net prototype beside the MLP and the CNN on the same folds (repeat 1, half 2).

Reads runs/scratch_unet/ (prototype_unet_folds.py) and the ensembles of
runs/mlp_two_layer and runs/cnn_patch, whose repeat-1 starts trained on the
same pixels and were scored on the same half 2. Compares like with like:
single starts with single starts, and the average of 3 starts with the
average of 3 starts (the U-Net's base setting from seeds 1984-1986; the
ensembles' starts 1-3). No training; the test set is not read.
    pixi run python manual_zone/scratch/summarise_unet_prototype.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from edf_dnn.train.metrics import compute_metrics

OUT_DIR = Path("runs/scratch_unet")
RUNS = {"FeedforwardTwo": "mlp_two_layer", "PatchCNN": "cnn_patch"}
# Each U-Net setting from three starts (seeds 1984, 1985, 1986)
UNET_SETS = {"U-Net": ["base", "seed_1985", "seed_1986"],
             "U-Net tile 32": ["tile_32", "tile_32_seed_1985", "tile_32_seed_1986"],
             "U-Net maps 32": ["maps_32", "maps_32_seed_1985", "maps_32_seed_1986"]}

unet = pd.read_csv(OUT_DIR / "unet_folds.csv")
folds = pd.read_parquet("runs/cnn_patch/folds.parquet", columns=["repeat", "cell_id", "half"])
halves = folds[folds["repeat"] == 1].drop(columns="repeat")

# ---------------------------------------------------------------------------
# 1. Each variant, over the four folds
# ---------------------------------------------------------------------------
# Half-1 jumps: the mean change in half-1 ROC AUC from one epoch to the next
# (the CNN's was 0.025, the MLP's 0.005 in the long run, NOTES 2026-12-21)
jumps = {}
for row in unet.itertuples():
    history = pd.read_csv(OUT_DIR / f"{row.variant}_fold{row.fold}_history.csv")
    jumps.setdefault(row.variant, []).append(history["stopping_half_roc_auc"].diff().abs().mean())
by_variant = unet.groupby("variant", sort=False).agg(
    folds=("fold", "size"), roc_auc=("validation_roc_auc", "mean"),
    average_precision=("validation_average_precision", "mean"),
    mean_probability=("validation_mean_probability", "mean"), burned_share=("validation_burned_share", "mean"),
    best_epoch_median=("best_epoch", "median"), minutes=("minutes", "mean"))
by_variant["half_1_jump"] = pd.Series({variant: np.mean(values) for variant, values in jumps.items()})
print(by_variant.round(3).to_string())

# ---------------------------------------------------------------------------
# 2. Single starts, fold by fold: the U-Net's base seeds against the ensembles' starts
# ---------------------------------------------------------------------------
single = {name: unet[unet["variant"].isin(variants)].groupby("fold")["validation_roc_auc"]
          for name, variants in UNET_SETS.items() if unet["variant"].isin(variants).sum() == 12}
for model, run in RUNS.items():
    starts = pd.read_csv(f"runs/{run}/ensemble_folds.csv")
    single[model] = starts[starts["repeat"] == 1].groupby("fold")["validation_roc_auc"]
table = pd.concat({model: groups.agg(["mean", "min", "max"]) for model, groups in single.items()}, axis=1)
print("\nSingle starts, half-2 ROC AUC (U-Nets: 3 seeds; the others: 5 starts)")
print(table.round(3).to_string())

# ---------------------------------------------------------------------------
# 3. Averages of 3 starts, fold by fold
# ---------------------------------------------------------------------------
averaged = {}
for name, variants in UNET_SETS.items():
    paths = [OUT_DIR / f"{variant}_fold{fold}_predictions.parquet" for variant in variants for fold in range(1, 5)]
    if all(path.exists() for path in paths):
        parts = [pd.read_parquet(path).assign(fold=int(path.stem.split("_fold")[1][0])) for path in paths]
        averaged[name] = pd.concat(parts).groupby(["fold", "cell_id"], as_index=False).agg(
            label=("label", "first"), half=("half", "first"), probability=("probability", "mean"))
for model, run in RUNS.items():
    predictions = pd.read_parquet(f"runs/{run}/ensemble_predictions.parquet",
                                  filters=[("repeat", "==", 1), ("start", "<=", 3)])
    averaged[model] = (predictions.groupby(["fold", "cell_id"], as_index=False)
                       .agg(label=("label", "first"), probability=("probability", "mean"))
                       .merge(halves, on="cell_id"))
rows = []
for model, predictions in averaged.items():
    for fold, group in predictions[predictions["half"] == 2].groupby("fold"):
        metrics = compute_metrics(group["label"], group["probability"])
        rows.append({"model": model, "fold": fold, "roc_auc": metrics["roc_auc"],
                     "average_precision": metrics["average_precision"],
                     "mean_probability": group["probability"].mean(), "burned_share": group["label"].mean()})
rows = pd.DataFrame(rows)
print("\nAverage of 3 starts, half 2")
print(rows.pivot_table(index="fold", columns="model", values=["roc_auc", "average_precision"]).round(3).to_string())
print(rows.groupby("model")[["roc_auc", "average_precision", "mean_probability", "burned_share"]].mean()
      .round(3).to_string())
