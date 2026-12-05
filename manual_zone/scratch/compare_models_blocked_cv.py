"""Five blocked folds: logistic regression, the MLP and four CNN variants, with the distance curve.

compare_mlp_cnn_blocked.py did fold 1 only: on held-out 50 km blocks the
MLP and the CNN tied (ROC AUC 0.765 and 0.767), the CNN overfitting after
its first epoch, and the networks' scores fell with distance to the nearest
training pixel while the logistic regression's did not (NOTES 2026-12-04).
One fold is noisy, so this runs all five, with three CNN variants that
might overfit less:

- learning rate 1e-4 instead of 1e-3: smaller steps, so the best moment is
  not already over by the end of the first epoch
- patch 9 instead of 15: a smaller window, harder to recognise a place by
- both together

Every model sees the same blocks, folds, scaling and downsampling. The
predictions are saved with each pixel's distance to the nearest training
pixel, so the distance curve and the scores at a buffer d (NOTES
2026-12-02, "Buffer on the validation side") come from the saved files
without retraining: step 3 of the spatial-folds plan, on the development data.

An overnight run (4 to 6 hours). Results are saved after every model and
fold in runs/scratch_blocked_cv/ (gitignored), and a rerun skips what is
already there, so a crash or a sleeping laptop loses one training at most.
Run with:
    pixi run python manual_zone/scratch/compare_models_blocked_cv.py
Section 3 only reads the saved files: run it on its own to look again.
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rioxarray
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import MinMaxScaler

from edf_dnn.data.batching import PatchDataset, batch_loader, table_to_grid, table_to_tensors
from edf_dnn.data.blocks import (assign_block_folds, assign_blocks, distance_to_training_km,
                                 hold_out_test_blocks)
from edf_dnn.data.grid import crop_to_grid, open_stack, to_pixel_table
from edf_dnn.data.splits import downsample
from edf_dnn.models.cnn import PatchCNN
from edf_dnn.models.mlp import FeedforwardTwo
from edf_dnn.train.loop import choose_device, fit, predict_probabilities

# ---------------------------------------------------------------------------
# 0. Settings
# ---------------------------------------------------------------------------
config = yaml.safe_load(open("configs/data.yaml"))
target, variables, seed = config["target"], config["variables"], config["random_seed"]
device = choose_device("auto")
output = Path("runs/scratch_blocked_cv")
output.mkdir(parents=True, exist_ok=True)

# The models, in the order they run: cheapest and most important first, so
# a run cut short in the morning still has every fold of those
models = {
    "logistic":       {"kind": "logistic"},
    "mlp":            {"kind": "mlp", "learning_rate": 1e-3},
    "cnn_p15_lr1e-3": {"kind": "cnn", "patch_size": 15, "learning_rate": 1e-3},
    "cnn_p9_lr1e-3":  {"kind": "cnn", "patch_size": 9,  "learning_rate": 1e-3},
    "cnn_p15_lr1e-4": {"kind": "cnn", "patch_size": 15, "learning_rate": 1e-4},
    "cnn_p9_lr1e-4":  {"kind": "cnn", "patch_size": 9,  "learning_rate": 1e-4},
}
# MLP: its best random-fold setting, with run.py's limits (as in compare_mlp_cnn_blocked.py)
mlp_hidden_size, mlp_dropout, mlp_batch_size = 256, 0.1, 4096
mlp_max_epochs, mlp_patience = 1000, 30
# CNN: as in compare_mlp_cnn_blocked.py; patience 10 CNN epochs = 4,340 weight updates
cnn_hidden_size, cnn_dropout, cnn_batch_size = 128, 0.1, 256
cnn_max_epochs, cnn_patience = 50, 10

# ---------------------------------------------------------------------------
# 1. Load, then the blocked split: test blocks and five folds of whole blocks
# ---------------------------------------------------------------------------
stack = open_stack(f"{config['data_dir']}/{config['historical_raster']}", [target] + variables)
template = rioxarray.open_rasterio(f"{config['data_dir']}/{config['future_raster']}")
historical_data = to_pixel_table(crop_to_grid(stack, template))
grid_shape = (template.rio.height, template.rio.width)

historical_data["block_id"] = assign_blocks(historical_data, config["block_size_km"])
pool, test = hold_out_test_blocks(historical_data, target, config["test_fraction"], seed)
pool["fold"] = assign_block_folds(pool, target, config["n_folds"], seed)
print(pool.groupby("fold")[target].agg(["size", "mean"]).round(3))   # pixels and burned share per fold

# ---------------------------------------------------------------------------
# 2. Train and predict: every model on every fold, saved as it goes
# ---------------------------------------------------------------------------
# Anything already saved by an earlier, interrupted run is kept and skipped
results_file, predictions_file, history_file = (output / "results.csv", output / "predictions.parquet",
                                                output / "history.csv")
results = pd.read_csv(results_file).to_dict("records") if results_file.exists() else []
predictions = [pd.read_parquet(predictions_file)] if predictions_file.exists() else []
histories = [pd.read_csv(history_file)] if history_file.exists() else []
done = {(row["model"], row["fold"]) for row in results}

# Per fold: what every model shares (split, scaler, downsampled pixels,
# distances), worked out once. The predictor grid is made on first use.
folds = {}
for fold in range(1, config["n_folds"] + 1):
    training, validation = pool[pool["fold"] != fold], pool[pool["fold"] == fold]
    scaler = MinMaxScaler().fit(training[variables])          # training pixels only
    folds[fold] = {"validation": validation, "scaler": scaler,
                   "balanced": downsample(training, target, seed),
                   "distance_km": distance_to_training_km(training, validation), "grid": None}


def train_network(model, training_loader, validation_loader, learning_rate, max_epochs, patience):
    """fit() with the usual loss and optimizer; returns the history, best epoch and minutes taken."""
    start = time.perf_counter()
    history, best_epoch = fit(model, training_loader, validation_loader, torch.nn.BCEWithLogitsLoss(),
                              torch.optim.Adam(model.parameters(), lr=learning_rate),
                              device, max_epochs, patience)
    return history, best_epoch, (time.perf_counter() - start) / 60


for name, settings in models.items():
    for fold, shared in folds.items():
        if (name, fold) in done:
            continue
        validation, scaler, balanced = shared["validation"], shared["scaler"], shared["balanced"]
        torch.manual_seed(seed)                               # same start for every model and fold

        if settings["kind"] == "logistic":
            # Unpenalised, like glm() in R: the linear baseline, which can't memorise places
            start = time.perf_counter()
            logistic = LogisticRegression(C=np.inf, max_iter=10_000).fit(
                scaler.transform(balanced[variables]), balanced[target])
            fold_predictions = pd.DataFrame({
                "cell_id": validation["cell_id"].to_numpy(), "label": validation[target].to_numpy(),
                "probability": logistic.predict_proba(scaler.transform(validation[variables]))[:, 1]})
            history, best_epoch, minutes = None, np.nan, (time.perf_counter() - start) / 60

        elif settings["kind"] == "mlp":
            training_loader = batch_loader(table_to_tensors(balanced, variables, scaler, target),
                                           mlp_batch_size, shuffle=True)
            validation_loader = batch_loader(table_to_tensors(validation, variables, scaler, target),
                                             mlp_batch_size, shuffle=False)
            model = FeedforwardTwo(len(variables), mlp_hidden_size, mlp_dropout).to(device)
            history, best_epoch, minutes = train_network(model, training_loader, validation_loader,
                                                         settings["learning_rate"], mlp_max_epochs, mlp_patience)
            fold_predictions = predict_probabilities(model, validation_loader, device)

        else:   # cnn
            if shared["grid"] is None:
                shared["grid"] = table_to_grid(historical_data, variables, scaler, grid_shape)
            patch_size = settings["patch_size"]
            training_loader = batch_loader(PatchDataset(shared["grid"], balanced, patch_size, target),
                                           cnn_batch_size, shuffle=True)
            validation_loader = batch_loader(PatchDataset(shared["grid"], validation, patch_size, target),
                                             4096, shuffle=False)
            model = PatchCNN(len(variables) + 1, patch_size, cnn_hidden_size, cnn_dropout).to(device)
            history, best_epoch, minutes = train_network(model, training_loader, validation_loader,
                                                         settings["learning_rate"], cnn_max_epochs, cnn_patience)
            fold_predictions = predict_probabilities(model, validation_loader, device)

        # Each prediction with its pixel's distance to the nearest training pixel, joined by cell_id
        fold_predictions = fold_predictions.merge(validation[["cell_id"]].join(shared["distance_km"]),
                                                  on="cell_id")
        fold_predictions["model"], fold_predictions["fold"] = name, fold
        predictions.append(fold_predictions)
        results.append({"model": name, "fold": fold, "best_epoch": best_epoch,
                        "epochs_run": np.nan if history is None else len(history),
                        "minutes": round(minutes, 2),
                        "roc_auc": roc_auc_score(fold_predictions["label"], fold_predictions["probability"]),
                        "average_precision": average_precision_score(fold_predictions["label"],
                                                                     fold_predictions["probability"])})
        if history is not None:
            histories.append(history.assign(model=name, fold=fold))

        # Rewrite the files after every training: the crash guard
        pd.DataFrame(results).to_csv(results_file, index=False)
        pd.concat(predictions, ignore_index=True).to_parquet(predictions_file)
        if histories:
            pd.concat(histories, ignore_index=True).to_csv(history_file, index=False)
        print(name, fold, "best epoch", best_epoch, "ROC AUC", round(results[-1]["roc_auc"], 3),
              round(minutes, 1), "min", flush=True)

# ---------------------------------------------------------------------------
# 3. Look at it: from the saved files only
# ---------------------------------------------------------------------------
results = pd.read_csv(results_file)
predictions = pd.read_parquet(predictions_file)
model_order = list(models)

# 3a. Each model over the five folds: mean and spread of ROC AUC
summary = results.groupby("model").agg(
    folds=("fold", "size"), roc_auc_mean=("roc_auc", "mean"), roc_auc_sd=("roc_auc", "std"),
    average_precision_mean=("average_precision", "mean"),
    best_epoch_median=("best_epoch", "median"), minutes_total=("minutes", "sum")).reindex(model_order)
print(summary.round(3).to_string())

# 3b. Fold by fold: does the ranking hold in every fold, or only on average?
print(results.pivot(index="fold", columns="model", values="roc_auc")
      .reindex(columns=model_order).round(3).to_string())

# 3c. ROC AUC by distance to the nearest training pixel, all folds' pixels
# together (the bins of verify_blocks.py). A curve that falls with distance
# = the model scores better where training pixels are close: borrowing from
# neighbours. Flat = no borrowing.
predictions["distance_bin"] = pd.cut(predictions["distance_km"], [0, 1.5, 3, 5, 10, 25, np.inf])
curve_rows = []
for (name, distance_bin), pixels in predictions.groupby(["model", "distance_bin"], observed=True):
    curve_rows.append({"model": name, "distance_km": str(distance_bin), "pixels": len(pixels),
                       "roc_auc": roc_auc_score(pixels["label"], pixels["probability"])})
curve = pd.DataFrame(curve_rows).pivot(index="distance_km", columns="model", values="roc_auc")
curve = curve.reindex(index=[str(b) for b in predictions["distance_bin"].cat.categories],
                      columns=[name for name in model_order if name in curve.columns])
print(curve.round(3).to_string())

# 3d. The scores if only pixels at least d km from training were scored (the
# validation-side buffer): mean over folds, and the share of pixels kept
buffer_rows = []
for d in [0, 2, 3, 5, 10]:
    kept = predictions[predictions["distance_km"] >= d]
    for (name, fold), pixels in kept.groupby(["model", "fold"]):
        buffer_rows.append({"d_km": d, "model": name, "fold": fold,
                            "roc_auc": roc_auc_score(pixels["label"], pixels["probability"])})
by_buffer = (pd.DataFrame(buffer_rows).groupby(["d_km", "model"])["roc_auc"].mean()
             .unstack("model").reindex(columns=[name for name in model_order if name in curve.columns]))
by_buffer["share_kept"] = [np.mean(predictions.drop_duplicates(["fold", "cell_id"])["distance_km"] >= d)
                           for d in by_buffer.index]
print(by_buffer.round(3).to_string())

# 3e. The distance curves on one plot
plt.figure(figsize=(8, 5))
for name in curve.columns:
    plt.plot(curve.index, curve[name], marker="o", label=name)
plt.xlabel("km to the nearest training pixel")
plt.ylabel("validation ROC AUC (all five folds)")
plt.legend()
plt.tight_layout()

# Tidy up before exit, which avoids rioxarray's harmless shutdown message
del stack, template
import gc
gc.collect()
