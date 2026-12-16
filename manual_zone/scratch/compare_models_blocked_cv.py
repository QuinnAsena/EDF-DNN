"""Five blocked folds: logistic regression, the MLP and four CNN variants, with the distance curve.

compare_mlp_cnn_blocked.py does fold 1 only. On the development data the
MLP and the CNN tied there, the CNN overfitting after its first epoch, and
the networks' scores fell with distance to the nearest training pixel while
the logistic regression's did not (NOTES 2026-12-04). One fold is noisy, so
this runs all five, with three CNN variants that might overfit less:

- learning rate 1e-4 instead of 1e-3: smaller steps, so the best moment is
  not already over by the end of the first epoch
- patch 9 instead of 15: a smaller window, harder to recognise a place by
- both together

Every model sees the same blocks, folds, scaling and downsampling. The
predictions are saved with each pixel's distance to the nearest training
pixel, so the distance curve and the scores at a buffer d (NOTES
2026-12-02, "Buffer on the validation side") come from the saved files
without retraining: step 3 of the spatial-folds plan.

Its results in NOTES "Five blocked folds: logistic regression, MLP and four
CNNs (2026-12-04)" and "Weekend additions: seeds, patch 3, CNN head and
dropout, MLP grid on blocked folds (2026-12-05)" came from the development
data and 50 km blocks; a rerun gives the real data's (data.yaml's blocks
and variables).

Weekend additions (2026-12-05), after the overnight results showed no CNN
clearly above the MLP on the development data. They are appended to the
same list of models, so a run with the first six done keeps them and only
the new ones run:

- the MLP and the patch-9 CNN again from two more training seeds (new
  starting weights, batch order and dropout; same folds and pixels): how
  much a score moves by chance alone, so we know which differences count
- patch 3, only the eight direct neighbours: if it scores like patch 9,
  the wider window adds nothing
- patch 9 with a smaller head (hidden 64) and more dropout (0.3, 0.5): can
  the CNN be slowed down from fitting place-specific detail?
- the rest of the mlp_two_layer grid (configs/experiments/): its best
  setting was picked on random folds; is it still the best on blocked
  folds? Then both networks are compared after tuning.

Results are saved after every model and fold in runs/scratch_blocked_cv/
(gitignored), and a rerun skips what is already there, so a crash or a
sleeping laptop loses one training at most. A rerun knows a training by
its model name and fold only: to change a model's settings, give it a new
name, or its old results are kept. The folder also records which data
file, block size and variables its results came from (data_file.txt): a
rerun with any of them changed stops, rather than mix old and new results.
Run with (many hours on the laptop's CPU: overnight or a weekend):
    pixi run python manual_zone/scratch/compare_models_blocked_cv.py
Section 3 only reads the saved files: to look again, run the imports,
section 0 and section 3 (no loading or training).
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import MinMaxScaler

from edf_dnn.data.batching import PatchDataset, batch_loader, table_to_grid, table_to_tensors
from edf_dnn.data.blocks import (assign_block_folds, assign_blocks, distance_to_training_km,
                                 hold_out_test_blocks)
from edf_dnn.data.source import describe_file, historical_table_path, load_data_config
from edf_dnn.data.splits import downsample
from edf_dnn.models.cnn import PatchCNN
from edf_dnn.models.mlp import FeedforwardTwo
from edf_dnn.train.loop import choose_device, fit, predict_probabilities
from edf_dnn.train.run import load_pixel_table

# ---------------------------------------------------------------------------
# 0. Settings
# ---------------------------------------------------------------------------
config = load_data_config()   # configs/data.yaml: the real data
target, variables, seed = config["target"], config["variables"], config["random_seed"]
device = choose_device("auto")
output = Path("runs/scratch_blocked_cv")
output.mkdir(parents=True, exist_ok=True)
results_file, predictions_file, history_file = (output / "results.csv", output / "predictions.parquet",
                                                output / "history.csv")

# The models, in the order they run: cheapest and most important first, so
# a run cut short in the morning still has every fold of those
models = {
    "logistic":       {"kind": "logistic"},
    "mlp":            {"kind": "mlp", "learning_rate": 1e-3},
    "cnn_p15_lr1e-3": {"kind": "cnn", "patch_size": 15, "learning_rate": 1e-3},
    "cnn_p9_lr1e-3":  {"kind": "cnn", "patch_size": 9,  "learning_rate": 1e-3},
    "cnn_p15_lr1e-4": {"kind": "cnn", "patch_size": 15, "learning_rate": 1e-4},
    "cnn_p9_lr1e-4":  {"kind": "cnn", "patch_size": 9,  "learning_rate": 1e-4},
    # Weekend additions (2026-12-05). A setting not given takes the default
    # below (hidden size, dropout, the training seed 1984).
    # Training noise: the same two settings from other seeds
    "mlp_seed1985":           {"kind": "mlp", "learning_rate": 1e-3, "training_seed": seed + 1},
    "mlp_seed1986":           {"kind": "mlp", "learning_rate": 1e-3, "training_seed": seed + 2},
    "cnn_p9_lr1e-3_seed1985": {"kind": "cnn", "patch_size": 9, "learning_rate": 1e-3, "training_seed": seed + 1},
    "cnn_p9_lr1e-3_seed1986": {"kind": "cnn", "patch_size": 9, "learning_rate": 1e-3, "training_seed": seed + 2},
    # Does any window beyond the direct neighbours help?
    "cnn_p3_lr1e-3":          {"kind": "cnn", "patch_size": 3, "learning_rate": 1e-3},
    # Patch 9 with a smaller head and more dropout, all at learning rate 1e-3
    "cnn_p9_h128_d0.3":       {"kind": "cnn", "patch_size": 9, "learning_rate": 1e-3, "dropout": 0.3},
    "cnn_p9_h128_d0.5":       {"kind": "cnn", "patch_size": 9, "learning_rate": 1e-3, "dropout": 0.5},
    "cnn_p9_h64_d0.1":        {"kind": "cnn", "patch_size": 9, "learning_rate": 1e-3, "hidden_size": 64},
    "cnn_p9_h64_d0.3":        {"kind": "cnn", "patch_size": 9, "learning_rate": 1e-3, "hidden_size": 64, "dropout": 0.3},
    "cnn_p9_h64_d0.5":        {"kind": "cnn", "patch_size": 9, "learning_rate": 1e-3, "hidden_size": 64, "dropout": 0.5},
    # The rest of the mlp_two_layer grid ("mlp" above is hidden 256, dropout 0.1, 1e-3)
    "mlp_h128_d0.1_lr1e-3":   {"kind": "mlp", "learning_rate": 1e-3, "hidden_size": 128},
    "mlp_h128_d0.2_lr1e-3":   {"kind": "mlp", "learning_rate": 1e-3, "hidden_size": 128, "dropout": 0.2},
    "mlp_h256_d0.2_lr1e-3":   {"kind": "mlp", "learning_rate": 1e-3, "dropout": 0.2},
    "mlp_h128_d0.1_lr5e-4":   {"kind": "mlp", "learning_rate": 5e-4, "hidden_size": 128},
    "mlp_h128_d0.2_lr5e-4":   {"kind": "mlp", "learning_rate": 5e-4, "hidden_size": 128, "dropout": 0.2},
    "mlp_h256_d0.1_lr5e-4":   {"kind": "mlp", "learning_rate": 5e-4},
    "mlp_h256_d0.2_lr5e-4":   {"kind": "mlp", "learning_rate": 5e-4, "dropout": 0.2},
}
# MLP: its best random-fold setting on the development data, with run.py's
# limits (as in compare_mlp_cnn_blocked.py)
mlp_hidden_size, mlp_dropout, mlp_batch_size = 256, 0.1, 4096
mlp_max_epochs, mlp_patience = 1000, 30
# CNN: as in compare_mlp_cnn_blocked.py, which explains the patience of 10
cnn_hidden_size, cnn_dropout, cnn_batch_size = 128, 0.1, 256
cnn_max_epochs, cnn_patience = 50, 10

# ---------------------------------------------------------------------------
# 1. Load, then the blocked split: test blocks and five folds of whole blocks
# ---------------------------------------------------------------------------
# What the saved results come from. Resuming into a folder made from another
# version of the file, another block size or other variables would mix two
# sets of results, so that stops here: move the old folder away first
data_used = (f"{historical_table_path(config).name}: {describe_file(historical_table_path(config))}; "
             f"block_size_km {config['block_size_km']}; {len(variables)} variables")
data_file = output / "data_file.txt"
if data_file.exists() and data_file.read_text().strip() != data_used:
    raise RuntimeError(f"{output} holds results from other data ({data_file.read_text().strip()}); "
                       f"now: {data_used}. Move the folder away to start afresh")
data_file.write_text(data_used + "\n")

historical_data = load_pixel_table(config)   # the copy in data/, checked against the source first
grid_shape = (config["grid"]["n_rows"], config["grid"]["n_columns"])

historical_data["block_id"] = assign_blocks(historical_data, config["block_size_km"])
pool, test = hold_out_test_blocks(historical_data, target, config["test_fraction"], seed)
pool["fold"] = assign_block_folds(pool, target, config["n_folds"], seed)
print(pool.groupby("fold")[target].agg(["size", "mean"]).round(3))   # pixels and burned share per fold

# ---------------------------------------------------------------------------
# 2. Train and predict: every model on every fold, saved as it goes
# ---------------------------------------------------------------------------
# Anything already saved by an earlier, interrupted run is kept and skipped.
# results.csv is written last after every training (below), so it is the
# record of what finished: predictions or history of a training that crashed
# before results.csv was written are dropped here, and that training reruns.
results = pd.read_csv(results_file).to_dict("records") if results_file.exists() else []
done = {(row["model"], row["fold"]) for row in results}


def finished_only(table):
    """The rows of trainings listed in results.csv."""
    return table[[pair in done for pair in zip(table["model"], table["fold"])]]


predictions = [finished_only(pd.read_parquet(predictions_file))] if predictions_file.exists() else []
histories = [finished_only(pd.read_csv(history_file))] if history_file.exists() else []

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
        # The training seed sets the starting weights, the batch order and
        # dropout. Same for every model and fold unless a model says
        # otherwise; the folds and downsampled pixels always keep the seed 1984
        torch.manual_seed(settings.get("training_seed", seed))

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
            model = FeedforwardTwo(len(variables), settings.get("hidden_size", mlp_hidden_size),
                                   settings.get("dropout", mlp_dropout)).to(device)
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
            model = PatchCNN(len(variables) + 1, patch_size, settings.get("hidden_size", cnn_hidden_size),
                             settings.get("dropout", cnn_dropout)).to(device)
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

        # Rewrite the files after every training: the crash guard. results.csv
        # last, so a training only counts as done once its predictions are saved
        pd.concat(predictions, ignore_index=True).to_parquet(predictions_file)
        if histories:
            pd.concat(histories, ignore_index=True).to_csv(history_file, index=False)
        pd.DataFrame(results).to_csv(results_file, index=False)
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

# The tables below have one row per model (with the weekend additions there
# are too many models for columns); models still to run are left out
finished = [name for name in model_order if name in set(results["model"])]

# 3b. Fold by fold: does the ranking hold in every fold, or only on average?
print(results.pivot(index="model", columns="fold", values="roc_auc")
      .reindex(finished).round(3).to_string())

# 3c. ROC AUC by distance to the nearest training pixel (the bins of
# verify_blocks.py): scored within each fold, then the mean over folds, as
# in 3a and 3d. A curve that falls with distance = the model scores better
# where training pixels are close: borrowing from neighbours. Flat = no
# borrowing.
# Why not all folds' pixels pooled into one score (as this table did until
# the 2026-12-07 audit): each fold is a different model, and their
# probabilities sit a little higher or lower overall. Pooled, a burned pixel
# from one fold is ranked against an unburned pixel from another, which
# costs a model whose folds differ in that way, and bins whose pixels come
# unevenly from the folds (over 25 km on the development data) most of all.
# The bins were chosen for 50 km blocks: with larger ones most pixels fall
# in the last bin, so revisit them after verify_blocks.py on the real data
predictions["distance_bin"] = pd.cut(predictions["distance_km"], [0, 1.5, 3, 5, 10, 25, np.inf])
curve_rows = []
for (name, fold, distance_bin), pixels in predictions.groupby(["model", "fold", "distance_bin"],
                                                               observed=True):
    curve_rows.append({"model": name, "fold": fold, "distance_km": str(distance_bin),
                       "pixels": len(pixels),
                       "roc_auc": roc_auc_score(pixels["label"], pixels["probability"])})
curve_rows = pd.DataFrame(curve_rows)
bin_order = [str(b) for b in predictions["distance_bin"].cat.categories]
curve = (curve_rows.groupby(["model", "distance_km"])["roc_auc"].mean().unstack("distance_km")
         .reindex(index=finished, columns=bin_order))
print(curve.round(3).to_string())
# Pixels per bin in each fold (the same for every model): how evenly the folds fill each bin
print(curve_rows[curve_rows["model"] == "logistic"]
      .pivot(index="fold", columns="distance_km", values="pixels").reindex(columns=bin_order).to_string())

# 3d. The scores if only pixels at least d km from training were scored (the
# validation-side buffer): mean over folds, and the share of pixels kept
buffer_rows = []
for d in [0, 2, 3, 5, 10]:
    kept = predictions[predictions["distance_km"] >= d]
    for (name, fold), pixels in kept.groupby(["model", "fold"]):
        buffer_rows.append({"d_km": d, "model": name, "fold": fold,
                            "roc_auc": roc_auc_score(pixels["label"], pixels["probability"])})
by_buffer = (pd.DataFrame(buffer_rows).groupby(["model", "d_km"])["roc_auc"].mean()
             .unstack("d_km").reindex(finished))
print(by_buffer.round(3).to_string())
share_kept = {d: np.mean(predictions.drop_duplicates(["fold", "cell_id"])["distance_km"] >= d)
              for d in by_buffer.columns}
print("share of validation pixels kept:", {d: round(float(share), 3) for d, share in share_kept.items()})

# 3e. Training noise: one setting trained from three seeds, on the same
# folds and pixels. The spread over seeds is how much a score moves by
# chance alone: two settings whose five-fold means differ by less than a
# few times this could swap places with another seed. (Three seeds give a
# rough spread only.)
seed_groups = {"mlp": ["mlp", "mlp_seed1985", "mlp_seed1986"],
               "cnn_p9_lr1e-3": ["cnn_p9_lr1e-3", "cnn_p9_lr1e-3_seed1985", "cnn_p9_lr1e-3_seed1986"]}
for base, names in seed_groups.items():
    by_seed = (results[results["model"].isin(names)]
               .pivot(index="fold", columns="model", values="roc_auc").reindex(columns=names))
    print(by_seed.round(3).to_string())
    print(base, "| sd over seeds, mean over folds:", round(by_seed.std(axis=1).mean(), 3),
          "| sd of the five-fold mean over seeds:", round(by_seed.mean().std(), 3))

# 3f. How far each training's best epoch sticks out above the epochs just
# before and after it, median over folds. Early stopping keeps the best
# epoch, so a spike that stands out is partly luck on this validation fold:
# a noisy curve flatters its model more than a smooth one does.
history = pd.read_csv(history_file).sort_values(["model", "fold", "epoch"])
spike_rows = []
for (name, fold), one_training in history.groupby(["model", "fold"]):
    roc_auc = one_training["validation_roc_auc"].to_numpy()
    best = roc_auc.argmax()                                   # the epoch fit() kept
    around = roc_auc[[i for i in (best - 1, best + 1) if 0 <= i < len(roc_auc)]]
    spike_rows.append({"model": name, "fold": fold, "spike": roc_auc[best] - around.mean()})
print(pd.DataFrame(spike_rows).groupby("model")["spike"].median().reindex(finished).dropna().round(3).to_string())

# 3g. The distance curves on one plot: window sizes against the MLP and the
# linear model (edit the list to compare others)
plot_models = ["logistic", "mlp", "cnn_p3_lr1e-3", "cnn_p9_lr1e-3", "cnn_p15_lr1e-3"]
plt.figure(figsize=(8, 5))
for name in [name for name in plot_models if name in curve.index]:
    plt.plot(curve.columns, curve.loc[name], marker="o", label=name)
plt.xlabel("km to the nearest training pixel")
plt.ylabel("validation ROC AUC (mean over five folds)")
plt.legend()
plt.tight_layout()
