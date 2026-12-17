"""Blocked cross-validation on the real data: CNN rung 2 against rung 3, the MLP as the yardstick.

The question (TODO, the CNN ladder): does the CNN gain from WHERE things
sit in its window, or only from the centre pixel plus a summary of its
surroundings?

- rung 3, PatchCNN: the whole patch, position kept, through a flattening head
- rung 2, CentreContextCNN: the centre pixel's own values plus the
  neighbourhood averaged by global average pooling, position lost

Both at patch 9 with the same settings, on data.yaml's split: 200 km
blocks, a 20% test set (left alone here) and 4 folds of whole blocks. The
logistic regression is the linear baseline; the MLP, which sees no
neighbours at all, is the yardstick.

Honest scores. Early stopping keeps a network's best epoch on its
validation pixels, so the score on those same pixels flatters a model
whose curve is noisy (on the development data by about as much as the
CNN's lead over the MLP; NOTES 2026-12-05). Here each validation fold's
blocks are split into two halves: half 1 chooses the epoch (early
stopping), half 2 scores it. Both halves' predictions are saved. The
logistic regression has no epochs, so its two halves show how much the
halves differ by themselves.

Every model sees the same blocks, folds, halves, scaling and downsampling.
The predictions are saved with each pixel's distance to the nearest
training pixel, so the distance curve and the scores at a cutoff d come
from the saved files without retraining.

Earlier versions compared 24 models on the development data and 50 km
blocks (NOTES "Five blocked folds" 2026-12-04, "Weekend additions"
2026-12-05); that list of models is in git history (before 2026-12-16).

Results are saved after every model and fold in runs/scratch_blocked_cv/
(gitignored), and a rerun skips what is already there, so a crash or a
sleeping laptop loses one training at most. A rerun knows a training by
its model name and fold only: to change a model's settings, give it a new
name, or its old results are kept. The folder also records which data
file, block size, split and variables its results came from
(data_file.txt): a rerun with any of them changed stops, rather than mix
old and new results. Run it on its own (memory: NOTES 2026-12-16):
    pixi run python manual_zone/scratch/compare_models_blocked_cv.py
On the laptop's CPU, roughly 3 hours for the first four models, then the
seed repeats: overnight. Section 3 only reads the saved files: to look
again, run the imports, section 0 and section 3 (no loading or training).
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
from edf_dnn.models.cnn import CentreContextCNN, PatchCNN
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
# a run cut short in the morning still has every fold of those. A setting
# not given takes the default below (hidden size, dropout, the training
# seed 1984). Model kinds: "cnn" is PatchCNN (rung 3), "centre" is
# CentreContextCNN (rung 2); both take the same arguments.
models = {
    "logistic":  {"kind": "logistic"},
    "mlp":       {"kind": "mlp", "learning_rate": 1e-3},
    "cnn_p9":    {"kind": "cnn", "patch_size": 9, "learning_rate": 1e-3},      # rung 3
    "centre_p9": {"kind": "centre", "patch_size": 9, "learning_rate": 1e-3},   # rung 2
    # Training noise: the three networks from two more training seeds (new
    # starting weights, batch order and dropout; same folds and pixels). How
    # much a score moves by chance alone, so we know which differences count
    "mlp_seed1985":       {"kind": "mlp", "learning_rate": 1e-3, "training_seed": seed + 1},
    "cnn_p9_seed1985":    {"kind": "cnn", "patch_size": 9, "learning_rate": 1e-3, "training_seed": seed + 1},
    "centre_p9_seed1985": {"kind": "centre", "patch_size": 9, "learning_rate": 1e-3, "training_seed": seed + 1},
    "mlp_seed1986":       {"kind": "mlp", "learning_rate": 1e-3, "training_seed": seed + 2},
    "cnn_p9_seed1986":    {"kind": "cnn", "patch_size": 9, "learning_rate": 1e-3, "training_seed": seed + 2},
    "centre_p9_seed1986": {"kind": "centre", "patch_size": 9, "learning_rate": 1e-3, "training_seed": seed + 2},
}
cnn_classes = {"cnn": PatchCNN, "centre": CentreContextCNN}
# MLP: its best random-fold setting on the development data, with run.py's
# limits (as in compare_mlp_cnn_blocked.py)
mlp_hidden_size, mlp_dropout, mlp_batch_size = 256, 0.1, 4096
mlp_max_epochs, mlp_patience = 1000, 30
# CNNs: as in compare_mlp_cnn_blocked.py, which explains the patience of 10
cnn_hidden_size, cnn_dropout, cnn_batch_size = 128, 0.1, 256
cnn_max_epochs, cnn_patience = 50, 10
# Validation halves: half 1 chooses the epoch, half 2 scores it
stopping_half, scoring_half = 1, 2
# Distance bins (km to the nearest training pixel) and cutoffs d, for 200 km
# blocks, where validation pixels sit a median of 47 km from training
# (verify_blocks.py, NOTES 2026-12-16)
distance_bins = [0, 1.5, 3, 5, 10, 25, 50, 100, np.inf]
cutoffs_km = [0, 2, 5, 10, 20]

# ---------------------------------------------------------------------------
# 1. Load, then the blocked split: test blocks and the folds, whole blocks
# ---------------------------------------------------------------------------
# What the saved results come from. Resuming into a folder made from another
# version of the file, another block size, another split or other variables
# would mix two sets of results, so that stops here: move the old folder away first
data_used = (f"{historical_table_path(config).name}: {describe_file(historical_table_path(config))}; "
             f"block_size_km {config['block_size_km']}; test_fraction {config['test_fraction']}; "
             f"n_folds {config['n_folds']}; {len(variables)} variables")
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

# Per fold: what every model shares (split, halves, scaler, downsampled
# pixels, distances), worked out once
folds = {}
for fold in range(1, config["n_folds"] + 1):
    training, validation = pool[pool["fold"] != fold], pool[pool["fold"] == fold].copy()
    # The validation fold's blocks dealt into two halves, the way the folds
    # were dealt: whole blocks, similar size and burned share
    validation["half"] = assign_block_folds(validation, target, 2, seed)
    scaler = MinMaxScaler().fit(training[variables])          # training pixels only
    folds[fold] = {"validation": validation, "scaler": scaler,
                   "balanced": downsample(training, target, seed),
                   "distance_km": distance_to_training_km(training, validation)}
    print(fold, validation.groupby("half")[target].agg(["size", "mean"]).round(3).to_dict("index"))

# The CNNs' predictor grid (every cell, scaled with one fold's scaler) is
# about 1.9 GB, so only the current fold's is kept: rebuilt when the fold
# changes (seconds), rather than four of them held at once
grid_in_memory = {"fold": None, "grid": None}


def predictor_grid(fold):
    """The fold's scaled predictor grid, made when first needed."""
    if grid_in_memory["fold"] != fold:
        grid_in_memory["grid"] = None                         # free the old one before making the new
        grid_in_memory["grid"] = table_to_grid(historical_data, variables, folds[fold]["scaler"], grid_shape)
        grid_in_memory["fold"] = fold
    return grid_in_memory["grid"]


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
        # Early stopping sees only half 1; the predictions are made for the whole fold
        stopping = validation[validation["half"] == stopping_half]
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
            stopping_loader = batch_loader(table_to_tensors(stopping, variables, scaler, target),
                                           mlp_batch_size, shuffle=False)
            model = FeedforwardTwo(len(variables), settings.get("hidden_size", mlp_hidden_size),
                                   settings.get("dropout", mlp_dropout)).to(device)
            history, best_epoch, minutes = train_network(model, training_loader, stopping_loader,
                                                         settings["learning_rate"], mlp_max_epochs, mlp_patience)
            validation_loader = batch_loader(table_to_tensors(validation, variables, scaler, target),
                                             mlp_batch_size, shuffle=False)
            fold_predictions = predict_probabilities(model, validation_loader, device)

        else:   # a CNN: "cnn" (PatchCNN, rung 3) or "centre" (CentreContextCNN, rung 2)
            grid = predictor_grid(fold)
            patch_size = settings["patch_size"]
            training_loader = batch_loader(PatchDataset(grid, balanced, patch_size, target),
                                           cnn_batch_size, shuffle=True)
            stopping_loader = batch_loader(PatchDataset(grid, stopping, patch_size, target),
                                           4096, shuffle=False)
            # + 1 channel: the valid channel (1 where a cell has data, 0 where not)
            model = cnn_classes[settings["kind"]](len(variables) + 1, patch_size,
                                                  settings.get("hidden_size", cnn_hidden_size),
                                                  settings.get("dropout", cnn_dropout)).to(device)
            history, best_epoch, minutes = train_network(model, training_loader, stopping_loader,
                                                         settings["learning_rate"], cnn_max_epochs, cnn_patience)
            validation_loader = batch_loader(PatchDataset(grid, validation, patch_size, target),
                                             4096, shuffle=False)
            fold_predictions = predict_probabilities(model, validation_loader, device)
            # The loaders' patch datasets point at the grid: let them go, so
            # that when the fold changes only grid_in_memory still holds it
            # and the old grid is freed before the next one is made
            del grid, training_loader, stopping_loader, validation_loader

        # Each prediction with its pixel's half and its distance to the nearest
        # training pixel, joined by cell_id
        fold_predictions = fold_predictions.merge(
            validation[["cell_id", "half"]].join(shared["distance_km"]), on="cell_id")
        fold_predictions["model"], fold_predictions["fold"] = name, fold
        predictions.append(fold_predictions)
        scored = fold_predictions[fold_predictions["half"] == scoring_half]
        chose = fold_predictions[fold_predictions["half"] == stopping_half]
        # roc_auc and average_precision: on half 2, the honest scores. On
        # half 1, the half that chose the epoch, for comparison
        results.append({"model": name, "fold": fold, "best_epoch": best_epoch,
                        "epochs_run": np.nan if history is None else len(history),
                        "minutes": round(minutes, 2),
                        "roc_auc": roc_auc_score(scored["label"], scored["probability"]),
                        "average_precision": average_precision_score(scored["label"], scored["probability"]),
                        "roc_auc_stopping_half": roc_auc_score(chose["label"], chose["probability"])})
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
# The scores below are on half 2 of each validation fold, the half that
# played no part in choosing the epoch, unless a table says otherwise
scored = predictions[predictions["half"] == scoring_half].copy()

# 3a. Each model over the folds: mean and spread of the honest ROC AUC
summary = results.groupby("model").agg(
    folds=("fold", "size"), roc_auc_mean=("roc_auc", "mean"), roc_auc_sd=("roc_auc", "std"),
    average_precision_mean=("average_precision", "mean"),
    best_epoch_median=("best_epoch", "median"), minutes_total=("minutes", "sum")).reindex(model_order)
print(summary.round(3).to_string())

# One row per model in the tables below; models still to run are left out
finished = [name for name in model_order if name in set(results["model"])]

# 3b. Fold by fold: does the ranking hold in every fold, or only on average?
print(results.pivot(index="model", columns="fold", values="roc_auc")
      .reindex(finished).round(3).to_string())

# 3c. How much early stopping flatters: ROC AUC on the half that chose the
# epoch against the half that scored it, mean over folds. The halves are
# different blocks, so they differ even without early stopping: the
# logistic regression, which has no epochs, shows by how much. A network's
# gap beyond the logistic regression's is what early stopping added
halves = results.groupby("model")[["roc_auc_stopping_half", "roc_auc"]].mean().reindex(finished)
halves["gap"] = halves["roc_auc_stopping_half"] - halves["roc_auc"]
halves["gap_beyond_logistic"] = halves["gap"] - halves.loc["logistic", "gap"]
print(halves.round(3).to_string())

# 3d. ROC AUC by distance to the nearest training pixel: scored within each
# fold, then the mean over folds, as in 3a. A curve that falls with
# distance = the model scores better where training pixels are close:
# borrowing from neighbours. Flat = no borrowing.
# Why not all folds' pixels pooled into one score (as this table did until
# the 2026-12-07 audit): each fold is a different model, and their
# probabilities sit a little higher or lower overall. Pooled, a burned pixel
# from one fold is ranked against an unburned pixel from another, which
# costs a model whose folds differ in that way, and bins whose pixels come
# unevenly from the folds most of all.
# A bin whose pixels in a fold are all burned or all unburned has no ROC
# AUC (NaN), and the mean is over the folds that have one
scored["distance_bin"] = pd.cut(scored["distance_km"], distance_bins)
curve_rows = []
for (name, fold, distance_bin), pixels in scored.groupby(["model", "fold", "distance_bin"], observed=True):
    two_classes = pixels["label"].nunique() == 2
    curve_rows.append({"model": name, "fold": fold, "distance_km": str(distance_bin),
                       "pixels": len(pixels),
                       "roc_auc": roc_auc_score(pixels["label"], pixels["probability"]) if two_classes
                       else np.nan})
curve_rows = pd.DataFrame(curve_rows)
bin_order = [str(b) for b in scored["distance_bin"].cat.categories]
curve = (curve_rows.groupby(["model", "distance_km"])["roc_auc"].mean().unstack("distance_km")
         .reindex(index=finished, columns=bin_order))
print(curve.round(3).to_string())
# Pixels per bin in each fold (the same for every model): how evenly the folds fill each bin
print(curve_rows[curve_rows["model"] == "logistic"]
      .pivot(index="fold", columns="distance_km", values="pixels").reindex(columns=bin_order).to_string())

# 3e. The scores if only pixels at least d km from training were scored
# (the cutoff d): mean over folds, and the share of pixels kept
cutoff_rows = []
for d in cutoffs_km:
    kept = scored[scored["distance_km"] >= d]
    for (name, fold), pixels in kept.groupby(["model", "fold"]):
        cutoff_rows.append({"d_km": d, "model": name, "fold": fold,
                            "roc_auc": roc_auc_score(pixels["label"], pixels["probability"])})
by_cutoff = (pd.DataFrame(cutoff_rows).groupby(["model", "d_km"])["roc_auc"].mean()
             .unstack("d_km").reindex(finished))
print(by_cutoff.round(3).to_string())
share_kept = {d: np.mean(scored.drop_duplicates(["fold", "cell_id"])["distance_km"] >= d)
              for d in by_cutoff.columns}
print("share of scored pixels kept:", {d: round(float(share), 3) for d, share in share_kept.items()})

# 3f. Training noise: one setting trained from three seeds, on the same
# folds and pixels. The spread over seeds is how much a score moves by
# chance alone: two settings whose means over the folds differ by less
# than a few times this could swap places with another seed. (Three seeds
# give a rough spread only.)
seed_groups = {base: [base, f"{base}_seed1985", f"{base}_seed1986"] for base in ["mlp", "cnn_p9", "centre_p9"]}
for base, names in seed_groups.items():
    by_seed = (results[results["model"].isin(names)]
               .pivot(index="fold", columns="model", values="roc_auc").reindex(columns=names))
    print(by_seed.round(3).to_string())
    print(base, "| sd over seeds, mean over folds:", round(by_seed.std(axis=1).mean(), 3),
          "| sd of the mean over folds, over seeds:", round(by_seed.mean().std(), 3))

# 3g. How far each training's best epoch sticks out above the epochs just
# before and after it, median over folds (the history's validation scores
# are on half 1, the half that chose the epoch). A spike that stands out
# is partly luck on that half: a noisy curve flatters its model more than
# a smooth one does; 3c measures the same thing on half 2
history = pd.read_csv(history_file).sort_values(["model", "fold", "epoch"])
spike_rows = []
for (name, fold), one_training in history.groupby(["model", "fold"]):
    roc_auc = one_training["validation_roc_auc"].to_numpy()
    best = roc_auc.argmax()                                   # the epoch fit() kept
    around = roc_auc[[i for i in (best - 1, best + 1) if 0 <= i < len(roc_auc)]]
    # A one-epoch training has no epochs around its best: no spike (NaN)
    spike_rows.append({"model": name, "fold": fold,
                       "spike": roc_auc[best] - around.mean() if len(around) else np.nan})
print(pd.DataFrame(spike_rows).groupby("model")["spike"].median().reindex(finished).dropna().round(3).to_string())

# 3h. The distance curves on one plot, saved as distance_curves.png. Each
# network: the mean of its three seeds, with their range as a band. The
# logistic regression (one fit, no seeds) is the dashed reference line.
# Below: the share of scored pixels in each bin, so the eye can weigh the
# bins (the mean score over all pixels is dominated by the far ones)
SURFACE, INK, INK_SECONDARY, FRAME_LINE = "#191919", "#efefef", "#9c9c9c", "#5a5a5a"
networks = {"mlp": ("MLP (own pixel)", "#338ced"),
            "cnn_p9": ("rung 3: window, positions kept", "#e76624"),
            "centre_p9": ("rung 2: window, averaged", "#00a888")}
bin_labels = ["0-1.5", "1.5-3", "3-5", "5-10", "10-25", "25-50", "50-100", ">100"]
positions = np.arange(len(bin_order))
figure, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True, facecolor=SURFACE,
                                     gridspec_kw={"height_ratios": [3, 1]})
for axes in (top, bottom):
    axes.set_facecolor(SURFACE)
    axes.tick_params(colors=INK_SECONDARY, labelsize=9)
    for side in ["top", "right"]:
        axes.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        axes.spines[side].set_color(FRAME_LINE)
    axes.grid(axis="y", color=FRAME_LINE, linewidth=0.5, alpha=0.5)
if "logistic" in curve.index:
    top.plot(positions, curve.loc["logistic"], color=INK_SECONDARY, linestyle="--", linewidth=2,
             label="logistic regression (own pixel, linear)")
for base, (label, colour) in networks.items():
    seeds = [name for name in seed_groups[base] if name in curve.index]
    if not seeds:
        continue
    by_seed = curve.loc[seeds]
    top.fill_between(positions, by_seed.min(), by_seed.max(), color=colour, alpha=0.2, linewidth=0)
    top.plot(positions, by_seed.mean(), color=colour, linewidth=2, marker="o", markersize=6,
             label=f"{label} ({len(seeds)} seeds)")
top.set_ylabel("ROC AUC on half 2\n(mean over the folds)", color=INK, fontsize=10)
top.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper right")
top.set_title("Validation ROC AUC by distance to the nearest training pixel (200 km blocks)",
              color=INK, fontsize=12, loc="left")
pixels_per_bin = (curve_rows[curve_rows["model"] == "logistic"].groupby("distance_km")["pixels"].sum()
                  .reindex(bin_order))
bottom.bar(positions, pixels_per_bin / pixels_per_bin.sum() * 100, color=INK_SECONDARY, width=0.6)
bottom.set_ylabel("% of scored\npixels", color=INK, fontsize=10)
bottom.set_xticks(positions, bin_labels)
bottom.set_xlabel("km to the nearest training pixel", color=INK, fontsize=10)
figure.text(0.01, 0.01, "Networks: line = mean of 3 seeds, band = their range. Scored on half 2 of each "
            "validation fold, the half that did not choose the epoch.", color=INK_SECONDARY, fontsize=8)
figure.tight_layout(rect=(0, 0.03, 1, 1))
figure.savefig(output / "distance_curves.png", dpi=130, facecolor=SURFACE)
