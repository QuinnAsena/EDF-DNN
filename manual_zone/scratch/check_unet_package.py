"""Check: the package's U-Net on the real data, beside the prototype; and three ways to balance it.

Before the long run (NOTES 2026-12-23, "U-Net in the package: plan"): does
the U-Net in src/edf_dnn, trained by run.py's own train_model_on_fold,
land where the prototype did on the same folds (3-start average half-2
ROC AUC 0.783, mean probability about 0.20), at about the same speed? And,
for the balancing question (the user, 2026-12-23), three ways to treat the
1:5 imbalance of burned to unburned pixels, each from the same 3 random
starts on the same folds:

1. none   : every training pixel counts once (the plan's choice, D4).
            run.py's own path, train_model_on_fold
2. weight : every burned pixel's loss counts unburned / burned times
            (about 5; pos_weight), so burned and unburned weigh the same in total
3. mask   : only as many unburned pixels as burned ones carry a label, the
            same ones the MLPs and the CNN keep (downsample); the other
            unburned pixels are left out of the loss, like cells without data.
            The U-Net's version of dropping rows

Repeat 1's four folds only, the prototype's folds (runs/cnn_patch's split):
the test set is never predicted or scored. The prototype's patience (20,
at most 200 epochs) so the two compare; the base setting of the plan
(tile 64, 16 maps, learning rate 1e-3, weight decay 0.01, dropout 0.1).

Run on hansenws2's GPU when nothing else is running (about 30 minutes):
    pixi run -e cuda python manual_zone/scratch/check_unet_package.py
Writes runs/scratch_unet_package/: results.csv (one row per training),
and each training's history and half-1 and half-2 predictions. A training
whose row is saved is skipped, so it resumes after a stop. The summary
prints at the end (or alone: add "summary" to the command).
"""

import sys
import time
from pathlib import Path

import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score
from torch.nn import functional

from edf_dnn.data.splits import downsample
from edf_dnn.train.loop import MaskedBCEWithLogitsLoss, choose_device, fit, predict_probabilities
from edf_dnn.train.metrics import compute_metrics
from edf_dnn.train.run import (fold_split, load_pixel_table, make_loader, new_model, prepare_inputs,
                               read_saved_splits, train_model_on_fold)

RUN_DIR = Path("runs/cnn_patch")                # its split and folds: the pixels every model was trained and scored on
PROTOTYPE = Path("runs/scratch_unet/unet_folds.csv")
OUT_DIR = Path("runs/scratch_unet_package")
REPEAT = 1
SEEDS = [1984, 1985, 1986]
BALANCING = ["none", "weight", "mask"]
SETTING = {"base_maps": 16, "tile_size": 64, "dropout": 0.1, "learning_rate": 1e-3, "weight_decay": 0.01}


class WeightedMaskedLoss(MaskedBCEWithLogitsLoss):
    """MaskedBCEWithLogitsLoss with each burned cell's loss counted pos_weight times (option 2)."""

    def __init__(self, pos_weight):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, logits, labels):
        counted = labels >= 0
        return functional.binary_cross_entropy_with_logits(logits[counted], labels[counted],
                                                           pos_weight=self.pos_weight)


def train_balanced(training, validation, experiment, data, device, grid_pixels, seed, balancing):
    """train_model_on_fold's steps, one at a time, with the labels or the loss balanced (options 2 and 3).

    The scaler and the grid come from all training pixels, as in run.py;
    only what the loss sees changes.
    """
    target = data["target"]
    stopping = validation[validation["half"] == 1]
    scaler, grid = prepare_inputs(training, experiment, data, grid_pixels, device)
    # Option 3: labels only on the downsampled pixels (all burned, as many unburned)
    labelled = downsample(training, target, data["random_seed"]) if balancing == "mask" else training
    training_loader = make_loader(labelled, scaler, grid, SETTING, experiment, data, training=True)
    stopping_loader = make_loader(stopping, scaler, grid, SETTING, experiment, data)
    model, optimizer, loss_function = new_model(SETTING, experiment, data, device, seed)
    if balancing == "weight":
        burned = training[target].sum()
        loss_function = WeightedMaskedLoss(torch.tensor((len(training) - burned) / burned, device=device))
    history, best_epoch = fit(model, training_loader, stopping_loader, loss_function, optimizer, device,
                              experiment["training"]["max_epochs"], experiment["training"]["patience"])
    history = history.rename(columns=lambda name: name.replace("validation_", "stopping_half_"))
    predictions = predict_probabilities(model, make_loader(validation, scaler, grid, SETTING, experiment, data),
                                        device).merge(validation[["cell_id", "half"]], on="cell_id")
    return history, best_epoch, predictions


def summarise():
    """Single starts and 3-start averages per option, beside the prototype's base setting."""
    results = pd.read_csv(OUT_DIR / "results.csv")
    print("\nOne start (mean over 4 folds x 3 starts), half 2:")
    columns = ["validation_roc_auc", "validation_average_precision", "validation_brier_skill_score",
               "validation_log_loss", "validation_mean_probability", "validation_burned_share",
               "best_epoch", "epochs_run", "seconds_per_epoch", "setup_seconds", "minutes"]
    print(results.groupby("balancing")[columns].mean().round(4).T.to_string())

    # The 3 starts' probabilities averaged per pixel, scored on half 2, per fold
    averaged = []
    for (balancing, fold), group in results.groupby(["balancing", "fold"]):
        starts = pd.concat([pd.read_parquet(OUT_DIR / f"{balancing}_fold{fold}_seed{seed}_predictions.parquet")
                            for seed in group["seed"]])
        mean = starts.groupby("cell_id").agg(label=("label", "first"), half=("half", "first"),
                                             probability=("probability", "mean"))
        scored = mean[mean["half"] == 2]
        averaged.append({"balancing": balancing, "fold": fold, "starts": len(group),
                         **compute_metrics(scored["label"], scored["probability"]),
                         "mean_probability": scored["probability"].mean()})
    averaged = pd.DataFrame(averaged)
    print("\nAverage of the 3 starts, half 2, per fold:")
    print(averaged.pivot(index="fold", columns="balancing", values="roc_auc").round(3).to_string())
    print("\nAverage of the 3 starts, mean over folds:")
    print(averaged.groupby("balancing")[["roc_auc", "average_precision", "brier_skill_score", "log_loss",
                                         "mean_probability", "burned_share"]].mean().round(4).to_string())

    # The prototype's base setting on the same folds (its seeds 1984-1986)
    if PROTOTYPE.exists():
        prototype = pd.read_csv(PROTOTYPE)
        base = prototype[prototype["variant"].isin(["base", "seed_1985", "seed_1986"])]
        print(f"\nPrototype, base setting: one start {base['validation_roc_auc'].mean():.3f}, "
              f"mean probability {base['validation_mean_probability'].mean():.3f}, "
              f"{base['seconds_per_epoch'].mean():.2f} s per epoch, {base['minutes'].mean():.2f} min per training")
        prototype_average = []
        for fold in range(1, 5):
            starts = pd.concat([pd.read_parquet(Path("runs/scratch_unet") / f"{name}_fold{fold}_predictions.parquet")
                                for name in ["base", "seed_1985", "seed_1986"]])
            mean = starts.groupby("cell_id").agg(label=("label", "first"), half=("half", "first"),
                                                 probability=("probability", "mean"))
            scored = mean[mean["half"] == 2]
            prototype_average.append(roc_auc_score(scored["label"], scored["probability"]))
        print(f"Prototype, base setting, average of 3 starts: {sum(prototype_average) / 4:.3f} "
              f"(folds: {', '.join(f'{value:.3f}' for value in prototype_average)})")


def main():
    OUT_DIR.mkdir(exist_ok=True)
    with open(RUN_DIR / "config.yaml") as file:
        data = yaml.safe_load(file)["data"]
    # runs/cnn_patch read the local copy (data/model_ds_2010_2024.csv). On
    # 2026-12-23 the colleague renamed the source into Datasets/archive/
    # (model_ds_2010_2024_topo_singlepoint.csv; byte for byte the same as the
    # copy, checked with cmp), so the copy can't be checked against it there:
    # read the copy as the source itself (data_dir = source_dir, source.py)
    data["source_dir"] = data["data_dir"]
    with open("configs/experiments/unet.yaml") as file:
        experiment = yaml.safe_load(file)
    # The prototype's patience, so the two compare (the long run uses the config's 30)
    experiment["training"].update(max_epochs=200, patience=20)
    device = choose_device(experiment["device"])
    torch.set_num_threads(4)                     # leave the CPU to others (the GAMs)
    print("Device:", device, flush=True)

    results_path = OUT_DIR / "results.csv"
    done = pd.read_csv(results_path) if results_path.exists() else pd.DataFrame(columns=["balancing", "fold", "seed"])
    historical_data = load_pixel_table(data)
    pool, test = read_saved_splits(historical_data, RUN_DIR)
    del test                                     # never used: the test set stays untouched
    folds = pd.read_parquet(RUN_DIR / "folds.parquet")
    grid_pixels = historical_data[["cell_id", *data["variables"]]]
    del historical_data

    for fold in range(1, data["n_folds"] + 1):
        training, validation = fold_split(pool, folds, REPEAT, fold, data)
        for balancing in BALANCING:
            for seed in SEEDS:
                if ((done["balancing"] == balancing) & (done["fold"] == fold) & (done["seed"] == seed)).any():
                    continue
                started = time.perf_counter()
                if balancing == "none":
                    # run.py's own path, exactly as the grid search will train
                    model, _, grid, history, best_epoch, predictions = train_model_on_fold(
                        training, validation, SETTING, experiment, data, device, grid_pixels, seed=seed)
                    del model, grid
                else:
                    history, best_epoch, predictions = train_balanced(training, validation, experiment, data,
                                                                      device, grid_pixels, seed, balancing)
                minutes = (time.perf_counter() - started) / 60
                # The setup (scaling the grid, moving it to the GPU), timed on its own
                setup_started = time.perf_counter()
                _, grid = prepare_inputs(training, experiment, data, grid_pixels, device)
                torch.cuda.synchronize() if device.type == "cuda" else None
                setup_seconds = time.perf_counter() - setup_started
                del grid
                torch.cuda.empty_cache() if device.type == "cuda" else None

                scored = predictions[predictions["half"] == 2]
                chose = predictions[predictions["half"] == 1]
                row = {"balancing": balancing, "fold": fold, "seed": seed, "best_epoch": best_epoch,
                       "epochs_run": len(history), "minutes": round(minutes, 2),
                       "seconds_per_epoch": round((minutes * 60 - setup_seconds) / len(history), 2),
                       "setup_seconds": round(setup_seconds, 1),
                       **{f"validation_{name}": value
                          for name, value in compute_metrics(scored["label"], scored["probability"]).items()},
                       "validation_mean_probability": scored["probability"].mean(),
                       "stopping_half_roc_auc": roc_auc_score(chose["label"], chose["probability"])}
                stem = OUT_DIR / f"{balancing}_fold{fold}_seed{seed}"
                history.to_csv(f"{stem}_history.csv", index=False)
                predictions.to_parquet(f"{stem}_predictions.parquet", index=False)
                pd.DataFrame([row]).to_csv(results_path, mode="a", header=not results_path.exists(), index=False)
                print(f"{balancing}, fold {fold}, seed {seed}: best epoch {best_epoch} of {len(history)}, half-2 "
                      f"ROC AUC {row['validation_roc_auc']:.3f}, mean probability "
                      f"{row['validation_mean_probability']:.3f} (burned {row['validation_burned_share']:.3f}), "
                      f"{row['seconds_per_epoch']:.2f} s per epoch, setup {setup_seconds:.0f} s, {minutes:.1f} min",
                      flush=True)
    summarise()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summary":
        summarise()
    else:
        main()
