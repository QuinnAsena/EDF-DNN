"""Five random starts with long patience: does the CNN do better if early stopping waits 100 epochs?

Why: one CNN is a lottery (cnn_random_starts.py: on a fold, half 2's ROC AUC
moves 0.021 with the random start alone, its mean probability 0.12), and it
peaks early, yet on some folds of repeats 2 and 3 more epochs did better than
2. The runs' patience of 10 may give up too soon there. Here every training
waits 100 epochs for a better half-1 score (so at least 101 epochs, at most
the configs' 1000), from 5 starts on all 12 folds: the evidence for the
definitive CNN's recipe (how long to wait, and whether to average starts).

What it does: cnn_patch's chosen setting (6) and, as the yardstick,
FeedforwardTwo's (16), each from 5 seeds (1984-1988) on all 12 folds, with
the same training pixels (downsampling keeps data.yaml's seed).
train_one_fold's recipe, with two changes:
- both halves are scored after every epoch, in one pass over the whole
  validation fold. The runs make one pass over half 1, and every pass draws
  one number from torch's random generator, so seed 1984 follows the runs'
  own path (cnn_random_starts.py, "Check built in");
- early stopping is replayed on the way for patience 10, 30 and 100, by
  fit()'s rule (a strictly better half-1 ROC AUC, or stop after `patience`
  epochs without one); 100 ends the training. One training gives all three.
For each patience, the predictions at its chosen epoch are kept, so the 5
starts can be averaged pixel by pixel (the ensemble) for each patience. Half
2 never chooses anything. The test set is not touched.

Check built in: seed 1984's half-1 ROC AUC, epoch by epoch, should equal
cv_history.csv over the runs' own epochs (exactly for the CNN, which ran on
this GPU; the MLP ran on the laptop CPU, whose arithmetic differs slightly).

Resumable: each training saves its history, predictions and chosen epochs in
trainings/ as it finishes; started again, the script skips the ones done.

Results: runs/scratch_cnn_patience_starts/ (scores.csv, history.csv,
patience_starts.png); the log beside it. One real-data job at a time: it
loads the whole table (~9 GB). A CNN epoch takes about 9 s on hansenws2's GPU
and a training 101-1000 epochs, so about a day in all:
    pixi run -e cuda python manual_zone/scratch/cnn_patience_starts.py > runs/scratch_cnn_patience_starts.log 2>&1

Result (2026-12-22, about 18 h): patience doesn't matter for the CNN (the
average of 5 starts scores 0.790, 0.790 and 0.791 at patience 10, 30 and
100; one start 0.765, 0.762 and 0.762), but averaging does: 0.790 against
FeedforwardTwo's 0.773, higher on 10 of 12 folds. 5 starts at a fixed 2
epochs (cnn_random_starts.py) averaged only 0.774. The check held exactly on
11 of 12 CNN folds (2-4 drifted after its best epoch). NOTES 2026-12-22.
"""

import time

import matplotlib.pyplot as plt
import pandas as pd

import edf_dnn.train.run as run
from edf_dnn.data.source import REPO_ROOT
from edf_dnn.data.splits import downsample
from edf_dnn.train.loop import predict_probabilities, train_one_epoch
from edf_dnn.train.metrics import compute_metrics

SEEDS = [1984, 1985, 1986, 1987, 1988]   # 1984 first: the runs' own start
PATIENCES = [10, 30, 100]                # replayed in one training; the longest one ends it
MAX_EPOCHS = 1000                        # the configs' cap
RUN_NAMES = ["cnn_patch", "mlp_two_layer"]
OUTPUT = REPO_ROOT / "runs" / "scratch_cnn_patience_starts"
TRAININGS = OUTPUT / "trainings"         # one set of files per training, for resuming
TRAININGS.mkdir(parents=True, exist_ok=True)

device = run.choose_device("auto")
print(f"device: {device}", flush=True)

# ---------------------------------------------------------------------------
# 1. Each run's chosen setting, read as train_final_model reads it
# ---------------------------------------------------------------------------
models = {}
for name in RUN_NAMES:
    experiment, data = run.load_configs(REPO_ROOT / "configs" / "experiments" / f"{name}.yaml")
    run_dir = REPO_ROOT / "runs" / name
    # cv_results.csv is sorted best first; sizes back to whole numbers (256.0 -> 256)
    best_row = pd.read_csv(run_dir / "cv_results.csv").iloc[0]
    setting = {key: int(best_row[key]) if key in ("hidden_size", "patch_size") else float(best_row[key])
               for key in run.grid_settings(experiment)[0]}
    models[name] = {"experiment": experiment, "setting": setting, "setting_number": int(best_row["setting"]),
                    # The run's own per-epoch record, for the check
                    "cv_history": pd.read_csv(run_dir / "cv_history.csv")}
    print(f"{name}: setting {models[name]['setting_number']} {setting}", flush=True)

# ---------------------------------------------------------------------------
# 2. The data, split exactly as the runs split it (their saved files)
# ---------------------------------------------------------------------------
started = time.perf_counter()   # like Sys.time() in R
historical_data = run.load_pixel_table(data)
cnn_run_dir = REPO_ROOT / "runs" / "cnn_patch"
pool, _ = run.read_saved_splits(historical_data, cnn_run_dir)   # the test pixels stay unused
folds = pd.read_parquet(cnn_run_dir / "folds.parquet")
# Both runs dealt the same folds; stop if not
assert pd.read_parquet(REPO_ROOT / "runs" / "mlp_two_layer" / "folds.parquet").equals(folds)
# A CNN cuts its patches from a grid of every pixel's predictors (never labels)
grid_pixels = historical_data[["cell_id", *data["variables"]]]
del historical_data
print(f"table read in {(time.perf_counter() - started) / 60:.1f} min", flush=True)


# ---------------------------------------------------------------------------
# 3. One training: both halves scored every epoch, early stopping replayed for each patience
# ---------------------------------------------------------------------------
def train_with_patiences(training_loader, validation_loader, validation, setting, experiment, seed):
    """Train from `seed` until the longest patience runs out (or MAX_EPOCHS).

    Returns
    -------
    history : one row per epoch: training loss, every metric on each half
              (half1_roc_auc, half2_roc_auc, ...) and each half's mean probability
    chosen  : per patience, the epoch early stopping would keep and the
              predictions there (cell_id, label, probability, half)
    """
    # new_model sets torch's seed before building the model, so a copy of data
    # with another seed gives other starting weights, and from them another
    # batch order and other dropout masks
    model, optimizer, loss_function = run.new_model(setting, experiment, {**data, "random_seed": seed}, device)
    chosen = {patience: {"score": -1.0, "epoch": 0, "predictions": None, "stopped": False}
              for patience in PATIENCES}
    rows = []
    for epoch in range(1, MAX_EPOCHS + 1):
        training_loss = train_one_epoch(model, training_loader, loss_function, optimizer, device)
        predictions = predict_probabilities(model, validation_loader, device)
        predictions = predictions.merge(validation[["cell_id", "half"]], on="cell_id")
        row = {"epoch": epoch, "training_loss": training_loss}
        for half, scored in predictions.groupby("half"):
            metrics = compute_metrics(scored["label"], scored["probability"])
            row.update({f"half{half}_{key}": value for key, value in metrics.items()})
            row[f"half{half}_mean_probability"] = scored["probability"].mean()
        rows.append(row)
        # fit()'s rule, once for each patience: keep a strictly better half-1
        # score; give up after `patience` epochs without one
        for patience, state in chosen.items():
            if state["stopped"]:
                continue
            if row["half1_roc_auc"] > state["score"]:
                state.update(score=row["half1_roc_auc"], epoch=epoch, predictions=predictions)
            elif epoch - state["epoch"] >= patience:
                state["stopped"] = True
        if chosen[max(PATIENCES)]["stopped"]:
            break
    return pd.DataFrame(rows), chosen


def training_files(name, repeat, fold, seed):
    """The files one training leaves in trainings/; the chosen-epochs file is written last, so it marks a finished one."""
    stem = TRAININGS / f"{name}_repeat{repeat}_fold{fold}_seed{seed}"
    return {"history": stem.with_name(stem.name + "_history.csv"),
            "predictions": stem.with_name(stem.name + "_predictions.parquet"),
            "chosen": stem.with_name(stem.name + "_chosen.csv")}


def score_fold(name, repeat, fold):
    """Half-2 scores of one model on one fold: each start at each patience's epoch, and the starts averaged."""
    rows, probabilities = [], []
    for seed in SEEDS:
        files = training_files(name, repeat, fold, seed)
        history = pd.read_csv(files["history"]).set_index("epoch")
        chosen = pd.read_csv(files["chosen"])
        for patience, epoch in zip(chosen["patience"], chosen["epoch"]):
            at = history.loc[epoch]
            rows.append({"model": name, "repeat": repeat, "fold": fold, "seed": str(seed), "patience": patience,
                         "epoch": epoch, "epochs_run": len(history),
                         "half2_roc_auc": at["half2_roc_auc"],
                         "half2_average_precision": at["half2_average_precision"],
                         "half2_mean_probability": at["half2_mean_probability"],
                         "half1_roc_auc": at["half1_roc_auc"]})
        probabilities.append(pd.read_parquet(files["predictions"]))
    # The ensemble: each pixel's probability averaged over the starts, for each
    # patience (matched by cell_id, like dplyr::group_by(cell_id) |> summarise(mean))
    stacked = pd.concat(probabilities)
    averaged = stacked.groupby(["cell_id", "label", "half"], as_index=False).mean()
    scored = averaged[averaged["half"] == run.SCORING_HALF]
    for patience in PATIENCES:
        column = f"probability_patience{patience}"
        metrics = compute_metrics(scored["label"], scored[column])
        rows.append({"model": name, "repeat": repeat, "fold": fold, "seed": "ensemble", "patience": patience,
                     "half2_roc_auc": metrics["roc_auc"], "half2_average_precision": metrics["average_precision"],
                     "half2_mean_probability": scored[column].mean()})
    return rows


# ---------------------------------------------------------------------------
# 4. Every fold, every model, every start
# ---------------------------------------------------------------------------
scores = []
for repeat in sorted(folds["repeat"].unique()):
    for fold in range(1, data["n_folds"] + 1):
        training, validation = run.fold_split(pool, folds, repeat, fold, data)
        for name, model_spec in models.items():
            experiment, setting = model_spec["experiment"], model_spec["setting"]
            to_train = [seed for seed in SEEDS if not training_files(name, repeat, fold, seed)["chosen"].exists()]
            if to_train:
                # The fold's inputs once, shared by the starts: the scaler (and a
                # CNN's grid) from the training pixels, the same 1:1 pixels
                scaler, grid = run.prepare_inputs(training, experiment, data, grid_pixels)
                balanced = downsample(training, data["target"], data["random_seed"])
                training_loader = run.make_loader(balanced, scaler, grid, setting, experiment, data, training=True)
                validation_loader = run.make_loader(validation, scaler, grid, setting, experiment, data)

            for seed in to_train:
                started = time.perf_counter()
                history, chosen = train_with_patiences(training_loader, validation_loader, validation,
                                                       setting, experiment, seed)
                minutes = (time.perf_counter() - started) / 60
                files = training_files(name, repeat, fold, seed)
                history.to_csv(files["history"], index=False)
                # One table: each pixel's probability at each patience's chosen epoch
                kept = chosen[PATIENCES[0]]["predictions"][["cell_id", "label", "half"]]
                for patience, state in chosen.items():
                    kept = kept.merge(state["predictions"][["cell_id", "probability"]]
                                      .rename(columns={"probability": f"probability_patience{patience}"}),
                                      on="cell_id")
                kept.to_parquet(files["predictions"], index=False)
                pd.DataFrame({"patience": PATIENCES,
                              "epoch": [chosen[patience]["epoch"] for patience in PATIENCES]}
                             ).to_csv(files["chosen"], index=False)

                # The check: seed 1984 against the run's own training, epoch by epoch
                check = ""
                if seed == SEEDS[0]:
                    saved = model_spec["cv_history"]
                    earlier = saved[(saved["setting"] == model_spec["setting_number"])
                                    & (saved["repeat"] == repeat) & (saved["fold"] == fold)
                                    & (saved["epoch"] <= len(history))]
                    ours = history.set_index("epoch").loc[earlier["epoch"], "half1_roc_auc"].to_numpy()
                    difference = abs(ours - earlier["stopping_half_roc_auc"].to_numpy()).max()
                    check = f"; check: half 1 over the run's {len(earlier)} epochs within {difference:.4f}"
                at_epochs = history.set_index("epoch").loc[[chosen[patience]["epoch"] for patience in PATIENCES],
                                                           "half2_roc_auc"]
                print(f"repeat {repeat}, fold {fold}, {name}, seed {seed}: {len(history)} epochs in {minutes:.1f} min; "
                      f"patience {'/'.join(map(str, PATIENCES))} keep epochs "
                      f"{'/'.join(str(chosen[patience]['epoch']) for patience in PATIENCES)}, half 2 there "
                      f"{'/'.join(f'{value:.3f}' for value in at_epochs)}{check}", flush=True)

            if to_train:
                # The CNN's loaders each hold a padded copy of the grid (~2 GB): free them
                del training_loader, validation_loader
            fold_scores = score_fold(name, repeat, fold)
            ensembles = [row for row in fold_scores if row["seed"] == "ensemble"]
            print(f"repeat {repeat}, fold {fold}, {name}: ensemble of {len(SEEDS)} starts, half 2 at patience "
                  f"{'/'.join(map(str, PATIENCES))}: {'/'.join(f'{row['half2_roc_auc']:.3f}' for row in ensembles)}",
                  flush=True)
            scores.extend(fold_scores)
            # Save after every fold, so a look while it runs sees what's done
            pd.DataFrame(scores).to_csv(OUTPUT / "scores.csv", index=False)

scores = pd.DataFrame(scores)
# Every epoch of every training in one table, for the figures and later questions
pd.concat([pd.read_csv(training_files(name, repeat, fold, seed)["history"]).assign(
               model=name, repeat=repeat, fold=fold, seed=seed)
           for name, repeat, fold, seed in scores.loc[scores["seed"] != "ensemble",
                                                      ["model", "repeat", "fold", "seed"]]
           .drop_duplicates().itertuples(index=False)]).to_csv(OUTPUT / "history.csv", index=False)

# ---------------------------------------------------------------------------
# 5. Summary: for each patience, one start against the average of the starts
# ---------------------------------------------------------------------------
singles = scores[scores["seed"] != "ensemble"]
ensembles = scores[scores["seed"] == "ensemble"]
per_fold = singles.groupby(["model", "patience", "repeat", "fold"]).agg(
    sd=("half2_roc_auc", "std"), mean_single=("half2_roc_auc", "mean"),
    mean_probability_sd=("half2_mean_probability", "std"))
per_fold["ensemble"] = ensembles.set_index(["model", "patience", "repeat", "fold"])["half2_roc_auc"]
summary = per_fold.groupby(["model", "patience"]).agg(
    one_start=("mean_single", "mean"), sd_from_the_start=("sd", "mean"), ensemble=("ensemble", "mean"),
    mean_probability_sd=("mean_probability_sd", "mean"))
summary["median_epoch_kept"] = singles.groupby(["model", "patience"])["epoch"].median()
summary["mean_epochs_run"] = singles.groupby(["model", "patience"])["epochs_run"].mean()
summary["longest_run"] = singles.groupby(["model", "patience"])["epochs_run"].max()
summary.round(3).to_csv(OUTPUT / "summary.csv")
print("\nHalf-2 ROC AUC over the 12 folds, by patience (one start: the mean of the 5; ensemble: their average):")
print(summary.round(3).to_string())

# ---------------------------------------------------------------------------
# 6. The figure: at patience 100, each fold's starts and their ensemble; the epochs kept
# ---------------------------------------------------------------------------
longest = max(PATIENCES)
figure, axes = plt.subplots(2, len(models), figsize=(12, 7.5), sharex=True, sharey="row")
for column, name in enumerate(models):
    one = scores[(scores["model"] == name)]
    for position, ((repeat, fold), by_fold) in enumerate(one.groupby(["repeat", "fold"])):
        starts = by_fold[(by_fold["seed"] != "ensemble") & (by_fold["patience"] == longest)]
        averaged = by_fold[by_fold["seed"] == "ensemble"].set_index("patience")["half2_roc_auc"]
        first = position == 0   # label each kind of point once, for the legend
        axes[0, column].plot([position] * len(starts), starts["half2_roc_auc"], "o", color="tab:orange",
                             alpha=0.6, markersize=5, label=f"one start, patience {longest}" if first else None)
        axes[0, column].plot(position, averaged[longest], "*", color="black", markersize=11,
                             label=f"average of the starts, patience {longest}" if first else None)
        axes[0, column].plot(position, averaged[min(PATIENCES)], "x", color="tab:blue", markersize=8,
                             label=f"average of the starts, patience {min(PATIENCES)}" if first else None)
        axes[1, column].plot([position] * len(starts), starts["epoch"], "o", color="tab:orange", alpha=0.6,
                             markersize=5)
    labels = [f"{repeat}-{fold}" for repeat, fold in one[["repeat", "fold"]].drop_duplicates().itertuples(index=False)]
    axes[1, column].set_xticks(range(len(labels)), labels)
    axes[0, column].set_title(f"{name}, setting {models[name]['setting_number']}")
    axes[1, column].set_xlabel("repeat-fold")
    axes[1, column].set_yscale("log")   # kept epochs run from 1 to hundreds
    for axis in axes[:, column]:
        axis.grid(alpha=0.3)
axes[0, 0].set_ylabel("ROC AUC, half 2")
axes[1, 0].set_ylabel(f"epoch kept (patience {longest})")
axes[0, 0].legend(frameon=False, fontsize=8)
figure.suptitle(f"{len(SEEDS)} random starts on every fold, early stopping on half 1")
figure.tight_layout()
figure.savefig(OUTPUT / "patience_starts.png", dpi=150)
print(f"\nsaved {OUTPUT / 'patience_starts.png'}")
