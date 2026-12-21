"""How much does one CNN depend on its random start? Five starts on every cross-validation fold.

Why: cnn_patch scores 0.773 in cross-validation (half 2) but 0.700 on the
test set. Its short final training is not the reason (cnn_settling.py: on
half 2, epoch 2 is its best epoch), but its scores jump from epoch to epoch
and it overfits after epoch 2. Two explanations are left: one final model is
a noisy draw, and 0.700 a bad one; or the test blocks are a hard place for
the CNN. If the score moves a lot with the random start alone, a bad draw is
plausible, and averaging several starts (an ensemble) is the remedy.

What it does: cnn_patch's chosen setting (6) at a fixed 2 epochs, the final
fit's recipe, and FeedforwardTwo's (16) at its 14, as the yardstick; each
from 5 random starts on all 12 folds (3 repeats x 4), through run.py's own
functions. Only the start changes (the starting weights, then the batch
order and dropout that follow from the seed); the training pixels stay the
same (downsampling keeps data.yaml's seed). Scored on half 2, as the runs
report; nothing here chooses an epoch, so half 1 would be as honest. The
ensemble: the 5 starts' probabilities averaged pixel by pixel. The test set
is not touched.

Check built in, and why it fails: seed 1984 is the runs' own, so its half-1
ROC AUC at the last epoch was meant to match cv_history.csv. It doesn't
(repeat 1, fold 1: 0.656 against 0.686), and shouldn't: the runs score half 1
after every epoch, and any pass over a DataLoader, even unshuffled, draws a
number from torch's global random generator, which batch_loader's
RandomSampler also draws its order from. So from epoch 2 on, the batches
come in another order. Confirmed on that fold: with a validation pass
between the epochs, seed 1984 gives the run's 0.6861 exactly. This script,
like the final fit, does not score between epochs.

Result (2026-12-21, NOTES "The CNN's test drop; the CNN doesn't settle"):
one CNN is a lottery. On a fold, its half-2 ROC AUC moves by 0.021 (sd) from
the start alone (FeedforwardTwo 0.006), up to 0.613-0.742 on one fold, and
its mean probability by 0.12 (FeedforwardTwo 0.016). Averaging the 5 starts
lifts it from 0.757 to 0.774, level with FeedforwardTwo (0.768 to 0.771).
On three folds where early stopping ran 4-7 epochs, the runs' own training
beat all five 2-epoch starts: some places may need more than 2 epochs.

Results: runs/scratch_cnn_random_starts/ (scores.csv, random_starts.png);
the log beside it. One real-data job at a time: it loads the whole table
(~9 GB). About 25 minutes on hansenws2's GPU:
    pixi run -e cuda python manual_zone/scratch/cnn_random_starts.py > runs/scratch_cnn_random_starts.log 2>&1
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
RUN_NAMES = ["cnn_patch", "mlp_two_layer"]
OUTPUT = REPO_ROOT / "runs" / "scratch_cnn_random_starts"
OUTPUT.mkdir(parents=True, exist_ok=True)

device = run.choose_device("auto")
print(f"device: {device}", flush=True)

# ---------------------------------------------------------------------------
# 1. Each run's chosen setting and its final model's epochs, as train_final_model reads them
# ---------------------------------------------------------------------------
models = {}
for name in RUN_NAMES:
    experiment, data = run.load_configs(REPO_ROOT / "configs" / "experiments" / f"{name}.yaml")
    run_dir = REPO_ROOT / "runs" / name
    best_row = pd.read_csv(run_dir / "cv_results.csv").iloc[0]   # sorted best first
    setting = {key: int(best_row[key]) if key in ("hidden_size", "patch_size") else float(best_row[key])
               for key in run.grid_settings(experiment)[0]}
    models[name] = {"experiment": experiment, "setting": setting, "setting_number": int(best_row["setting"]),
                    "epochs": int(pd.read_csv(run_dir / "test_results.csv")["epochs"].iloc[0]),
                    "cv_history": pd.read_csv(run_dir / "cv_history.csv")}
    print(f"{name}: setting {models[name]['setting_number']} {setting}, {models[name]['epochs']} epochs",
          flush=True)

# ---------------------------------------------------------------------------
# 2. The data, split exactly as the runs split it (their saved files)
# ---------------------------------------------------------------------------
started = time.perf_counter()
historical_data = run.load_pixel_table(data)
cnn_run_dir = REPO_ROOT / "runs" / "cnn_patch"
pool, _ = run.read_saved_splits(historical_data, cnn_run_dir)   # the test pixels stay unused
folds = pd.read_parquet(cnn_run_dir / "folds.parquet")
assert pd.read_parquet(REPO_ROOT / "runs" / "mlp_two_layer" / "folds.parquet").equals(folds)
grid_pixels = historical_data[["cell_id", *data["variables"]]]   # for the CNN's patches (never labels)
del historical_data
print(f"table read in {(time.perf_counter() - started) / 60:.1f} min", flush=True)

# ---------------------------------------------------------------------------
# 3. Every fold: each model from each seed, then the seeds' average (the ensemble)
# ---------------------------------------------------------------------------
rows = []
for repeat in sorted(folds["repeat"].unique()):
    for fold in range(1, data["n_folds"] + 1):
        training, validation = run.fold_split(pool, folds, repeat, fold, data)
        for name, model_spec in models.items():
            experiment, setting = model_spec["experiment"], model_spec["setting"]
            started = time.perf_counter()
            # The fold's inputs once, shared by the 5 starts: the scaler (and a
            # CNN's grid) from the training pixels, the same 1:1 pixels (data.yaml's seed)
            scaler, grid = run.prepare_inputs(training, experiment, data, grid_pixels)
            balanced = downsample(training, data["target"], data["random_seed"])
            training_loader = run.make_loader(balanced, scaler, grid, setting, experiment, data, training=True)
            validation_loader = run.make_loader(validation, scaler, grid, setting, experiment, data)

            seed_predictions = []
            for seed in SEEDS:
                # new_model sets torch's seed before building the model, so a
                # copy of data with another seed gives other starting weights,
                # and from them another batch order and other dropout masks
                model, optimizer, loss_function = run.new_model(setting, experiment,
                                                                {**data, "random_seed": seed}, device)
                for epoch in range(model_spec["epochs"]):
                    train_one_epoch(model, training_loader, loss_function, optimizer, device)
                predictions = predict_probabilities(model, validation_loader, device)
                predictions = predictions.merge(validation[["cell_id", "half"]], on="cell_id")
                seed_predictions.append(predictions.assign(seed=seed))

            # The ensemble: each pixel's probability averaged over the 5 starts
            # (matched by cell_id, like dplyr::group_by(cell_id) |> summarise(mean))
            stacked = pd.concat(seed_predictions)
            ensemble = (stacked.groupby(["cell_id", "label", "half"], as_index=False)["probability"].mean()
                        .assign(seed="ensemble"))
            for predictions in [*seed_predictions, ensemble]:
                scored = predictions[predictions["half"] == run.SCORING_HALF]
                metrics = compute_metrics(scored["label"], scored["probability"])
                chose = predictions[predictions["half"] == run.STOPPING_HALF]
                rows.append({"model": name, "repeat": int(repeat), "fold": fold,
                             "seed": str(predictions["seed"].iloc[0]),
                             "half2_roc_auc": metrics["roc_auc"],
                             "half2_average_precision": metrics["average_precision"],
                             "half2_mean_probability": scored["probability"].mean(),
                             "half2_burned_share": metrics["burned_share"],
                             "half1_roc_auc": compute_metrics(chose["label"], chose["probability"])["roc_auc"]})
            # The CNN's loaders each hold a padded copy of the grid (~2 GB): free them
            del training_loader, validation_loader

            # The check: seed 1984 at the last epoch against the run's own record
            saved = model_spec["cv_history"]
            original = saved[(saved["setting"] == model_spec["setting_number"]) & (saved["repeat"] == repeat)
                             & (saved["fold"] == fold) & (saved["epoch"] == model_spec["epochs"])]
            this_fold = pd.DataFrame(rows).query("model == @name and repeat == @repeat and fold == @fold")
            ours = this_fold.loc[this_fold["seed"] == "1984", "half1_roc_auc"].iloc[0]
            check = (f"check: half 1 at epoch {model_spec['epochs']} {ours:.4f}, run {original['stopping_half_roc_auc'].iloc[0]:.4f}"
                     if len(original) else "check: the run stopped before that epoch")
            singles = this_fold[this_fold["seed"] != "ensemble"]["half2_roc_auc"]
            print(f"repeat {repeat}, fold {fold}, {name}: half 2 from {singles.min():.3f} to {singles.max():.3f} "
                  f"over {len(SEEDS)} starts, ensemble {this_fold['half2_roc_auc'].iloc[-1]:.3f}; {check}; "
                  f"{(time.perf_counter() - started) / 60:.1f} min", flush=True)
            # Save after every fold, so a crash keeps what's done
            pd.DataFrame(rows).to_csv(OUTPUT / "scores.csv", index=False)

scores = pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# 4. Summary: how far the start moves a fold's score, and what averaging the starts gives
# ---------------------------------------------------------------------------
singles = scores[scores["seed"] != "ensemble"]
ensembles = scores[scores["seed"] == "ensemble"]
per_fold = singles.groupby(["model", "repeat", "fold"]).agg(
    lowest=("half2_roc_auc", "min"), highest=("half2_roc_auc", "max"), sd=("half2_roc_auc", "std"),
    mean_single=("half2_roc_auc", "mean"), mean_probability_sd=("half2_mean_probability", "std"))
per_fold["range"] = per_fold["highest"] - per_fold["lowest"]
per_fold["ensemble"] = ensembles.set_index(["model", "repeat", "fold"])["half2_roc_auc"]
print("\nHalf-2 ROC AUC per fold over the starts, and the ensemble:")
print(per_fold.round(3).to_string())
print("\nOver the 12 folds:")
print(per_fold.groupby("model").agg(
    sd_from_the_start=("sd", "mean"), widest_range=("range", "max"), mean_single=("mean_single", "mean"),
    mean_ensemble=("ensemble", "mean"), mean_probability_sd=("mean_probability_sd", "mean")).round(3).to_string())

# ---------------------------------------------------------------------------
# 5. The figure: each fold's 5 starts and their ensemble, one panel per model
# ---------------------------------------------------------------------------
figure, axes = plt.subplots(1, len(models), figsize=(12, 4.2), sharey=True)
for axis, name in zip(axes, models):
    one = scores[scores["model"] == name]
    labels = [f"{repeat}-{fold}" for repeat, fold in one[["repeat", "fold"]].drop_duplicates().itertuples(index=False)]
    for position, ((repeat, fold), by_fold) in enumerate(one.groupby(["repeat", "fold"])):
        starts = by_fold[by_fold["seed"] != "ensemble"]
        axis.plot([position] * len(starts), starts["half2_roc_auc"], "o", color="tab:orange", alpha=0.6,
                  markersize=5, label="one start" if position == 0 else None)
        axis.plot(position, by_fold.loc[by_fold["seed"] == "ensemble", "half2_roc_auc"], "*", color="black",
                  markersize=11, label=f"average of the {len(SEEDS)} starts" if position == 0 else None)
    axis.set_xticks(range(len(labels)), labels)
    axis.set(title=f"{name}, setting {models[name]['setting_number']}, {models[name]['epochs']} epochs",
             xlabel="repeat-fold")
    axis.grid(alpha=0.3)
axes[0].set_ylabel("ROC AUC, half 2")
axes[0].legend(frameon=False)
figure.tight_layout()
figure.savefig(OUTPUT / "random_starts.png", dpi=150)
print(f"\nsaved {OUTPUT / 'random_starts.png'}")
