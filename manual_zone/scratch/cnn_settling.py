"""Does the CNN settle if it trains on? A long run without early stopping, on cross-validation folds.

Why: cnn_patch's half-1 ROC AUC jumps about from one epoch to the next (0.025
on average; FeedforwardTwo 0.005). Does Adam settle if training goes on, and
after how many epochs? And does the final model, trained a fixed 2 epochs,
miss what early stopping found in each fold?

Result (2026-12-21, NOTES "The CNN's test drop; the CNN doesn't settle"):
the CNN does not settle. Half 2's ROC AUC peaks at epoch 2 (mean 0.787),
then falls as the CNN overfits (0.732 at epoch 20), and keeps jumping about
0.016 per epoch to the end. On half 2, epoch 2 beats early stopping's epoch
on all four folds of repeat 1; on some folds of repeats 2 and 3 more epochs
did better (cnn_random_starts.py), so 2 epochs may not suit every place.
FeedforwardTwo climbs for 20-40 epochs, then holds steady.

What it does: cnn_patch's chosen setting (6) and, as the yardstick,
mlp_two_layer's (16), each trained for N_EPOCHS with no early stopping on
repeat 1's four folds, through run.py's own functions (train_one_fold's
recipe, minus the stopping). After every epoch both halves of the
validation fold are scored, so no half chooses anything: half 2 is as
honest as half 1. The test set is not touched.

Check built in: the first epochs repeat the runs' own trainings (same seed,
same pixels), so half 1's ROC AUC should match cv_history.csv for as many
epochs as each run trained (to the last digits: the GPU's arithmetic is not
exactly the laptop CPU's, where the MLP ran).

Results: runs/scratch_cnn_settling/ (history.csv, summary.csv, settling.png);
the log beside it. One real-data job at a time: it loads the whole table
(~9 GB). About an hour on hansenws2's GPU (the CNN ~10-15 min per fold):
    pixi run -e cuda python manual_zone/scratch/cnn_settling.py > runs/scratch_cnn_settling.log 2>&1
"""

import time

import matplotlib.pyplot as plt
import pandas as pd

import edf_dnn.train.run as run
from edf_dnn.data.source import REPO_ROOT, historical_table_path
from edf_dnn.data.splits import downsample
from edf_dnn.train.loop import predict_probabilities, train_one_epoch
from edf_dnn.train.metrics import compute_metrics

N_EPOCHS = 100      # far past the CNN's best epochs (1-16), past FeedforwardTwo's in repeat 1 (19-74)
REPEAT = 1          # repeat 1: the plain blocked split, four folds
LAST_EPOCHS = 20    # "settled" = the spread over the last 20 epochs
RUN_NAMES = ["cnn_patch", "mlp_two_layer"]
OUTPUT = REPO_ROOT / "runs" / "scratch_cnn_settling"
OUTPUT.mkdir(parents=True, exist_ok=True)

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
    models[name] = {
        "experiment": experiment,
        "setting": setting,
        "setting_number": int(best_row["setting"]),
        # How long its final model trained: the median best epoch
        "final_epochs": int(pd.read_csv(run_dir / "test_results.csv")["epochs"].iloc[0]),
        # The run's own per-epoch record, for the check in section 3
        "cv_history": pd.read_csv(run_dir / "cv_history.csv"),
    }
    print(f"{name}: setting {models[name]['setting_number']} {setting}, final model "
          f"{models[name]['final_epochs']} epochs", flush=True)

# ---------------------------------------------------------------------------
# 2. The data, split exactly as the runs split it (their saved files)
# ---------------------------------------------------------------------------
started = time.perf_counter()   # like Sys.time() in R
historical_data = run.load_pixel_table(data)
print(f"table read in {(time.perf_counter() - started) / 60:.1f} min from {historical_table_path(data)}",
      flush=True)
cnn_run_dir = REPO_ROOT / "runs" / "cnn_patch"
pool, _ = run.read_saved_splits(historical_data, cnn_run_dir)   # the test pixels stay unused
folds = pd.read_parquet(cnn_run_dir / "folds.parquet")
# Both runs dealt the same folds (the report's split check says so too); stop if not
assert pd.read_parquet(REPO_ROOT / "runs" / "mlp_two_layer" / "folds.parquet").equals(folds)
# A CNN cuts its patches from a grid of every pixel's predictors (never labels)
grid_pixels = historical_data[["cell_id", *data["variables"]]]
del historical_data

# ---------------------------------------------------------------------------
# 3. Train each model for N_EPOCHS on each fold, scoring both halves every epoch
# ---------------------------------------------------------------------------
rows = []
for fold in range(1, data["n_folds"] + 1):
    training, validation = run.fold_split(pool, folds, REPEAT, fold, data)
    for name, model_spec in models.items():
        experiment, setting = model_spec["experiment"], model_spec["setting"]
        # train_one_fold's recipe: the scaler (and a CNN's grid) from the
        # training pixels, 1:1 downsampling, a fresh model from the fixed seed
        scaler, grid = run.prepare_inputs(training, experiment, data, grid_pixels)
        balanced = downsample(training, data["target"], data["random_seed"])
        training_loader = run.make_loader(balanced, scaler, grid, setting, experiment, data, training=True)
        # The whole validation fold, both halves; told apart by cell_id after predicting
        validation_loader = run.make_loader(validation, scaler, grid, setting, experiment, data)
        model, optimizer, loss_function = run.new_model(setting, experiment, data, device)

        started = time.perf_counter()
        for epoch in range(1, N_EPOCHS + 1):
            training_loss = train_one_epoch(model, training_loader, loss_function, optimizer, device)
            predictions = predict_probabilities(model, validation_loader, device)
            predictions = predictions.merge(validation[["cell_id", "half"]], on="cell_id")
            row = {"model": name, "fold": fold, "epoch": epoch, "training_loss": training_loss}
            # Every metric on each half, named half1_roc_auc, half2_roc_auc, ...;
            # plus the mean probability, which shows the level the ranking metrics can't
            for half, scored in predictions.groupby("half"):
                metrics = compute_metrics(scored["label"], scored["probability"])
                row.update({f"half{half}_{key}": value for key, value in metrics.items()})
                row[f"half{half}_mean_probability"] = scored["probability"].mean()
            rows.append(row)
        minutes = (time.perf_counter() - started) / 60
        # The CNN's loaders each hold a padded copy of the grid (~2 GB): free them
        del training_loader, validation_loader

        # The check: the run's own trainings of this setting and fold, epoch by epoch
        saved = model_spec["cv_history"]
        # (up to N_EPOCHS: one FeedforwardTwo training ran 104)
        earlier = saved[(saved["setting"] == model_spec["setting_number"]) & (saved["repeat"] == REPEAT)
                        & (saved["fold"] == fold) & (saved["epoch"] <= N_EPOCHS)]
        ours = pd.DataFrame(rows).query("model == @name and fold == @fold").set_index("epoch")
        difference = (ours.loc[earlier["epoch"], "half1_roc_auc"].to_numpy()
                      - earlier["stopping_half_roc_auc"].to_numpy())
        print(f"fold {fold}, {name}: {N_EPOCHS} epochs in {minutes:.1f} min; half-1 ROC AUC over the run's "
              f"{len(earlier)} epochs differs from cv_history.csv by at most {abs(difference).max():.4f}",
              flush=True)
        # Save after every training, so a crash keeps what's done
        pd.DataFrame(rows).to_csv(OUTPUT / "history.csv", index=False)

history = pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. What early stopping would have picked, against a fixed epoch and the last epochs
# ---------------------------------------------------------------------------
def early_stopping_epoch(half1_roc_auc, patience):
    """The epoch fit() keeps: the best half-1 ROC AUC, stopping after `patience` epochs without a better one."""
    best_value, best_epoch = -1.0, 0
    for epoch, value in enumerate(half1_roc_auc, start=1):
        if value > best_value:
            best_value, best_epoch = value, epoch
        elif epoch - best_epoch >= patience:
            break
    return best_epoch


summary = []
for (name, fold), one in history.groupby(["model", "fold"]):
    one = one.set_index("epoch")
    chosen = early_stopping_epoch(one["half1_roc_auc"], models[name]["experiment"]["training"]["patience"])
    last = one.loc[N_EPOCHS - LAST_EPOCHS + 1:]
    summary.append({
        "model": name, "fold": fold,
        "early stopping epoch": chosen,
        "half 2 at that epoch": one.loc[chosen, "half2_roc_auc"],
        f"half 2 at epoch {models[name]['final_epochs']} (the final fit's)":
            one.loc[models[name]["final_epochs"], "half2_roc_auc"],
        "best half 2, any epoch": one["half2_roc_auc"].max(),
        f"half 2, last {LAST_EPOCHS} epochs: mean": last["half2_roc_auc"].mean(),
        f"half 2, last {LAST_EPOCHS} epochs: SD": last["half2_roc_auc"].std(),
        f"mean probability, last {LAST_EPOCHS}: SD": last["half2_mean_probability"].std(),
    })
summary = pd.DataFrame(summary)
summary.to_csv(OUTPUT / "summary.csv", index=False)
print("\nHalf-2 ROC AUC by fold (half 2 never chose anything):")
print(summary.round(3).to_string(index=False))

# ---------------------------------------------------------------------------
# 5. The figure: training loss, half-2 ROC AUC and mean probability, epoch by epoch
# ---------------------------------------------------------------------------
rows_shown = [("training_loss", "training loss (1:1 pixels)"),
              ("half2_roc_auc", "ROC AUC, half 2"),
              ("half2_mean_probability", "mean probability, half 2")]
# One column per model, the same y-axis along each row, so the two compare directly
figure, axes = plt.subplots(len(rows_shown), len(models), figsize=(11, 9), sharex=True, sharey="row")
for column, name in enumerate(models):
    one = history[history["model"] == name]
    for fold, by_fold in one.groupby("fold"):
        for row, (variable, label) in enumerate(rows_shown):
            axes[row, column].plot(by_fold["epoch"], by_fold[variable], linewidth=1, label=f"fold {fold}")
            axes[row, 0].set_ylabel(label)
    # The burned share: where the mean probability of a calibrated model would sit
    axes[2, column].axhline(one["half2_burned_share"].mean(), color="grey", linestyle="--", linewidth=1)
    axes[0, column].set_title(f"{name}, setting {models[name]['setting_number']}")
    axes[-1, column].set_xlabel("epoch")
axes[0, 0].legend(frameon=False)
figure.suptitle(f"{N_EPOCHS} epochs without early stopping, repeat {REPEAT}'s folds "
                f"(dashed: the burned share)")
figure.tight_layout()
figure.savefig(OUTPUT / "settling.png", dpi=150)
print(f"\nsaved {OUTPUT / 'settling.png'}")
