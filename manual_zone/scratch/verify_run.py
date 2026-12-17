"""Do a run folder's files agree with each other and with the data? Checks on runs/dev_quick/.

Nothing is retrained here: every check recomputes a saved number from other
saved numbers, or from the pixel table, and compares.

1. The run folder: what produced it, then read its files back in
2. Pixels: each prediction sits in its own fold; no test pixels; every pool pixel once per repeat
3. Blocks: whole blocks in the test set, folds and halves; the repeats differ
4. Labels: the saved labels match burned01 in the data, joined by cell_id
5. Metrics: recomputed from the saved predictions (half 2; half 1 for the stopping score), they equal cv_folds.csv
6. Summary: cv_results.csv equals the fold results averaged by setting
7. History: cv_history.csv agrees with cv_folds.csv about each fold's best epoch
8. Distances: folds.parquet and test_predictions.parquet against a slow recount
9. The final model (step c): its test predictions and test metrics

Set run_dir to any finished run (e.g. runs/mlp_two_layer) to check it the same way.

Run it line by line with Shift+Enter (console starts in the repo root), or all
at once (about two minutes: it reads the real table) with:  pixi run python manual_zone/scratch/verify_run.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from edf_dnn.data.source import describe_file, historical_table_path, load_data_config
from edf_dnn.train.metrics import compute_metrics
from edf_dnn.train.run import load_pixel_table

run_dir = Path("runs/dev_quick")

# ---------------------------------------------------------------------------
# 1. The run folder: what produced it, then read its files back in
# ---------------------------------------------------------------------------
saved_config = yaml.safe_load(open(run_dir / "config.yaml"))
experiment, data = saved_config["experiment"], saved_config["data"]
# True while the config files are unchanged since the run
print(experiment == yaml.safe_load(open(f"configs/experiments/{experiment['name']}.yaml")))
print(data == load_data_config())                       # True while configs/data.yaml is unchanged
print((run_dir / "git_commit.txt").read_text())          # the commit, and whether files had changed
# Which version of the historical table the run read, and the version there now:
# the same size and modified time while the source hasn't been updated since
print((run_dir / "data_file.txt").read_text())
print(describe_file(historical_table_path(data)))        # also checks the copy against the source

# The files run.py wrote, read back in; the sections below check them against each other
splits = pd.read_csv(run_dir / "splits.csv")
fold_map = pd.read_parquet(run_dir / "folds.parquet")     # one row per pool pixel and repeat
folds = pd.read_csv(run_dir / "cv_folds.csv")             # one row per setting, repeat and fold
results = pd.read_csv(run_dir / "cv_results.csv")         # one row per setting
history = pd.read_csv(run_dir / "cv_history.csv")         # one row per setting, repeat, fold and epoch
predictions = pd.read_parquet(run_dir / "cv_predictions.parquet")   # one row per setting, repeat and pool pixel
print(len(splits), len(fold_map), len(folds), len(results), len(history), len(predictions))
# dev_quick: 1311645 3148182 12 1 240 3148182 (3 repeats x 4 folds; x 20 epochs; the pool x 3 repeats)
target = data["target"]
metrics = [name for name in folds.columns if name.startswith("validation_")]   # the 10 metric columns
runs = ["setting", "repeat", "fold"]                      # what tells one training from another

# splits (splits.csv): which group each historical pixel went into, written before any training.
#   It has 1,311,645 rows with three columns: cell_id, split and block_id.
#   The split is test (262,251 pixels in 14 blocks of 200 km) or pool (1,049,394).
# fold_map (folds.parquet): how the pool was dealt, once per repeat (3 repeats, the
#   block grid shifted by 0, 67 and 133 km). One row per pool pixel and repeat:
#   its block on that repeat's grid, its fold (1-4), its half of the fold (1 or 2),
#   and distance_km, its distance to the nearest training pixel when its fold validates.
# folds (cv_folds.csv): one row per model trained during cross-validation,
#   so one per setting, repeat and fold (12 rows here). Each row holds the hyperparameters,
#   the best epoch, the epochs run, the minutes taken, the 10 validation metrics on
#   half 2 of the validation fold, and stopping_half_roc_auc, the ROC AUC on half 1.
# results (cv_results.csv): one row per setting (1 row here). It's folds averaged over
#   the 3 repeats x 4 folds: the mean and sd of each metric, and the median and mean best epoch.
#   It's sorted best first, and it's the table you pick the winning setting from.
# history (cv_history.csv): the training curves. There's one row per setting, repeat,
#  fold and epoch: 12 x 20 epochs = 240 rows. Each row has the training loss
#  and the 10 metrics on half 1 (stopping_half_...), the half early stopping watched.
# predictions (cv_predictions.parquet): one row per setting, repeat and pool pixel (3,148,182 rows).
#  Each row is the burn probability a pool pixel got from the one model that didn't train on it,
#  with cell_id, label, setting, repeat and fold. Its half and distance are in fold_map.

# ---------------------------------------------------------------------------
# 2. Pixels: each prediction in its own fold, no test pixels, every pool pixel once per repeat
# ---------------------------------------------------------------------------
# folds.parquet was written before any training; the predictions after it
placed = predictions.merge(fold_map, on=["repeat", "cell_id"], how="left", suffixes=("", "_map"))
print(len(placed) == len(predictions))                    # True: one match per prediction
print((placed["fold"] == placed["fold_map"]).all())       # True: predicted by its own fold's model
test_cells = splits.loc[splits["split"] == "test", "cell_id"]
print(predictions["cell_id"].isin(test_cells).any())      # False: the test set stayed untouched
print(fold_map["cell_id"].isin(test_cells).any())         # False: no test pixel in any fold
pool_cells = set(splits.loc[splits["split"] == "pool", "cell_id"])
for (setting, repeat), one_run in predictions.groupby(["setting", "repeat"]):
    # every pool pixel predicted exactly once per setting and repeat, by the one model that didn't train on it
    print(setting, repeat, one_run["cell_id"].is_unique and set(one_run["cell_id"]) == pool_cells)   # True

# ---------------------------------------------------------------------------
# 3. Blocks: whole blocks everywhere; the repeats differ
# ---------------------------------------------------------------------------
# No block in both test and pool (repeat 1's grid, the test set's)
print(set(splits.loc[splits["split"] == "test", "block_id"]).isdisjoint(
    splits.loc[splits["split"] == "pool", "block_id"]))   # True
# Repeat 1's blocks are splits.csv's
first = fold_map[fold_map["repeat"] == 1].merge(splits, on="cell_id", suffixes=("", "_splits"))
print((first["block_id"] == first["block_id_splits"]).all())   # True
# In every repeat, each block in one fold and one half; every fold with both halves
print((fold_map.groupby(["repeat", "block_id"])[["fold", "half"]].nunique() == 1).all().all())   # True
print((fold_map.groupby(["repeat", "fold"])["half"].nunique() == 2).all())   # True
# Per repeat and fold: pixels, blocks, burned share, distance to training
print(fold_map.groupby(["repeat", "fold"]).agg(pixels=("cell_id", "size"), blocks=("block_id", "nunique"),
                                               median_distance_km=("distance_km", "median")).round(1))
# The repeats deal the pixels differently: share of pool pixels whose fold
# changed between repeat 1 and each other repeat (fold numbers are labels,
# so compare who is together: pairs of pixels sharing a fold in one repeat
# and not in the other would show it too; this is the quick look)
wide = fold_map.pivot(index="cell_id", columns="repeat", values="fold")   # one column per repeat, like tidyr::pivot_wider()
print({repeat: round((wide[repeat] != wide[1]).mean(), 2) for repeat in wide.columns[1:]})   # dev_quick: 0.77, 0.71

# ---------------------------------------------------------------------------
# 4. Labels: the saved labels match the data, joined by cell_id
# ---------------------------------------------------------------------------
# The labels travelled through tensors, shuffled batches and back; cell_id
# travelled with them. If the two ever got separated, they would disagree here.
# The pixel table, the way run.py built it for this run: the run's own saved
# data settings, and the copy checked against the source first
historical_data = load_pixel_table(data)
labelled = predictions.merge(historical_data[["cell_id", target]], on="cell_id", how="left")   # like dplyr::left_join()
print(len(labelled) == len(predictions))                  # True: one match per pixel
print((labelled["label"] == labelled[target]).all())      # True
print(labelled.head())                                    # label and burned01 side by side

# ---------------------------------------------------------------------------
# 5. Metrics: recomputed from the saved predictions, they equal cv_folds.csv
# ---------------------------------------------------------------------------
# The validation metrics are on half 2 (the half that didn't choose the
# epoch); the stopping score on half 1. One compute_metrics per training,
# like lapply(split(predictions, ...), ...) in R
recomputed = pd.DataFrame([
    {"setting": setting, "repeat": repeat, "fold": fold,
     **{f"validation_{name}": value
        for name, value in compute_metrics(group.loc[group["half"] == 2, "label"],
                                           group.loc[group["half"] == 2, "probability"]).items()},
     "stopping_half_roc_auc": roc_auc_score(group.loc[group["half"] == 1, "label"],
                                            group.loc[group["half"] == 1, "probability"])}
    for (setting, repeat, fold), group in placed.groupby(runs)
])
compared = folds.merge(recomputed, on=runs, suffixes=("_saved", "_recomputed"))
for name in [*metrics, "stopping_half_roc_auc"]:
    print(name, np.allclose(compared[f"{name}_saved"], compared[f"{name}_recomputed"], rtol=0, atol=1e-9))   # True
# Validation was scored at the real burned share, not the downsampled 50%
print(folds["validation_burned_share"].round(3).tolist())   # 0.13-0.22: each half 2's real burned share

# ---------------------------------------------------------------------------
# 6. Summary: cv_results.csv equals the fold results averaged by setting
# ---------------------------------------------------------------------------
# Averaged over repeats x folds: the setting is chosen on all of them
by_setting = folds.groupby("setting")
saved_summary = results.set_index("setting").sort_index()
print((saved_summary["folds_done"] == by_setting.size()).all())   # True: 12 per setting here
for name in [*metrics, "stopping_half_roc_auc"]:
    same_mean = np.allclose(by_setting[name].mean(), saved_summary[f"{name}_mean"])
    same_sd = np.allclose(by_setting[name].std(), saved_summary[f"{name}_sd"], equal_nan=True)
    print(name, same_mean, same_sd)                        # True True
print(np.allclose(by_setting["best_epoch"].median(), saved_summary["best_epoch_median"]))   # True
print(results["validation_roc_auc_mean"].is_monotonic_decreasing)   # True: best setting first
# The plain blocked result (repeat 1 only) beside the repeated one
print(folds.groupby("repeat")["validation_roc_auc"].mean().round(3))   # dev_quick: 0.786, 0.757, 0.749

# ---------------------------------------------------------------------------
# 7. History: cv_history.csv agrees with cv_folds.csv
# ---------------------------------------------------------------------------
# Epochs per training in the history = epochs_run in cv_folds
epochs_in_history = history.groupby(runs).size().rename("epochs_in_history")
checked = folds.set_index(runs).join(epochs_in_history)
print((checked["epochs_in_history"] == checked["epochs_run"]).all())   # True
# The best epoch is the one with the highest ROC AUC on half 1 in each training's history
highest = history.loc[history.groupby(runs)["stopping_half_roc_auc"].idxmax(), [*runs, "epoch"]]
compared = folds.merge(highest, on=runs)
print((compared["best_epoch"] == compared["epoch"]).all())   # True
# And that epoch's half-1 ROC AUC is cv_folds' stopping score: the model kept that epoch's weights
best_rows = history.merge(folds[[*runs, "best_epoch"]], left_on=[*runs, "epoch"], right_on=[*runs, "best_epoch"])
compared = folds.merge(best_rows, on=runs, suffixes=("_folds", "_history"))
print(np.allclose(compared["stopping_half_roc_auc_folds"], compared["stopping_half_roc_auc_history"]))   # True

# ---------------------------------------------------------------------------
# 8. Distances: a slow recount for a sample of pixels
# ---------------------------------------------------------------------------
# folds.parquet's distance_km: to the nearest pool pixel of another fold, in
# the same repeat. Checked here the slow way (every pair) for 50 pixels per repeat
located = fold_map.merge(historical_data[["cell_id", "x", "y"]], on="cell_id")
differences = []
for repeat, one_repeat in located.groupby("repeat"):
    for _, pixel in one_repeat.sample(50, random_state=1984).iterrows():
        training = one_repeat[one_repeat["fold"] != pixel["fold"]]
        nearest_km = np.hypot(training["x"] - pixel["x"], training["y"] - pixel["y"]).min() / 1000
        differences.append(abs(nearest_km - pixel["distance_km"]))
print(max(differences) < 1e-6)                            # True

# ---------------------------------------------------------------------------
# 9. The final model (step c): test predictions and test metrics
# ---------------------------------------------------------------------------
test_predictions = pd.read_parquet(run_dir / "test_predictions.parquet")
test_results = pd.read_csv(run_dir / "test_results.csv")
final_history = pd.read_csv(run_dir / "final_history.csv")
# Exactly the test pixels, each once
print(sorted(test_predictions["cell_id"]) == sorted(test_cells))   # True
# The winning setting, for the median of its best epochs
best = results.iloc[0]
print(test_results.loc[0, "setting"] == best["setting"],
      test_results.loc[0, "epochs"] == round(best["best_epoch_median"]) == len(final_history))   # True True
# The test metrics, recomputed from the saved test predictions
recomputed_test = compute_metrics(test_predictions["label"], test_predictions["probability"])
print(all(np.isclose(test_results.loc[0, f"test_{name}"], value) for name, value in recomputed_test.items()))   # True
# Test distances: to the nearest pool pixel, the slow way for 50 test pixels
pool_located = historical_data.loc[historical_data["cell_id"].isin(pool_cells), ["x", "y"]]
test_located = test_predictions.merge(historical_data[["cell_id", "x", "y"]], on="cell_id")
differences = [abs(np.hypot(pool_located["x"] - pixel["x"], pool_located["y"] - pixel["y"]).min() / 1000
                   - pixel["distance_km"])
               for _, pixel in test_located.sample(50, random_state=1984).iterrows()]
print(max(differences) < 1e-6)                            # True
print(test_predictions["distance_km"].describe().round(1))   # how far the test pixels sit from the pool
