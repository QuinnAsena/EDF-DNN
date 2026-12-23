"""Does a run's ensemble (step d) hold together? Every saved number re-derived; nothing retrained.

Step (d) trains the best setting from several random starts on every fold of
every repeat (3 repeats x 4 folds x 5 starts = 60 models) and averages their
predictions. This script reads what it saved in runs/<name>/ensemble/ and
checks it against the pixel table and against itself, one level of the
nesting at a time:

1. The run folder: the setting, and every training's files
2. Pixels: each start predicted its own fold's pixels, each once, with the table's labels; no test pixel
3. Scalers: each fold's scaler was fitted on that fold's training pixels only
4. Early stopping: each start kept its best half-1 epoch, and its saved predictions come from that epoch
5. Scores: each start's half-2 metrics, recomputed from its saved predictions
6. The starts differ: weights, best epochs, scores; start 1 beside the grid search
7. Reloaded models: saved weights + the fold's saved scaler reproduce the saved predictions
8. The averages: each fold's score and the test probability (mean and sd over all the models)

Section 8 needs the summary files, which run.py writes once every training
is done. Its test metrics are recomputed from the ensemble's own saved test
predictions, the ones run.py already scored, so they add no new look at the
test set. Before the summary exists, section 8 is skipped.

Run it line by line with Shift+Enter (console starts in the repo root; set
run_dir below), or all at once on one run (5-15 minutes: it reads the real
table and reloads one fold's models per repeat), on the GPU the run used:
    pixi run -e cuda python manual_zone/scratch/verify_ensemble.py runs/cnn_patch
Every check prints "ok" or "FAILED"; the last line counts them.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import MinMaxScaler

from edf_dnn.data.batching import table_to_grid
from edf_dnn.data.normalise import load_scaler
from edf_dnn.train.loop import choose_device, predict_probabilities
from edf_dnn.train.metrics import compute_metrics
from edf_dnn.train.run import finished_run, load_pixel_table, make_loader, new_model, uses_grid, uses_tiles

# The run to check: the one named on the command line, or this one line by line
run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] else Path("runs/cnn_patch")

checks = []   # one True or False per check, counted at the end


def check(description, passed):
    """Print one check's result and keep it for the count at the end."""
    checks.append(bool(passed))
    print(f"{'ok    ' if passed else 'FAILED'}  {description}", flush=True)


# ---------------------------------------------------------------------------
# 1. The run folder: the setting, and every training's files
# ---------------------------------------------------------------------------
# finished_run is what run.py itself reads: the configs saved with the run,
# the best setting (cv_results.csv's first row); it refuses a changed data file
experiment, data, best_row, setting = finished_run(run_dir)
target, variables = data["target"], data["variables"]
print(run_dir, "| setting", int(best_row["setting"]), setting)
print((run_dir / "ensemble_git_commit.txt").read_text())   # the code that trained the ensemble

splits = pd.read_csv(run_dir / "splits.csv")       # test or pool, per pixel
fold_map = pd.read_parquet(run_dir / "folds.parquet")   # fold and half per pool pixel and repeat
repeats = sorted(fold_map["repeat"].unique())
trainings = [(repeat, fold) for repeat in repeats for fold in range(1, data["n_folds"] + 1)]
ensemble_dir = run_dir / "ensemble"


def fold_dir(repeat, fold):
    """Where step (d) saved one fold's starts."""
    return ensemble_dir / f"repeat{repeat}_fold{fold}"


def starts_saved(folder):
    """The start numbers with a scores file (start<s>.csv, written last): finished trainings."""
    return sorted(int(path.stem[5:]) for path in folder.glob("start*.csv") if path.stem[5:].isdigit())


n_starts = max(len(starts_saved(fold_dir(repeat, fold))) for repeat, fold in trainings)
starts = range(1, n_starts + 1)
print(f"{len(trainings)} folds x {n_starts} starts = {len(trainings) * n_starts} models")
per_start_files = [".pt", ".csv", "_history.csv", "_validation.parquet", "_test.parquet"]
missing = [str(fold_dir(repeat, fold) / name)
           for repeat, fold in trainings
           for name in ["scaler.pkl", *[f"start{start}{suffix}" for start in starts for suffix in per_start_files]]
           if not (fold_dir(repeat, fold) / name).exists()]
check(f"every fold has all {n_starts} starts' files and its scaler", not missing)
print(missing[:5])

# Every training's saved files, read once, keyed by (repeat, fold, start)
models = [(repeat, fold, start) for repeat, fold in trainings for start in starts]
scores = pd.concat([pd.read_csv(fold_dir(repeat, fold) / f"start{start}.csv") for repeat, fold, start in models],
                   ignore_index=True)
histories = {(repeat, fold, start): pd.read_csv(fold_dir(repeat, fold) / f"start{start}_history.csv")
             for repeat, fold, start in models}
validation = {(repeat, fold, start): pd.read_parquet(fold_dir(repeat, fold) / f"start{start}_validation.parquet")
              for repeat, fold, start in models}
test_by_model = {(repeat, fold, start): pd.read_parquet(fold_dir(repeat, fold) / f"start{start}_test.parquet")
                 for repeat, fold, start in models}

# Each start's own random start: seed = random_seed + start - 1 (start 1 = the grid search's seed)
check("start s used seed random_seed + s - 1", (scores["seed"] == data["random_seed"] + scores["start"] - 1).all())
# Only the average of all the models is ever scored on the test set
check("no start's scores file holds a test score", not any(name.startswith("test_") for name in scores.columns))

# ---------------------------------------------------------------------------
# 2. Pixels: own fold, each once, the table's labels; no test pixel
# ---------------------------------------------------------------------------
historical_data = load_pixel_table(data)   # the run's own data settings (its saved config)
labels_by_cell = historical_data.set_index("cell_id")[target]
test_cells = set(splits.loc[splits["split"] == "test", "cell_id"])
own_pixels, own_halves, right_labels, no_test_pixel, whole_test_set = [], [], [], [], []
for repeat, fold in trainings:
    # The fold's pixels and halves as folds.parquet dealt them, before any training
    fold_pixels = fold_map[(fold_map["repeat"] == repeat) & (fold_map["fold"] == fold)].set_index("cell_id")
    for start in starts:
        predicted = validation[(repeat, fold, start)]
        own_pixels.append(predicted["cell_id"].is_unique and set(predicted["cell_id"]) == set(fold_pixels.index))
        own_halves.append((predicted["half"].to_numpy()
                           == fold_pixels.loc[predicted["cell_id"], "half"].to_numpy()).all())
        right_labels.append((predicted["label"].to_numpy()
                             == labels_by_cell.loc[predicted["cell_id"]].to_numpy()).all())
        no_test_pixel.append(not predicted["cell_id"].isin(test_cells).any())
        tested = test_by_model[(repeat, fold, start)]["cell_id"]
        whole_test_set.append(tested.is_unique and set(tested) == test_cells)
check("each start predicted exactly its fold's pool pixels, each once", all(own_pixels))
check("each prediction carries its pixel's half from folds.parquet", all(own_halves))
check("each prediction carries the table's burned01 (joined by cell_id)", all(right_labels))
check("no validation prediction is a test pixel", all(no_test_pixel))
check("each start predicted every test pixel exactly once", all(whole_test_set))

# ---------------------------------------------------------------------------
# 3. Scalers: fitted on each fold's training pixels only
# ---------------------------------------------------------------------------
# A fold's training pixels: the pool pixels that, in this repeat, sit in
# another fold. Worked out here from the table and folds.parquet, not by
# run.py's fold_split. The scaler's minima and maxima must be theirs
pool = historical_data[historical_data["cell_id"].isin(splits.loc[splits["split"] == "pool", "cell_id"])]
pool_minimum, pool_maximum = pool[variables].min().to_numpy(), pool[variables].max().to_numpy()
by_name, training_range = [], []
for repeat, fold in trainings:
    scaler = load_scaler(fold_dir(repeat, fold))
    fold_of_pixel = pool["cell_id"].map(fold_map[fold_map["repeat"] == repeat].set_index("cell_id")["fold"])
    training = pool.loc[fold_of_pixel != fold, variables]
    by_name.append(list(scaler.feature_names_in_) == list(variables))
    training_range.append(np.array_equal(scaler.data_min_, training.min().to_numpy())
                          and np.array_equal(scaler.data_max_, training.max().to_numpy()))
    # How many variables would get another range if the validation pixels
    # had been fitted too: above 0, the check above could tell the two apart
    moved = (scaler.data_min_ != pool_minimum) | (scaler.data_max_ != pool_maximum)
    print(f"repeat {repeat}, fold {fold}: {moved.sum()} of {len(variables)} variables would scale differently "
          "with the whole pool")
check("each scaler knows its variables by name, in data.yaml's order", all(by_name))
check("each fold's scaler: the min and max of that fold's training pixels only", all(training_range))

# ---------------------------------------------------------------------------
# 4. Early stopping: best half-1 epoch kept; saved predictions from it
# ---------------------------------------------------------------------------
patience, max_epochs = experiment["training"]["patience"], experiment["training"]["max_epochs"]
scores_by_model = scores.set_index(["repeat", "fold", "start"])
stopping_rule, kept_best_weights, saved_score, gaps_to_best, gaps_to_others = [], [], [], [], []
for model_key in models:
    history, row = histories[model_key], scores_by_model.loc[model_key]
    curve = history["stopping_half_roc_auc"]
    best_epoch = int(history.loc[curve.idxmax(), "epoch"])   # the first highest: a tie doesn't replace the best
    # The rule in fit(): stop once `patience` epochs pass without a better
    # half-1 score, or at max_epochs
    stopping_rule.append(row["best_epoch"] == best_epoch
                         and row["epochs_run"] == len(history) == min(best_epoch + patience, max_epochs))
    # The saved predictions' half-1 ROC AUC is the best epoch's in the
    # history: the model predicted with that epoch's weights, not the last
    # epoch's. Not to the last digit on the GPU for a CNN or the U-Net: their convolutions
    # run in TF32 (PyTorch's default there: about 3 significant digits), and
    # the pixels of the last, shorter batch then round differently (for the
    # U-Net, the batches of tiles); training predicted half 1 alone, the
    # saved predictions are both halves together
    # (largest gap 7e-6, NOTES 2026-12-22). A wrong epoch would be 0.001-0.05
    # away: nearest the best epoch, and within 1e-4 of it
    predicted = validation[model_key]
    half_1 = predicted[predicted["half"] == 1]
    recomputed = roc_auc_score(half_1["label"], half_1["probability"])
    gap_to_each_epoch = (curve - recomputed).abs().to_numpy()
    gap_to_best = gap_to_each_epoch[best_epoch - 1]
    gap_to_others = np.delete(gap_to_each_epoch, best_epoch - 1).min() if len(curve) > 1 else np.inf
    gaps_to_best.append(gap_to_best)
    gaps_to_others.append(gap_to_others)
    kept_best_weights.append(gap_to_best < 1e-4 and gap_to_best < gap_to_others)
    # The scores file's stopping score is these same saved predictions' (exact)
    saved_score.append(np.isclose(recomputed, row["stopping_half_roc_auc"], rtol=0, atol=1e-12))
check(f"each start stopped by the rule (best half-1 epoch + patience {patience}, at most {max_epochs})",
      all(stopping_rule))
check("each start's saved predictions come from its best epoch's weights", all(kept_best_weights))
print(f"half-1 ROC AUC of the saved predictions: at most {max(gaps_to_best):.1e} from the best epoch's, "
      f"at least {min(gaps_to_others):.1e} from any other epoch's")
check("each start's stopping score is its saved half-1 predictions'", all(saved_score))

# ---------------------------------------------------------------------------
# 5. Scores: half-2 metrics recomputed from the saved predictions
# ---------------------------------------------------------------------------
same_metrics = []
for model_key in models:
    predicted = validation[model_key]
    half_2 = predicted[predicted["half"] == 2]
    recomputed = compute_metrics(half_2["label"], half_2["probability"])
    row = scores_by_model.loc[model_key]
    same_metrics.append(all(np.isclose(row[f"validation_{name}"], value, rtol=0, atol=1e-9)
                            for name, value in recomputed.items()))
check("each start's validation metrics are its half-2 predictions' (recomputed)", all(same_metrics))
# Scored at the real burned share: half 2 is never balanced
check("validation burned shares are real ones (5-35%), not the balanced 50%",
      scores["validation_burned_share"].between(0.05, 0.35).all())

# ---------------------------------------------------------------------------
# 6. The starts differ; start 1 beside the grid search
# ---------------------------------------------------------------------------
# Same pixels, different random starts: they should end at different
# weights, often at different epochs, with different scores
print(scores.pivot_table(index=["repeat", "fold"], columns="start", values="best_epoch"))   # like tidyr::pivot_wider()
print(scores.pivot_table(index=["repeat", "fold"], columns="start", values="validation_roc_auc").round(3))
first_layer = {model_key: next(iter(torch.load(fold_dir(*model_key[:2]) / f"start{model_key[2]}.pt",
                                               map_location="cpu").values()))
               for model_key in models}
other_weights, other_probabilities, correlations = [], [], []
for repeat, fold in trainings:
    for start in starts[1:]:
        other_weights.append(not torch.equal(first_layer[(repeat, fold, 1)], first_layer[(repeat, fold, start)]))
        paired = validation[(repeat, fold, 1)].merge(validation[(repeat, fold, start)], on="cell_id")
        other_probabilities.append(not np.allclose(paired["probability_x"], paired["probability_y"]))
        correlations.append(np.corrcoef(paired["probability_x"], paired["probability_y"])[0, 1])
if n_starts > 1:
    check("every start's weights differ from start 1's on the same fold", all(other_weights))
    check("every start's probabilities differ from start 1's on the same pixels", all(other_probabilities))
    check("the starts chose different best epochs on some folds",
          (scores.groupby(["repeat", "fold"])["best_epoch"].nunique() > 1).any())
    print(f"correlation of a start's probabilities with start 1's: {min(correlations):.3f} to {max(correlations):.3f}")

# Start 1 trains exactly as the grid search did (same seed, same pixels).
# On the same device the two match: the CNN's and the U-Net's grid searches ran on this GPU
# (expect all folds equal, or nearly: repeat 2 fold 4 drifted by 0.001 in
# the check). The MLPs' ran on the laptop's CPU, whose arithmetic differs
# slightly: expect close, not equal
cv_folds = pd.read_csv(run_dir / "cv_folds.csv")
grid_search = cv_folds[cv_folds["setting"] == best_row["setting"]]
compared = scores[scores["start"] == 1].merge(grid_search, on=["repeat", "fold"], suffixes=("_start1", "_grid_search"))
compared["roc_auc_difference"] = compared["validation_roc_auc_start1"] - compared["validation_roc_auc_grid_search"]
print(compared[["repeat", "fold", "best_epoch_start1", "best_epoch_grid_search", "validation_roc_auc_start1",
                "validation_roc_auc_grid_search", "roc_auc_difference"]].round(4).to_string(index=False))
print(f"same best epoch on {(compared['best_epoch_start1'] == compared['best_epoch_grid_search']).sum()} "
      f"of {len(compared)} folds")

# ---------------------------------------------------------------------------
# 7. Reloaded models: weights + the fold's saved scaler reproduce the predictions
# ---------------------------------------------------------------------------
# One fold per repeat (repeat 1 fold 1, repeat 2 fold 2, ...), every start.
# Built afresh from the saved files only: the weights (.pt) and the fold's
# scaler (scaler.pkl); for a CNN or the U-Net the grid is scaled again
# with that scaler (the U-Net's moved to the GPU, as run.py does)
device = choose_device()
test = historical_data[historical_data["cell_id"].isin(test_cells)]
reproduced_validation, reproduced_test = [], []
for repeat in repeats:
    fold = (repeat - 1) % data["n_folds"] + 1
    scaler = load_scaler(fold_dir(repeat, fold))
    fold_cells = fold_map.loc[(fold_map["repeat"] == repeat) & (fold_map["fold"] == fold), "cell_id"]
    fold_pixels = pool[pool["cell_id"].isin(fold_cells)]
    grid = None
    if uses_grid(experiment):
        grid = table_to_grid(historical_data[["cell_id", *variables]], variables, scaler,
                             (data["grid"]["n_rows"], data["grid"]["n_columns"]))
        if uses_tiles(experiment):
            grid = grid.to(device)
    for start in starts:
        model, _, _ = new_model(setting, experiment, data, device)   # the architecture; its weights replaced next
        model.load_state_dict(torch.load(fold_dir(repeat, fold) / f"start{start}.pt", map_location=device))
        for pixels, saved, differences in [(fold_pixels, validation[(repeat, fold, start)], reproduced_validation),
                                           (test, test_by_model[(repeat, fold, start)], reproduced_test)]:
            again = predict_probabilities(model, make_loader(pixels, scaler, grid, setting, experiment, data), device)
            paired = again.merge(saved, on="cell_id", suffixes=("", "_saved"))
            differences.append(np.abs(paired["probability"] - paired["probability_saved"]).max()
                               if len(paired) == len(saved) else np.inf)
        print(f"repeat {repeat}, fold {fold}, start {start}: largest difference {reproduced_validation[-1]:.1e} "
              f"(validation), {reproduced_test[-1]:.1e} (test)", flush=True)

    if repeat == repeats[0]:
        # The same model with the whole pool's scaler instead of its fold's:
        # how far the predictions would move, so a wrong scaler would show above
        pool_scaler = MinMaxScaler().fit(pool[variables])
        pool_grid = None if grid is None else table_to_grid(historical_data[["cell_id", *variables]], variables,
                                                            pool_scaler, grid.shape[1:]).to(grid.device)
        again = predict_probabilities(model, make_loader(fold_pixels, pool_scaler, pool_grid, setting, experiment,
                                                         data), device)
        paired = again.merge(validation[(repeat, fold, n_starts)], on="cell_id", suffixes=("", "_saved"))
        print(f"with the whole pool's scaler, the predictions would move by up to "
              f"{np.abs(paired['probability'] - paired['probability_saved']).max():.3f}")
        del pool_grid
    del grid   # a grid is about 2 GB
check("reloaded weights + the fold's saved scaler reproduce the saved validation predictions",
      max(reproduced_validation) < 1e-5)
check("... and the saved test predictions", max(reproduced_test) < 1e-5)

# ---------------------------------------------------------------------------
# 8. The averages: each fold's score, the test probability
# ---------------------------------------------------------------------------
summary_files = ["ensemble_folds.csv", "ensemble_results.csv", "ensemble_history.csv",
                 "ensemble_predictions.parquet", "ensemble_test_predictions.parquet", "ensemble_test_results.csv"]
if not all((run_dir / name).exists() for name in summary_files):
    print("The summary files aren't written yet (run.py writes them once every training is done): "
          "section 8 skipped")
else:
    # ensemble_folds.csv: the starts' scores files stacked
    saved_folds = pd.read_csv(run_dir / "ensemble_folds.csv")
    check("ensemble_folds.csv is every start's scores, stacked",
          np.allclose(saved_folds.drop(columns="minutes").to_numpy(dtype=float),
                      scores.drop(columns="minutes").to_numpy(dtype=float), equal_nan=True))
    # ensemble_history.csv: every start's history, labelled
    saved_history = pd.read_csv(run_dir / "ensemble_history.csv")
    check("ensemble_history.csv holds every start's history",
          len(saved_history) == sum(len(history) for history in histories.values())
          and (saved_history.groupby(["repeat", "fold", "start"]).size()
               == pd.Series({key: len(history) for key, history in histories.items()})).all())
    # ensemble_predictions.parquet: every start's validation predictions
    saved_predictions = pd.read_parquet(run_dir / "ensemble_predictions.parquet")
    stacked = pd.concat([predicted.assign(repeat=repeat, fold=fold, start=start)
                         for (repeat, fold, start), predicted in validation.items()])
    paired = stacked.merge(saved_predictions, on=["repeat", "fold", "start", "cell_id"], suffixes=("", "_saved"))
    check("ensemble_predictions.parquet holds every start's validation predictions",
          len(paired) == len(stacked) == len(saved_predictions)
          and np.array_equal(paired["probability"], paired["probability_saved"])
          and np.array_equal(paired["label"], paired["label_saved"]))

    # Each fold's score: its starts' probabilities averaged pixel by pixel,
    # then scored on half 2, like a single start's
    saved_results = pd.read_csv(run_dir / "ensemble_results.csv").set_index(["repeat", "fold"])
    fold_scores = []
    for repeat, fold in trainings:
        averaged = (pd.concat([validation[(repeat, fold, start)] for start in starts])
                    .groupby("cell_id").agg(label=("label", "first"), half=("half", "first"),
                                            probability=("probability", "mean")))
        half_2 = averaged[averaged["half"] == 2]
        recomputed = compute_metrics(half_2["label"], half_2["probability"])
        row = saved_results.loc[(repeat, fold)]
        fold_scores.append(all(np.isclose(row[f"validation_{name}"], value, rtol=0, atol=1e-9)
                               for name, value in recomputed.items())
                           and np.isclose(row["mean_probability"], half_2["probability"].mean())
                           and np.isclose(row["burned_share"], half_2["label"].mean()))
    check("each fold's ensemble score: its starts' average, scored on half 2 (recomputed)", all(fold_scores))

    # The test probability: every model's probability for the pixel, averaged; the sd beside it
    saved_test = pd.read_parquet(run_dir / "ensemble_test_predictions.parquet").set_index("cell_id")
    every_model = pd.concat([predicted.set_index("cell_id")["probability"] for predicted in test_by_model.values()],
                            axis=1)
    check(f"the test probability is the mean of all {every_model.shape[1]} models' (and the sd their spread)",
          saved_test.index.is_unique and set(saved_test.index) == test_cells
          and np.allclose(saved_test["probability"], every_model.mean(axis=1).loc[saved_test.index], rtol=0,
                          atol=1e-7)
          and np.allclose(saved_test["probability_sd"], every_model.std(axis=1).loc[saved_test.index], rtol=0,
                          atol=1e-7))
    check("the test labels are the table's burned01",
          (saved_test["label"].to_numpy() == labels_by_cell.loc[saved_test.index].to_numpy()).all())
    # Distances to the pool: step (c) computed the same ones for its test predictions
    final_test = pd.read_parquet(run_dir / "test_predictions.parquet").set_index("cell_id")
    check("the test distances equal step (c)'s",
          np.allclose(saved_test["distance_km"], final_test.loc[saved_test.index, "distance_km"]))

    # The one-row result: counts, the cross-validation means, the test metrics
    result = pd.read_csv(run_dir / "ensemble_test_results.csv").iloc[0]
    check("the result names the best setting, its starts and every model",
          result["setting"] == best_row["setting"] and result["n_starts"] == n_starts
          and result["n_models"] == len(models)
          and all(np.isclose(result[name], value) for name, value in setting.items()))
    check("its cross-validation means are the folds' (averaged starts) and the single starts'",
          np.isclose(result["validation_roc_auc_mean"], saved_results["validation_roc_auc"].mean())
          and np.isclose(result["one_start_validation_roc_auc_mean"], scores["validation_roc_auc"].mean()))
    # The test metrics, recomputed from the saved ensemble predictions run.py already scored
    test_metrics = compute_metrics(saved_test["label"], saved_test["probability"])
    check("its test metrics are the saved ensemble predictions' (recomputed)",
          all(np.isclose(result[f"test_{name}"], value, rtol=0, atol=1e-9) for name, value in test_metrics.items()))

    # What it adds up to: per fold, a single start against the average of the starts
    overview = (scores.groupby(["repeat", "fold"])["validation_roc_auc"].agg(["mean", "min", "max"])
                .add_prefix("one_start_").join(saved_results["validation_roc_auc"].rename("averaged")))
    print(overview.round(3))
    print(result.filter(like="test_").round(3))

print(f"\n{sum(checks)} of {len(checks)} checks passed" + ("" if all(checks) else ": see FAILED above"))
