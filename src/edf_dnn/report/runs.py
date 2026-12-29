"""What a run folder holds, as numbers and data frames for the reports.

Every function reads runs/<experiment>/ as run.py leaves it, finished or
still running, and returns plain numbers or data frames; nothing here draws.
The metric functions use compute_metrics' definitions (train/metrics.py), so
the report and the run folders never disagree on what "recall" means.
"""

import functools
import re

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

from edf_dnn.data.source import REPO_ROOT
from edf_dnn.train.calibration import undo_downsampling
from edf_dnn.train.metrics import compute_metrics
# confusion_counts is imported here too, so the report's code finds every metric helper in this module
from edf_dnn.train.thresholds import choose_threshold, confusion_counts, threshold_rules
from edf_dnn.train.run import downsamples, grid_settings, load_configs

RUNS = REPO_ROOT / "runs"
EXPLORE = RUNS / "explore_data"          # `pixi run explore`'s summary of the data table
EXPERIMENTS = REPO_ROOT / "configs" / "experiments"
GLOSSARY = REPO_ROOT / "docs" / "glossary.md"

# compute_metrics' names for the metrics, and how the report writes them
METRIC_LABELS = {
    "roc_auc": "ROC AUC",
    "average_precision": "average precision",
    "brier_skill_score": "Brier skill score",
    "log_loss": "log loss",
    "recall": "recall",
    "specificity": "specificity",
    "precision": "precision",
    "true_skill_statistic": "true skill statistic",
}

# The value of a perfect model for each metric (lower is better for log loss)
PERFECT_SCORES = {"roc_auc": 1.0, "average_precision": 1.0, "brier_skill_score": 1.0, "log_loss": 0.0,
                  "recall": 1.0, "specificity": 1.0, "precision": 1.0, "true_skill_statistic": 1.0}


# ---------------------------------------------------------------------------
# A run folder
# ---------------------------------------------------------------------------

def load_experiment(name, experiments_dir=EXPERIMENTS):
    """An experiment's config and the shared data config, by name (e.g. "mlp_single"): (experiment, data)."""
    return load_configs(experiments_dir / f"{name}.yaml")


def hyperparameter_names(experiment):
    """The hyperparameters an experiment searches, e.g. ["dropout", "hidden_size", "learning_rate"]."""
    return list(grid_settings(experiment)[0])


def searched_and_fixed(experiment):
    """The hyperparameters a grid varies, and those it holds at one value.

    A config can list one value (hidden_size: [128]): it is still part of
    the grid's design, but a column of one value tells the reader nothing,
    so the ranking table names it once above instead.

    Returns (searched, fixed), e.g. (["dropout", "learning_rate"], {"hidden_size": 128})
    """
    settings = grid_settings(experiment)
    searched, fixed = [], {}
    for name in settings[0]:
        if len({setting[name] for setting in settings}) > 1:   # like length(unique(...)) > 1 in R
            searched.append(name)
        else:
            fixed[name] = settings[0][name]
    return searched, fixed


def expected_trainings(experiment, data):
    """Settings x folds x repeats: how many trainings cross-validation runs."""
    return len(grid_settings(experiment)) * data["n_folds"] * data["n_repeats"]


def run_status(run_dir):
    """'done' (test set scored), 'running' (cross-validation under way) or 'not started'."""
    if (run_dir / "test_results.csv").exists():
        return "done"
    if (run_dir / "cv_folds.csv").exists():
        return "running"
    return "not started"


def has_ensemble(run_dir):
    """Whether step (d) has finished: the ensemble's test set is scored (ensemble_test_results.csv)."""
    return (run_dir / "ensemble_test_results.csv").exists()


def run_record(run_dir):
    """git_commit.txt as a dict: {"commit": "4e1927b...", "uncommitted changes": "no"}."""
    lines = (run_dir / "git_commit.txt").read_text().splitlines()
    return dict(line.split(": ", 1) for line in lines if ": " in line)


def ranked_settings(run_dir):
    """cv_results.csv with the best mean half-2 ROC AUC first, and a rank column (1 = best)."""
    ranked = (pd.read_csv(run_dir / "cv_results.csv")
              .sort_values("validation_roc_auc_mean", ascending=False)
              .reset_index(drop=True))
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    return ranked


def chosen_setting(run_dir):
    """The final model's setting, once the run is done: (its test_results.csv row, its cv_results.csv row)."""
    test_results = pd.read_csv(run_dir / "test_results.csv").iloc[0]
    ranked = ranked_settings(run_dir)
    return test_results, ranked[ranked["setting"] == test_results["setting"]].iloc[0]


def describe_setting(row, hyperparameters):
    """'dropout 0.5, hidden size 256, learning rate 0.001' from a row holding those columns."""
    return ", ".join(f"{name.replace('_', ' ')} {row[name]:g}" for name in hyperparameters)


def best_finished_run(names, runs_dir=RUNS):
    """Of the finished runs, the one whose chosen setting scored best in cross-validation; None if none is done.

    Picked on cross-validation, not on the test set, so the test set only
    ever scores (it is the run the metric figures illustrate).
    """
    best_name, best_score = None, -np.inf
    for name in names:
        if run_status(runs_dir / name) == "done":
            score = chosen_setting(runs_dir / name)[1]["validation_roc_auc_mean"]
            if score > best_score:
                best_name, best_score = name, score
    return best_name


# ---------------------------------------------------------------------------
# The split
# ---------------------------------------------------------------------------

def repeat_offsets_km(data):
    """How far each repeat shifts the block grid in x and y: (r - 1) x block size / repeats (make_splits in run.py)."""
    return [(repeat - 1) * data["block_size_km"] / data["n_repeats"] for repeat in range(1, data["n_repeats"] + 1)]


def fold_table(folds, cv_folds):
    """One row per validation fold of each repeat: blocks, pixels, its two halves, half 2's burned share, distance.

    folds    : a run's folds.parquet (each pool pixel's block, fold, half and
               distance to training, per repeat)
    cv_folds : the same run's cv_folds.csv, for half 2's burned share (the
               same pixels for every setting, so any setting's row gives it)
    """
    table = (folds.groupby(["repeat", "fold"])
             .agg(blocks=("block_id", "nunique"),
                  pixels=("cell_id", "size"),
                  half_1_pixels=("half", lambda half: int((half == 1).sum())),
                  half_2_pixels=("half", lambda half: int((half == 2).sum())),
                  median_distance_km=("distance_km", "median"))
             .reset_index())
    burned_share = (cv_folds.groupby(["repeat", "fold"])["validation_burned_share"].first()
                    .rename("half_2_burned_share").reset_index())
    return table.merge(burned_share, on=["repeat", "fold"], how="left")


def same_split(names, reference_folds, runs_dir=RUNS):
    """For each run that has started: did it use exactly these folds (an identical folds.parquet)?"""
    return {name: pd.read_parquet(runs_dir / name / "folds.parquet").equals(reference_folds)
            for name in names if (runs_dir / name / "folds.parquet").exists()}


def explored_burned_percent(explore_dir=EXPLORE):
    """The burned share of the whole table in %, from `pixi run explore`'s summary.txt."""
    summary = (explore_dir / "summary.txt").read_text()
    return float(re.search(r"burned01 = 1 in ([\d.]+)% of pixels", summary).group(1))


def same_data_file(run_dir, explore_dir=EXPLORE):
    """Did the run read the data file the explore summary describes (same size and modified time)?

    data_file.txt's "file:" line, the path, is left out: runs before
    2026-12-21 read a copy in data/, later ones the source on Z: (data_dir in
    data.yaml), and a copy checked against the source is the same data.
    """
    def size_and_time(folder):
        lines = (folder / "data_file.txt").read_text().splitlines()
        return [line for line in lines if not line.startswith("file:")]
    return size_and_time(run_dir) == size_and_time(explore_dir)


def read_glossary(path=GLOSSARY):
    """docs/glossary.md's table rows: {term: [term, plain meaning, in our code, R / stats analogy]}."""
    rows = {}
    for line in path.read_text().splitlines():
        if line.startswith("| ") and not line.startswith("| Term "):
            # Split on | but not on \| (an escaped pipe inside a cell, like R's \|>)
            cells = [cell.strip() for cell in re.split(r"(?<!\\)\|", line.strip())[1:-1]]
            rows[cells[0]] = cells
    return rows


# ---------------------------------------------------------------------------
# Metrics on a set of predictions
# ---------------------------------------------------------------------------

def threshold_sweep(labels, probabilities, thresholds=None):
    """Recall, specificity, precision and TSS at each threshold, as compute_metrics would give at that threshold.

    One exception: where no pixel is predicted burned, precision is NaN here
    (undefined, so a plot leaves a gap) where compute_metrics reports 0.
    thresholds defaults to 0.01, 0.02, ..., 0.99.
    """
    if thresholds is None:
        thresholds = np.round(np.arange(1, 100) / 100, 2)
    rows = []
    for threshold in thresholds:
        counts = confusion_counts(labels, probabilities, threshold)
        recall = counts["true_positives"] / (counts["true_positives"] + counts["false_negatives"])
        specificity = counts["true_negatives"] / (counts["true_negatives"] + counts["false_positives"])
        flagged = counts["true_positives"] + counts["false_positives"]
        rows.append({"threshold": threshold, "recall": recall, "specificity": specificity,
                     "precision": counts["true_positives"] / flagged if flagged else np.nan,
                     "true_skill_statistic": recall + specificity - 1})
    return pd.DataFrame(rows)


def calibration_table(labels, probabilities, n_bins=10):
    """Predicted against observed burned share in equal-width probability bins: a reliability diagram's points.

    sklearn's calibration_curve (the mean predicted probability and the
    observed burned share of each bin), plus each bin's pixel count, counted
    with the same bin edges. Empty bins are left out, as calibration_curve does.
    """
    probabilities = np.asarray(probabilities, dtype=float).ravel()
    observed, predicted = calibration_curve(labels, probabilities, n_bins=n_bins, strategy="uniform")
    # calibration_curve's own binning: edges 0, 1/n_bins, ..., 1, a value on
    # an inner edge going to the lower bin
    edges = np.linspace(0, 1, n_bins + 1)
    counts = np.bincount(np.searchsorted(edges[1:-1], probabilities), minlength=n_bins)
    return pd.DataFrame({"predicted": predicted, "observed": observed, "pixels": counts[counts > 0]})


def no_skill_scores(burned_share):
    """What a model with no skill scores on pixels with this burned share.

    For the probability scores (Brier, log loss) it predicts the burned share
    for every pixel; for ROC AUC, precision and TSS it picks pixels at random.
    Recall and specificity have no single no-skill value: they depend on how
    many pixels are flagged, so they are left out.
    """
    # Log loss of always predicting the burned share p: the entropy
    # -(p ln p + (1 - p) ln(1 - p))
    entropy = -(burned_share * np.log(burned_share) + (1 - burned_share) * np.log(1 - burned_share))
    return {"roc_auc": 0.5, "average_precision": burned_share, "brier_skill_score": 0.0,
            "log_loss": entropy, "precision": burned_share, "true_skill_statistic": 0.0}


def metric_table(names, metric, runs_dir=RUNS, experiments_dir=EXPERIMENTS, ensemble=False):
    """One row per finished run: a metric in cross-validation and on the test set, and a no-skill model's score.

    Cross-validation: the mean and SD over the chosen setting's trainings,
    on half 2 of each validation fold. No skill: on the test set's burned share.
    ensemble: True for step (d)'s ensembles instead: each fold's average of
    its starts (ensemble_results.csv), and the test score of the average of
    all the models; runs whose ensemble isn't finished are left out.
    """
    rows = []
    for name in names:
        run_dir = runs_dir / name
        if run_status(run_dir) != "done" or (ensemble and not has_ensemble(run_dir)):
            continue
        experiment, _ = load_experiment(name, experiments_dir)
        if ensemble:
            test_results = pd.read_csv(run_dir / "ensemble_test_results.csv").iloc[0]
            fold_scores = pd.read_csv(run_dir / "ensemble_results.csv")[f"validation_{metric}"]
            cross_validation_mean, cross_validation_sd = fold_scores.mean(), fold_scores.std(ddof=1)
        else:
            test_results, chosen = chosen_setting(run_dir)
            cross_validation_mean = chosen[f"validation_{metric}_mean"]
            cross_validation_sd = chosen[f"validation_{metric}_sd"]
        rows.append({"model": experiment["model"]["architecture"],
                     "cross_validation_mean": cross_validation_mean,
                     "cross_validation_sd": cross_validation_sd,
                     "test": test_results[f"test_{metric}"],
                     "no_skill_test": no_skill_scores(test_results["test_burned_share"]).get(metric, np.nan)})
    return pd.DataFrame(rows, columns=["model", "cross_validation_mean", "cross_validation_sd", "test",
                                       "no_skill_test"])


# ---------------------------------------------------------------------------
# Comparing models
# ---------------------------------------------------------------------------

def chosen_fold_scores(names, metric="roc_auc", runs_dir=RUNS, experiments_dir=EXPERIMENTS, ensemble=False):
    """Each finished run's chosen setting, fold by fold: its half-2 score on every fold of every repeat.

    One row per run x repeat x fold: model (the architecture), repeat, fold,
    score. Every run used the same folds (print_split_checks), so rows with
    the same repeat and fold were scored on the same pixels, and the models
    can be compared fold by fold. ensemble: True for each fold's average of
    its starts (ensemble_results.csv) instead of the grid search's one
    training; runs whose ensemble isn't finished are left out.
    """
    frames = []
    for name in names:
        run_dir = runs_dir / name
        if run_status(run_dir) != "done" or (ensemble and not has_ensemble(run_dir)):
            continue
        experiment, _ = load_experiment(name, experiments_dir)
        if ensemble:
            chosen = pd.read_csv(run_dir / "ensemble_results.csv")
        else:
            test_results, _ = chosen_setting(run_dir)
            cv_folds = pd.read_csv(run_dir / "cv_folds.csv")
            chosen = cv_folds[cv_folds["setting"] == test_results["setting"]]
        frames.append(pd.DataFrame({"model": experiment["model"]["architecture"], "repeat": chosen["repeat"],
                                    "fold": chosen["fold"], "score": chosen[f"validation_{metric}"]}))
    if not frames:
        return pd.DataFrame(columns=["model", "repeat", "fold", "score"])
    return pd.concat(frames, ignore_index=True)   # stack the runs, like dplyr::bind_rows()


# ---------------------------------------------------------------------------
# Calibration: the fixed correction for downsampling (train/calibration.py)
# ---------------------------------------------------------------------------

def trained_downsampled(experiment):
    """Whether a run trained on 1:1 pixels, as run.py decides it (run.downsamples): not the U-Net, nor `balance: false`."""
    return downsamples(experiment)


def training_burned_shares(run_dir):
    """Each round's burned share of its training pixels before downsampling: repeat, fold, training_burned_share.

    Every pool pixel is validated once per repeat, so one start's validation
    predictions (ensemble_predictions.parquet) hold every pool pixel's label;
    a round's training pixels are its repeat's other three folds.
    """
    labels = pd.read_parquet(run_dir / "ensemble_predictions.parquet", columns=["repeat", "fold", "label"],
                             filters=[("start", "==", 1)])
    rows = []
    for (repeat, fold), _ in labels.groupby(["repeat", "fold"]):
        in_repeat = labels[labels["repeat"] == repeat]
        rows.append({"repeat": repeat, "fold": fold,
                     "training_burned_share": in_repeat.loc[in_repeat["fold"] != fold, "label"].mean()})
    return pd.DataFrame(rows)


def out_of_fold_predictions(name, runs_dir=RUNS, experiments_dir=EXPERIMENTS):
    """Every pool pixel's ensemble prediction, once per repeat, from the round that didn't train on it; calibrated.

    In one repeat every pool pixel is validated once, by the round whose
    validation fold holds it, so the four rounds together make a complete map
    of predictions that no model trained on: out-of-fold predictions (like
    caret's saved resampling predictions). The 5 starts are averaged (the
    ensemble), and `calibrated` undoes downsampling with the round's own
    training share (train/calibration.py), or equals `probability` for a run
    trained at the real share (the U-Net). The test set is not read.
    Rows: repeat, fold, cell_id, half, label, probability,
    training_burned_share, calibrated.
    """
    run_dir = runs_dir / name
    experiment, _ = load_experiment(name, experiments_dir)
    modified = (run_dir / "ensemble_predictions.parquet").stat().st_mtime
    # A copy, so a caller that changes its table can't change the cached one
    return _read_out_of_fold(run_dir, modified, trained_downsampled(experiment)).copy()


@functools.lru_cache(maxsize=8)
def _read_out_of_fold(run_dir, modified, downsampled):
    """out_of_fold_predictions' reading, kept for reuse: the report asks for the same run in several places.

    `modified` (the file's time) is only part of the cache's key, so a file
    that changed is read again. Like memoise::memoise() in R.
    """
    predictions = pd.read_parquet(run_dir / "ensemble_predictions.parquet")
    # The ensemble's prediction: the mean of the starts, pixel by pixel
    pixels = predictions.groupby(["repeat", "fold", "cell_id"], as_index=False).agg(
        label=("label", "first"), probability=("probability", "mean"))
    halves = pd.read_parquet(run_dir / "folds.parquet", columns=["repeat", "cell_id", "half"])
    pixels = pixels.merge(halves, on=["repeat", "cell_id"]).merge(training_burned_shares(run_dir),
                                                                  on=["repeat", "fold"])
    probabilities = pixels["probability"].to_numpy()
    pixels["calibrated"] = (undo_downsampling(probabilities, pixels["training_burned_share"].to_numpy())
                            if downsampled else probabilities)
    return pixels


def calibrated_ensemble(name, runs_dir=RUNS, experiments_dir=EXPERIMENTS):
    """An ensemble's probability level before and after the fixed correction, in cross-validation and on the test set.

    Cross-validation: each fold's 5 starts averaged, scored on half 2, the
    mean over the folds; each fold corrected with its own round's training
    share (out_of_fold_predictions). Test set: the average of all the models,
    corrected with the mean training share over the rounds (they span about
    16% to 17%, so the choice moves a probability of 0.5 by less than 0.01).
    A run that didn't downsample (the U-Net) is left as it is: corrected
    equals as trained. Returns one row per place ("cross-validation",
    "test set"): burned share, and mean probability, Brier skill score and
    log loss as trained and corrected.
    """
    run_dir = runs_dir / name
    experiment, _ = load_experiment(name, experiments_dir)
    pixels = out_of_fold_predictions(name, runs_dir, experiments_dir)
    scoring = pixels[pixels["half"] == 2]

    def scores(labels, probabilities, corrected):
        before, after = compute_metrics(labels, probabilities), compute_metrics(labels, corrected)
        return {"burned_share": before["burned_share"],
                "mean_probability": np.mean(probabilities), "mean_probability_corrected": np.mean(corrected),
                **{f"{key}{suffix}": metrics[key] for key in ("brier_skill_score", "log_loss")
                   for suffix, metrics in (("", before), ("_corrected", after))}}

    folds = pd.DataFrame([scores(rows["label"].to_numpy(), rows["probability"].to_numpy(),
                                 rows["calibrated"].to_numpy())
                          for _, rows in scoring.groupby(["repeat", "fold"])])
    test = pd.read_parquet(run_dir / "ensemble_test_predictions.parquet", columns=["label", "probability"])
    test_probabilities = test["probability"].to_numpy()
    mean_share = pixels.groupby(["repeat", "fold"])["training_burned_share"].first().mean()
    test_corrected = (undo_downsampling(test_probabilities, mean_share) if trained_downsampled(experiment)
                      else test_probabilities)
    return pd.DataFrame([{"place": "cross-validation", **folds.mean().to_dict()},
                         {"place": "test set", **scores(test["label"].to_numpy(), test_probabilities,
                                                        test_corrected)}])


# ---------------------------------------------------------------------------
# Thresholds: yes/no maps from the calibrated probabilities (train/thresholds.py)
# ---------------------------------------------------------------------------

def threshold_rules_table(name, cost_ratio=4, runs_dir=RUNS, experiments_dir=EXPERIMENTS):
    """The threshold rules on an ensemble's calibrated validation predictions: chosen on half 1, scored on half 2.

    All folds of all repeats pooled; the test set is not read. One row per
    rule: threshold, and what it flags on half 2 (threshold_rules).
    """
    pixels = out_of_fold_predictions(name, runs_dir, experiments_dir)
    choose, score = pixels[pixels["half"] == 1], pixels[pixels["half"] == 2]
    return threshold_rules(choose["label"], choose["calibrated"], score["label"], score["calibrated"], cost_ratio)


def chosen_threshold(name, rule, cost_ratio=4, runs_dir=RUNS, experiments_dir=EXPERIMENTS):
    """One rule's threshold for an ensemble, chosen on half 1 as threshold_rules_table chooses it."""
    pixels = out_of_fold_predictions(name, runs_dir, experiments_dir)
    choose = pixels[pixels["half"] == 1]
    return choose_threshold(choose["label"], choose["calibrated"], rule, cost_ratio)


def paired_differences(fold_scores, reference):
    """Each model's score minus the reference model's, on the same fold of the same repeat.

    A hard place is hard for every model, so the fold-to-fold spread moves
    all the scores together; the difference on the same pixels leaves the
    model's own part, like the differences of a paired t-test.
    fold_scores: chosen_fold_scores(); reference: an architecture name
    ("FeedforwardTwo"). Rows: model (all but the reference), repeat, fold,
    difference (above 0: better than the reference on that fold).
    """
    # One column per model, one row per repeat x fold, like tidyr::pivot_wider();
    # pivot() refuses a model with two scores on one fold
    wide = fold_scores.pivot(index=["repeat", "fold"], columns="model", values="score")
    differences = wide.drop(columns=reference).sub(wide[reference], axis=0)
    # Back to one row per model x fold, like tidyr::pivot_longer()
    return differences.reset_index().melt(id_vars=["repeat", "fold"], var_name="model", value_name="difference")
