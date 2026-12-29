"""Blocks of markdown for the reports' `#| output: asis` chunks.

Each function prints markdown (headings, sentences, HTML tables) and shows
figures; Quarto turns what is printed into the page. A heading printed
inside a `::: {.panel-tabset}` div of the report becomes a tab. The numbers
come from edf_dnn.report.runs and the figures from edf_dnn.report.figures,
so re-rendering a report updates everything from runs/.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from edf_dnn.report import figures
from edf_dnn.report.runs import (EXPERIMENTS, EXPLORE, GLOSSARY, METRIC_LABELS, PERFECT_SCORES, RUNS,
                                 best_finished_run, calibrated_ensemble, calibration_table, chosen_fold_scores,
                                 chosen_setting, chosen_threshold, out_of_fold_predictions, threshold_rules_table,
                                 trained_downsampled,
                                 confusion_counts, describe_setting, expected_trainings, fold_table, has_ensemble,
                                 hyperparameter_names, load_experiment, metric_table, no_skill_scores,
                                 paired_differences, ranked_settings, read_glossary, repeat_offsets_km, run_record,
                                 run_status, same_data_file, same_split, searched_and_fixed, threshold_sweep)
from edf_dnn.train.run import grid_settings, new_model, uses_tiles
from edf_dnn.train.thresholds import flagged, outcomes

# The glossary row behind each metric tab (docs/glossary.md's term column)
METRIC_GLOSSARY_TERMS = {
    "confusion_matrix": "Confusion matrix",
    "roc_auc": "ROC AUC (area under the receiver operating characteristic curve)",
    "average_precision": "Average precision (PR AUC: area under the precision-recall curve)",
    "recall": "Recall (sensitivity)",
    "specificity": "Specificity",
    "precision": "Precision",
    "true_skill_statistic": "True skill statistic (TSS)",
    "brier_skill_score": "Brier skill score",
    "log_loss": "Log loss",
    "calibration": "Calibration",
}
THRESHOLD_METRICS = ["recall", "specificity", "precision", "true_skill_statistic"]
# Under the maps of out-of-fold predictions: why they show straight lines
SEAMS = ("Straight seams can follow the 200 km block edges: neighbouring blocks are predicted by different "
         "rounds' models. The future maps will average all 60 models, so they won't have them.")


def html_table(frame):
    """A data frame as an HTML table in the page's (Bootstrap) style."""
    return frame.to_html(index=False, border=0, classes="table table-sm table-striped", escape=False)


def show(figure):
    """Show a figure in the page, then close it (else Jupyter shows it a second time at the chunk's end)."""
    display(figure)
    plt.close(figure)
    print("\n")


def print_glossary(terms, glossary_path=GLOSSARY):
    """The glossary's rows for these terms, as a markdown table (term, plain meaning, R / stats analogy).

    Read from docs/glossary.md, so a report and the glossary never define a
    term two ways. Stops with an error if a term is not there (renamed?).
    """
    glossary = read_glossary(glossary_path)
    missing = [term for term in terms if term not in glossary]
    if missing:
        raise ValueError(f"Not in {glossary_path.name} (renamed?): {missing}")
    print("| Term | Plain meaning | R / stats analogy |\n|---|---|---|")
    for term in terms:
        term_cell, meaning, _, analogy = glossary[term]
        print(f"| {term_cell} | {meaning} | {analogy} |")


# The settings that change a model's number of weights, as the model
# description names them
MODEL_SIZE_LABELS = {"hidden_size": "hidden size", "patch_size": "patch", "base_maps": "base maps",
                     "levels": "levels"}


def print_model_structures(names, experiments_dir=EXPERIMENTS):
    """One tab per experiment: its grid, fixed settings, size in learned weights, and the model as PyTorch prints it."""
    for name in names:
        experiment, data = load_experiment(name, experiments_dir)
        settings = grid_settings(experiment)
        hyperparameters = list(settings[0])
        print(f"#### {experiment['model']['architecture']}\n")
        print(f"`configs/experiments/{name}.yaml`: {len(settings)} settings × {data['n_folds']} folds × "
              f"{data['n_repeats']} repeats = {expected_trainings(experiment, data)} trainings.\n")
        print(html_table(pd.DataFrame([
            {"hyperparameter": key.replace("_", " "),
             "values searched": ", ".join(f"{value:g}" for value in sorted({setting[key] for setting in settings}))}
            for key in hyperparameters])) + "\n")
        training = experiment["training"]
        # The U-Net's batches are counted in cells of its tiles (run.make_loader)
        batch_unit = " cells" if uses_tiles(experiment) else ""
        print(f"Fixed: batch size {training['batch_size']}{batch_unit}, at most {training['max_epochs']} epochs, "
              f"patience {training['patience']}, optimizer AdamW "
              f"({'weight decay as searched' if 'weight_decay' in training else 'weight decay 0, i.e. Adam'}).\n")
        # Learned weights by the settings that set them (hidden size, and patch
        # size for a CNN; base maps for the U-Net, whose tile size changes no
        # weight), counted on the models run.py builds
        size_names = [name for name in MODEL_SIZE_LABELS if name in settings[0]]
        sizes = {}
        for setting in settings:
            size = tuple(setting[name] for name in size_names)
            if size not in sizes:
                model = new_model(setting, experiment, data, "cpu")[0]
                sizes[size] = sum(parameter.numel() for parameter in model.parameters())
        print("Learned weights: " + "; ".join(
            f"{count:,} at " + ", ".join(f"{MODEL_SIZE_LABELS[name]} {value}" for name, value in zip(size_names, size))
            for size, count in sizes.items()) + ".\n")
        print("```\n" + str(new_model(settings[0], experiment, data, "cpu")[0]) + "\n```\n")
        print(f"Printed at the first setting ({describe_setting(settings[0], hyperparameters)}). PyTorch lists "
              f"the layers in the order they are defined, not the order they run: that order is in the "
              f"model's `forward()`, and in the figures.\n")


def print_fold_maps(splits, folds, data):
    """One tab per repeat: the maps of its rounds."""
    for repeat, offset_km in enumerate(repeat_offsets_km(data), start=1):
        print(f"#### Repeat {repeat}: grid shifted {offset_km:.0f} km\n")
        show(figures.fold_maps(splits, folds, data, repeat))


def print_fold_table(folds, cv_folds, data):
    """The fold table (fold_table) with readable columns."""
    table = fold_table(folds, cv_folds)
    offsets_km = repeat_offsets_km(data)
    print(html_table(pd.DataFrame({
        "repeat": table["repeat"],
        "grid shift (km)": table["repeat"].map(lambda repeat: f"{offsets_km[repeat - 1]:.0f}"),
        "fold": table["fold"],
        "blocks": table["blocks"],
        "pixels": table["pixels"].map("{:,}".format),
        "half 1 pixels": table["half_1_pixels"].map("{:,}".format),
        "half 2 pixels": table["half_2_pixels"].map("{:,}".format),
        "half 2 burned": table["half_2_burned_share"].map("{:.1%}".format),
        "median distance to training (km)": table["median_distance_km"].map("{:.0f}".format),
    })) + "\n")


def print_split_checks(names, reference_folds, reference_run_dir, runs_dir=RUNS, explore_dir=EXPLORE):
    """One sentence: did every run that has started use these folds, and the data file explored?"""
    checks = same_split(names, reference_folds, runs_dir)
    print("Every run so far used these folds: "
          + ", ".join(f"`{name}` {'yes' if same else '**no**'}" for name, same in checks.items())
          + ". The runs read the data file the explore summary describes: "
          + ("yes" if same_data_file(reference_run_dir, explore_dir) else "**no**") + ".\n")


# ---------------------------------------------------------------------------
# One run's results, piece by piece: the report calls the pieces it wants.
# Each takes the run's name (a config in configs/experiments/) and can be
# called on its own; before the run has started, each says so in one line.
# ---------------------------------------------------------------------------

def run_has_started(name, runs_dir=RUNS):
    """Whether a run has cross-validation records yet; if not, says so in the page."""
    if run_status(runs_dir / name) == "not started":
        print(f"`{name}` has not started yet: nothing to show.\n")
        return False
    return True


def print_run_status(name, runs_dir=RUNS, experiments_dir=EXPERIMENTS):
    """A run's tab heading (#### architecture) and progress: trainings done, hours, commit, finished or not."""
    experiment, data = load_experiment(name, experiments_dir)
    run_dir = runs_dir / name
    print(f"#### {experiment['model']['architecture']}\n")
    status = run_status(run_dir)
    if status == "not started":
        print(f"Not started yet: no `runs/{name}/cv_folds.csv`.\n")
        return
    cv_folds = pd.read_csv(run_dir / "cv_folds.csv")
    record = run_record(run_dir)
    print(f"{len(cv_folds)} of {expected_trainings(experiment, data)} trainings, "
          f"{cv_folds['minutes'].sum() / 60:.1f} hours of training; code at commit `{record['commit'][:7]}` "
          f"(uncommitted changes: {record['uncommitted changes']}). "
          + ("Cross-validation, final model and test set done.\n" if status == "done" else
             "**Still running**: so far the settings have different numbers of folds done, so this ranking "
             "will change.\n"))


def print_settings_ranking(name, top=None, runs_dir=RUNS, experiments_dir=EXPERIMENTS):
    """The settings ranked by mean half-2 ROC AUC, best first: all of them, or only the `top` few.

    The same score columns for every model; one column per hyperparameter
    the grid varies, and those it holds at one value named above the table
    (read from the config, so they stay right when a grid changes). "folds
    done" only while cross-validation is still running.
    """
    if not run_has_started(name, runs_dir):
        return
    experiment, data = load_experiment(name, experiments_dir)
    searched, fixed = searched_and_fixed(experiment)
    ranked = ranked_settings(runs_dir / name)
    if fixed:
        print("Held at one value in this grid: "
              + ", ".join(f"{hyperparameter.replace('_', ' ')} {value:g}" for hyperparameter, value in fixed.items())
              + ".\n")
    if top is not None and top < len(ranked):
        print(f"The {top} best of {len(ranked)} settings (all of them: `runs/{name}/cv_results.csv`).\n")
    folds_per_setting = data["n_folds"] * data["n_repeats"]
    still_running = (ranked["folds_done"] < folds_per_setting).any()
    if top is not None:
        ranked = ranked.head(top)   # already sorted best first, like head() in R

    table = pd.DataFrame({"rank": ranked["rank"], "setting": ranked["setting"]})
    for hyperparameter in searched:
        table[hyperparameter.replace("_", " ")] = ranked[hyperparameter].map("{:g}".format)
    if still_running:
        table["folds done"] = ranked["folds_done"]
    table["best epoch (median)"] = ranked["best_epoch_median"].map("{:g}".format)
    table["ROC AUC, half 2 (mean ± SD)"] = [f"{mean:.3f} ± {sd:.3f}" if pd.notna(sd) else f"{mean:.3f}"
                                            for mean, sd in zip(ranked["validation_roc_auc_mean"],
                                                                ranked["validation_roc_auc_sd"])]
    table["average precision, half 2"] = ranked["validation_average_precision_mean"].map("{:.3f}".format)
    print(html_table(table) + "\n")


def print_settings_vs_places(name, runs_dir=RUNS):
    """Figure: every training's half-2 ROC AUC, all settings in rank order (do settings or places matter more?)."""
    if not run_has_started(name, runs_dir):
        return
    run_dir = runs_dir / name
    show(figures.settings_vs_places(pd.read_csv(run_dir / "cv_folds.csv"), ranked_settings(run_dir)))


def print_learning_curves(name, runs_dir=RUNS, experiments_dir=EXPERIMENTS):
    """Figure: the best setting's (rank 1, the final model's) training loss and half-1 ROC AUC by epoch, every fold."""
    if not run_has_started(name, runs_dir):
        return
    experiment, _ = load_experiment(name, experiments_dir)
    run_dir = runs_dir / name
    show(figures.learning_curves(pd.read_csv(run_dir / "cv_history.csv"), pd.read_csv(run_dir / "cv_folds.csv"),
                                 ranked_settings(run_dir).iloc[0], hyperparameter_names(experiment)))


def print_learning_curves_by_rate(name, runs_dir=RUNS, experiments_dir=EXPERIMENTS):
    """Figure: half-1 ROC AUC by epoch for each learning rate's best setting (smaller steps need more epochs)."""
    if not run_has_started(name, runs_dir):
        return
    experiment, _ = load_experiment(name, experiments_dir)
    run_dir = runs_dir / name
    show(figures.learning_curves_by_rate(pd.read_csv(run_dir / "cv_history.csv"),
                                         pd.read_csv(run_dir / "cv_folds.csv"), ranked_settings(run_dir),
                                         hyperparameter_names(experiment)))


def print_final_model(name, runs_dir=RUNS, experiments_dir=EXPERIMENTS):
    """The final model (the best setting, trained on the whole pool) and its test-set scores beside cross-validation's."""
    if not run_has_started(name, runs_dir):
        return
    run_dir = runs_dir / name
    if run_status(run_dir) != "done":
        print("Final model: not trained yet (cross-validation is still running).\n")
        return
    experiment, _ = load_experiment(name, experiments_dir)
    hyperparameters = hyperparameter_names(experiment)
    test_results, chosen = chosen_setting(run_dir)
    # As run.py decides it: the U-Net (whole tiles) and `balance: false` runs aren't downsampled
    balancing = ("downsampled 1:1" if trained_downsampled(experiment)
                 else "not balanced (whole tiles)" if uses_tiles(experiment) else "not balanced")
    print(f"Final model: setting {int(test_results['setting'])} ({describe_setting(chosen, hyperparameters)}), "
          f"trained {int(test_results['epochs'])} epochs (the median best epoch) on the whole pool, {balancing}. "
          f"Test set: {test_results['test_burned_share']:.1%} burned. Recall, specificity, precision and "
          f"TSS at the threshold 0.5; every metric has its own tab under Metrics.\n")
    print(html_table(pd.DataFrame({
        "metric": list(METRIC_LABELS.values()),
        "test set": [f"{test_results['test_' + key]:.3f}" for key in METRIC_LABELS],
        "cross-validation, half 2 (mean)": [f"{chosen['validation_' + key + '_mean']:.3f}" for key in METRIC_LABELS],
    })) + "\n")


def print_run_results(name, runs_dir=RUNS, experiments_dir=EXPERIMENTS):
    """Every piece above, in order: status, all settings ranked, the three figures, the final model once done."""
    print_run_status(name, runs_dir, experiments_dir)
    if run_status(runs_dir / name) == "not started":
        return   # the status line has said so; the pieces would only repeat it
    print_settings_ranking(name, runs_dir=runs_dir, experiments_dir=experiments_dir)
    print_settings_vs_places(name, runs_dir)
    print_learning_curves(name, runs_dir, experiments_dir)
    print_learning_curves_by_rate(name, runs_dir, experiments_dir)
    if run_status(runs_dir / name) == "done":
        print_final_model(name, runs_dir, experiments_dir)


def print_comparison(names, runs_dir=RUNS, experiments_dir=EXPERIMENTS):
    """One row per run: its status, chosen setting, final model's epochs, cross-validation and test scores (once done).

    The mean predicted probability on the test set, beside its burned share,
    shows the level of a model's probabilities, which the ranking scores
    (ROC AUC, average precision) can't see: after 1:1 training they run high.
    """
    rows = []
    for name in names:
        experiment, _ = load_experiment(name, experiments_dir)
        row = {"model": experiment["model"]["architecture"], "status": run_status(runs_dir / name)}
        if row["status"] == "done":
            test_results, chosen = chosen_setting(runs_dir / name)
            probabilities = pd.read_parquet(runs_dir / name / "test_predictions.parquet", columns=["probability"])
            row.update({
                "chosen setting": describe_setting(chosen, hyperparameter_names(experiment)),
                "final model epochs": str(int(test_results["epochs"])),
                "cross-validation ROC AUC, half 2": (f"{chosen['validation_roc_auc_mean']:.3f} ± "
                                                     f"{chosen['validation_roc_auc_sd']:.3f}"),
                "test ROC AUC": f"{test_results['test_roc_auc']:.3f}",
                "test average precision": f"{test_results['test_average_precision']:.3f}",
                "test mean probability (burned share)": (f"{probabilities['probability'].mean():.2f} "
                                                         f"({test_results['test_burned_share']:.2f})"),
                "test Brier skill score": f"{test_results['test_brier_skill_score']:.3f}",
            })
        rows.append(row)
    print(html_table(pd.DataFrame(rows).fillna("")) + "\n")


def print_fold_comparison(names, reference, metric="roc_auc", runs_dir=RUNS, experiments_dir=EXPERIMENTS,
                          ensemble=False):
    """The finished models fold by fold: their scores on the same folds, then each one's difference from the reference.

    reference: an architecture name ("FeedforwardTwo"), the model the others
    are measured against. ensemble: True to compare step (d)'s ensembles
    (each fold: the average of its starts; test: the average of all the
    models) instead of the grid search's single trainings and final models.
    """
    fold_scores = chosen_fold_scores(names, metric, runs_dir, experiments_dir, ensemble=ensemble)
    if fold_scores.empty:
        print("No run has finished yet: the figures appear once one has.\n")
        return
    metric_rows = metric_table(names, metric, runs_dir, experiments_dir, ensemble=ensemble)
    test_label = "test set (ensemble)" if ensemble else "test set (final model)"
    show(figures.fold_scores_by_model(fold_scores, metric_rows, metric, test_label))
    if reference not in set(fold_scores["model"]) or fold_scores["model"].nunique() < 2:
        print(f"{reference} and at least one other model must finish before they can be compared.\n")
        return
    differences = paired_differences(fold_scores, reference)
    order = [model for model in metric_rows["model"] if model != reference]
    show(figures.paired_differences_figure(differences, reference, metric, order))


def print_ensemble(names, runs_dir=RUNS, experiments_dir=EXPERIMENTS):
    """One row per run: its single model beside its ensemble (step d), in cross-validation and on the test set.

    Single model: in cross-validation, the grid search's one training per
    fold; on the test set, the final model (step c). Ensemble: the chosen
    setting trained from several random starts on every fold, each stopped
    early on its own half 1; in cross-validation each fold's starts are
    averaged, on the test set all the models are. Each cell reads
    "single → ensemble". The mean probability, beside the burned share,
    shows the level of the probabilities, which ROC AUC can't see.
    """
    rows, ensemble_results = [], None
    for name in names:
        run_dir = runs_dir / name
        architecture = load_experiment(name, experiments_dir)[0]["model"]["architecture"]
        if run_status(run_dir) != "done" or not has_ensemble(run_dir):
            rows.append({"model": architecture, "ensemble": "not finished yet"})
            continue
        test_results, chosen = chosen_setting(run_dir)
        ensemble_results = pd.read_csv(run_dir / "ensemble_test_results.csv").iloc[0]
        ensemble_folds = pd.read_csv(run_dir / "ensemble_results.csv")
        single_mean = pd.read_parquet(run_dir / "test_predictions.parquet", columns=["probability"])["probability"]
        ensemble_mean = pd.read_parquet(run_dir / "ensemble_test_predictions.parquet",
                                        columns=["probability"])["probability"]
        rows.append({
            "model": architecture,
            "ensemble": f"{int(ensemble_results['n_models'])} models",
            "cross-validation ROC AUC, half 2": (f"{chosen['validation_roc_auc_mean']:.3f} → "
                                                 f"{ensemble_folds['validation_roc_auc'].mean():.3f}"),
            "test ROC AUC": f"{test_results['test_roc_auc']:.3f} → {ensemble_results['test_roc_auc']:.3f}",
            "test average precision": (f"{test_results['test_average_precision']:.3f} → "
                                       f"{ensemble_results['test_average_precision']:.3f}"),
            "test Brier skill score": (f"{test_results['test_brier_skill_score']:.3f} → "
                                       f"{ensemble_results['test_brier_skill_score']:.3f}"),
            "test mean probability": f"{single_mean.mean():.2f} → {ensemble_mean.mean():.2f}",
        })
    if ensemble_results is not None:
        print(f"Each cell: single model → ensemble. Ensembles average {int(ensemble_results['n_starts'])} random "
              f"starts on every fold of every repeat; the test set is {ensemble_results['test_burned_share']:.1%} "
              f"burned, so a calibrated model's mean probability is about {ensemble_results['test_burned_share']:.2f}."
              "\n")
    print(html_table(pd.DataFrame(rows).fillna("")) + "\n")


def print_calibration(names, runs_dir=RUNS, experiments_dir=EXPERIMENTS):
    """One row per ensemble: its probability level before and after the fixed correction for downsampling.

    Cells read "as trained → corrected"; a model trained at the real burned
    share (the U-Net) is shown once, uncorrected. Cross-validation: half 2,
    the mean over the folds; test set: the ensemble's average of all its
    models (calibrated_ensemble). The burned share is in brackets beside the
    mean probability: a calibrated model's mean probability matches it.
    """
    rows = []
    for name in names:
        run_dir = runs_dir / name
        experiment, _ = load_experiment(name, experiments_dir)
        architecture = experiment["model"]["architecture"]
        if run_status(run_dir) != "done" or not has_ensemble(run_dir):
            rows.append({"model": architecture, "correction": "ensemble not finished yet"})
            continue
        downsampled = trained_downsampled(experiment)
        places = calibrated_ensemble(name, runs_dir, experiments_dir).set_index("place")

        def cell(place, key, share=False):
            values = places.loc[place]
            text = (f"{values[key]:.3f} → {values[key + '_corrected']:.3f}" if downsampled
                    else f"{values[key]:.3f}")
            return text + (f" ({values['burned_share']:.3f})" if share else "")

        rows.append({
            "model": architecture,
            "correction": "fixed (trained 1:1)" if downsampled else "none (trained at the real share)",
            "cross-validation mean probability (burned share)": cell("cross-validation", "mean_probability", True),
            "cross-validation Brier skill score": cell("cross-validation", "brier_skill_score"),
            "test mean probability (burned share)": cell("test set", "mean_probability", True),
            "test Brier skill score": cell("test set", "brier_skill_score"),
            "test log loss": cell("test set", "log_loss"),
        })
    print("Each cell: as trained → after the fixed correction for downsampling (`train/calibration.py`). "
          "Ranking scores (ROC AUC, average precision) don't change. Cross-validation: the ensembles' half 2, "
          "mean over the 12 folds; test set: the ensembles.\n")
    print(html_table(pd.DataFrame(rows).fillna("")) + "\n")



def print_threshold_rules(names, cost_ratio=4, runs_dir=RUNS, experiments_dir=EXPERIMENTS):
    """One row per ensemble and threshold rule: the threshold, chosen on half 1, and what it flags on half 2.

    Calibrated ensembles (out_of_fold_predictions), all folds of all repeats
    pooled; validation pixels only, the test set isn't read. The rules:
    train/thresholds.py; reports/modelling_process.qmd, "From probabilities to maps".
    """
    rows = []
    for name in names:
        experiment, _ = load_experiment(name, experiments_dir)
        architecture = experiment["model"]["architecture"]
        if run_status(runs_dir / name) != "done" or not has_ensemble(runs_dir / name):
            rows.append({"model": architecture, "rule": "ensemble not finished yet"})
            continue
        for rule in threshold_rules_table(name, cost_ratio, runs_dir, experiments_dir).itertuples():
            rows.append({"model": architecture, "rule": rule.rule, "threshold": f"{rule.threshold:.3f}",
                         "cells flagged": f"{rule.flagged_share:.0%}",
                         "burned cells caught (recall)": f"{rule.recall:.0%}",
                         "flagged cells that burned (precision)": f"{rule.precision:.0%}",
                         "TSS": f"{rule.true_skill_statistic:.2f}"})
    print("Calibrated ensembles. Each threshold is chosen on half 1 of the 12 folds (pooled) and scored on half 2 "
          "(validation pixels only). A cell is flagged when its probability is above the threshold.\n")
    print(html_table(pd.DataFrame(rows).fillna("")) + "\n")


def _out_of_fold_maps(names, repeat, runs_dir, experiments_dir):
    """For the maps: {name: (architecture, one repeat's out-of-fold pixels indexed by cell_id)} of the finished
    ensembles, the architectures still waiting, and the data config (its grid)."""
    models, waiting, data = {}, [], None
    for name in names:
        experiment, data = load_experiment(name, experiments_dir)
        architecture = experiment["model"]["architecture"]
        if run_status(runs_dir / name) != "done" or not has_ensemble(runs_dir / name):
            waiting.append(architecture)
            continue
        pixels = out_of_fold_predictions(name, runs_dir, experiments_dir)
        models[name] = (architecture, pixels[pixels["repeat"] == repeat].set_index("cell_id"))
    if waiting:
        print(f"Ensemble not finished yet, so not mapped: {', '.join(waiting)}.\n")
    return models, data


def print_probability_maps(names, repeat=1, classes=None, vmax=0.6, window=None, runs_dir=RUNS,
                           experiments_dir=EXPERIMENTS):
    """The calibrated ensembles' burn probability, one map each, beside a map of what burned.

    One repeat's out-of-fold predictions: every pool pixel, predicted by the
    round that didn't train on it (out_of_fold_predictions); the test
    blocks stay blank. classes, vmax, window: figures.probability_map
    (window in km, e.g. (-2400, -2100, 1900, 2200)).
    """
    models, data = _out_of_fold_maps(names, repeat, runs_dir, experiments_dir)
    if not models:
        return
    first_pixels = next(iter(models.values()))[1]
    panels = {"burned 2010-2024": first_pixels["label"],
              **{architecture: pixels["calibrated"] for architecture, pixels in models.values()}}
    print(f"Calibrated burn probability. Repeat {repeat}'s validation predictions: each pixel predicted by the "
          f"round that didn't train on it; the test blocks are blank. {SEAMS}\n")
    show(figures.probability_map(panels, data["grid"], classes, vmax, window))


def print_outcome_maps(names, rule="as many as burned", cost_ratio=4, repeat=1, window=None, runs_dir=RUNS,
                       experiments_dir=EXPERIMENTS):
    """Where each ensemble's yes/no map is right and wrong, at one rule's threshold, chosen on half 1.

    rule: one of train/thresholds.py's RULES ("as many as burned" makes every
    model flag the right number of cells, so the map shows only whether they
    are the right ones). Mapped on one repeat's out-of-fold predictions, as
    print_probability_maps; window: figures.outcome_map.
    """
    models, data = _out_of_fold_maps(names, repeat, runs_dir, experiments_dir)
    if not models:
        return
    panels = {}
    for name, (architecture, pixels) in models.items():
        threshold = chosen_threshold(name, rule, cost_ratio, runs_dir, experiments_dir)
        panels[f"{architecture} (threshold {threshold:.3f})"] = pd.Series(
            outcomes(pixels["label"], flagged(pixels["calibrated"], threshold)), index=pixels.index)
    rule_text = f"cost ratio {cost_ratio:g}" if rule == "cost ratio" else rule
    print(f"Yes/no maps at the threshold rule \"{rule_text}\", each model's threshold chosen on half 1 (all folds "
          f"pooled), mapped on repeat {repeat}'s validation predictions. The shares under each title count every "
          f"cell mapped, not only the window shown. {SEAMS}\n")
    show(figures.outcome_map(panels, data["grid"], window))


def print_metric(metric, names, runs_dir=RUNS, experiments_dir=EXPERIMENTS, glossary_path=GLOSSARY, threshold=0.5,
                 illustrated=None):
    """One metric's tab: its glossary definition, perfect and no-skill values, a figure, and every finished model.

    metric      : a key of METRIC_GLOSSARY_TERMS
    illustrated : the run whose final model the figure shows, on its test set
                  ("mlp_two_layer"); None for the finished run that scored
                  best in cross-validation (best_finished_run)
    """
    glossary = read_glossary(glossary_path)
    term = METRIC_GLOSSARY_TERMS[metric]
    print(f"*{term}* (glossary): {glossary[term][1]}\n")
    # Why this run: named by the report, or the best in cross-validation (never
    # the best on the test set, so the test set only ever scores)
    reason = "the model chosen for the figures" if illustrated else "the best finished model in cross-validation"
    if illustrated is None:
        illustrated = best_finished_run(names, runs_dir)
        if illustrated is None:
            print("No run has finished yet: the figure and table appear once one has.\n")
            return
    elif run_status(runs_dir / illustrated) != "done":
        print(f"`{illustrated}` has not finished yet: the figure and table appear once it has.\n")
        return
    experiment, _ = load_experiment(illustrated, experiments_dir)
    test_results, _ = chosen_setting(runs_dir / illustrated)
    predictions = pd.read_parquet(runs_dir / illustrated / "test_predictions.parquet")
    labels, probabilities = predictions["label"].to_numpy(), predictions["probability"].to_numpy()
    burned_share = labels.mean()

    if metric in PERFECT_SCORES:
        no_skill = no_skill_scores(burned_share).get(metric)
        no_skill_text = (f"{no_skill:.3f}" if no_skill is not None
                         else "no single value (it depends on how many pixels are flagged)")
        print(f"Perfect: {PERFECT_SCORES[metric]:g}. No skill: {no_skill_text}, on the test set's "
              f"{burned_share:.1%} burned." + (f" At the threshold {threshold:g}." if metric in THRESHOLD_METRICS
                                               else "") + "\n")
    if metric == "brier_skill_score":
        print(f"The Brier score itself: {test_results['test_brier']:.3f}, against "
              f"{burned_share * (1 - burned_share):.3f} for always predicting the burned share.\n")
    print(f"Figure: {experiment['model']['architecture']}'s final model on the test set "
          f"({len(labels):,} pixels), {reason}.\n")

    if metric == "confusion_matrix":
        show(figures.confusion_matrix_figure(confusion_counts(labels, probabilities, threshold)))
    elif metric == "roc_auc":
        show(figures.roc_figure(labels, probabilities, threshold))
    elif metric == "average_precision":
        show(figures.precision_recall_figure(labels, probabilities, threshold))
    elif metric in THRESHOLD_METRICS:
        show(figures.threshold_figure(threshold_sweep(labels, probabilities), metric, threshold))
    elif metric in ("brier_skill_score", "calibration"):
        show(figures.calibration_figure(calibration_table(labels, probabilities), labels, probabilities))
    elif metric == "log_loss":
        show(figures.log_loss_figure(test_results["test_log_loss"], no_skill_scores(burned_share)["log_loss"]))

    # The table: every finished model
    if metric == "confusion_matrix":
        rows = []
        for name in names:
            if run_status(runs_dir / name) == "done":
                run_predictions = pd.read_parquet(runs_dir / name / "test_predictions.parquet")
                counts = confusion_counts(run_predictions["label"], run_predictions["probability"], threshold)
                rows.append({"model": load_experiment(name, experiments_dir)[0]["model"]["architecture"],
                             **{key.replace("_", " "): f"{count:,}" for key, count in counts.items()}})
        print(html_table(pd.DataFrame(rows)) + "\n")
    elif metric == "calibration":
        table = calibration_table(labels, probabilities)
        print(html_table(pd.DataFrame({"mean predicted probability": table["predicted"].map("{:.3f}".format),
                                       "share that burned": table["observed"].map("{:.3f}".format),
                                       "pixels": table["pixels"].map("{:,}".format)})) + "\n")
    else:
        table = metric_table(names, metric, runs_dir, experiments_dir)
        print(html_table(pd.DataFrame({
            "model": table["model"],
            "cross-validation, half 2 (mean ± SD)": [f"{mean:.3f} ± {sd:.3f}" for mean, sd in
                                                     zip(table["cross_validation_mean"], table["cross_validation_sd"])],
            "test set": table["test"].map("{:.3f}".format),
            "no skill (test set)": table["no_skill_test"].map(lambda value: "–" if np.isnan(value) else f"{value:.3f}"),
        })) + "\n")
