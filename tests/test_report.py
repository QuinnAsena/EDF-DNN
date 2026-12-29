"""The report package (edf_dnn.report) on a tiny made-up run folder.

The run folder imitates what run.py writes for configs/experiments/mlp_single.yaml
(two settings, one repeat, two folds), with random predictions that carry
some signal. The metric functions are checked against compute_metrics, so
the report can never define a metric differently from the run folders.
"""

import matplotlib

matplotlib.use("Agg")   # draw without a screen

import os
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from edf_dnn.report import figures, sections
from edf_dnn.report.runs import (METRIC_LABELS, best_finished_run, calibrated_ensemble, calibration_table,
                                 chosen_fold_scores, chosen_setting, chosen_threshold, has_ensemble, load_experiment,
                                 out_of_fold_predictions, threshold_rules_table,
                                 paired_differences, trained_downsampled, training_burned_shares,
                                 confusion_counts, explored_burned_percent, fold_table, metric_table,
                                 no_skill_scores, ranked_settings, read_glossary, repeat_offsets_km, run_record,
                                 run_status, same_data_file, same_split, searched_and_fixed, threshold_sweep)
from edf_dnn.train.calibration import undo_downsampling
from edf_dnn.train.metrics import compute_metrics
from edf_dnn.train.thresholds import OUTCOMES, threshold_rules

NAME = "mlp_single"      # a real experiment config, so hyperparameters and expected counts are real
SETTINGS = [{"setting": 1, "dropout": 0.1, "hidden_size": 128, "learning_rate": 0.001},
            {"setting": 2, "dropout": 0.3, "hidden_size": 256, "learning_rate": 0.0001}]


def fake_predictions(n_pixels, seed):
    """Labels about 20% burned, and probabilities higher for burned pixels (some skill, not perfect)."""
    random = np.random.default_rng(seed)
    labels = (random.random(n_pixels) < 0.2).astype(int)
    probabilities = np.clip(0.35 + 0.25 * labels + random.normal(0, 0.2, n_pixels), 0.001, 0.999)
    return labels, probabilities


def make_run_folder(runs_dir, finished=True):
    """A run folder as run.py leaves it: cross-validation records, and the final model's test set if finished."""
    run_dir = runs_dir / NAME
    run_dir.mkdir(parents=True)
    (run_dir / "git_commit.txt").write_text("commit: 0123456789abcdef\nuncommitted changes: no\n")
    fold_rows, history_rows, result_rows = [], [], []
    for setting in SETTINGS:
        scores = []
        for fold in [1, 2]:
            score = 0.7 + 0.05 * fold + 0.01 * (setting["setting"] == 1)
            scores.append(score)
            fold_rows.append({**setting, "repeat": 1, "fold": fold, "best_epoch": 3, "epochs_run": 5,
                              "minutes": 1.5, "validation_burned_share": 0.15 + 0.01 * fold,
                              "validation_roc_auc": score, "stopping_half_roc_auc": score + 0.01})
            for epoch in range(1, 6):
                history_rows.append({**setting, "repeat": 1, "fold": fold, "epoch": epoch,
                                     "training_loss": 0.7 - 0.02 * epoch,
                                     "stopping_half_roc_auc": score - 0.01 * abs(epoch - 3)})
        result_rows.append({**setting, "folds_done": 2, "best_epoch_median": 3.0,
                            "validation_roc_auc_mean": np.mean(scores), "validation_roc_auc_sd": np.std(scores, ddof=1),
                            "stopping_half_roc_auc_mean": np.mean(scores) + 0.01,
                            **{f"validation_{key}_mean": 0.4 for key in METRIC_LABELS if key != "roc_auc"},
                            **{f"validation_{key}_sd": 0.02 for key in METRIC_LABELS if key != "roc_auc"}})
    pd.DataFrame(fold_rows).to_csv(run_dir / "cv_folds.csv", index=False)
    pd.DataFrame(history_rows).to_csv(run_dir / "cv_history.csv", index=False)
    # Setting 2 first, as a reminder that the file need not be sorted
    pd.DataFrame(result_rows[::-1]).to_csv(run_dir / "cv_results.csv", index=False)
    if finished:
        labels, probabilities = fake_predictions(2000, seed=1984)
        pd.DataFrame({"cell_id": np.arange(1, 2001), "label": labels, "probability": probabilities,
                      "distance_km": 10.0}).to_parquet(run_dir / "test_predictions.parquet")
        metrics = compute_metrics(labels, probabilities)
        pd.DataFrame([{**SETTINGS[0], "epochs": 3, "best_epoch_mean": 3.0, "minutes": 0.5,
                       **{f"test_{key}": value for key, value in metrics.items()}}]).to_csv(
            run_dir / "test_results.csv", index=False)
    return run_dir


def add_ensemble(run_dir):
    """Step (d)'s files in a finished fake run: per-fold scores of the averaged starts, and the test set's average.

    Each fold's ensemble scores 0.03 above the grid search's training (setting
    1: 0.76 and 0.81), and the test probabilities are the final model's
    pulled towards the burned share, as averaging many models would.
    """
    pd.DataFrame({"repeat": 1, "fold": [1, 2], "validation_roc_auc": [0.79, 0.84],
                  "validation_average_precision": [0.45, 0.5]}).to_csv(run_dir / "ensemble_results.csv",
                                                                        index=False)
    single = pd.read_parquet(run_dir / "test_predictions.parquet")
    probabilities = 0.5 * single["probability"] + 0.5 * single["label"].mean()
    pd.DataFrame({"cell_id": single["cell_id"], "label": single["label"], "probability": probabilities,
                  "probability_sd": 0.05}).to_parquet(run_dir / "ensemble_test_predictions.parquet")
    metrics = compute_metrics(single["label"], probabilities)
    # Validation predictions of 2 starts on 1,000 pool pixels: fold 1 is 10% burned, fold 2 30%,
    # and each fold's blocks are split into halves (folds.parquet)
    random = np.random.default_rng(7)
    cell_ids = np.arange(10_001, 11_001)
    folds = pd.DataFrame({"repeat": 1, "cell_id": cell_ids, "fold": np.repeat([1, 2], 500),
                          "half": np.tile(np.repeat([1, 2], 250), 2)})
    labels = (random.random(1000) < np.where(folds["fold"] == 1, 0.1, 0.3)).astype(float)
    pd.concat([folds.assign(start=start, label=labels,
                            probability=np.clip(0.4 + 0.3 * labels + random.normal(0, 0.15, 1000), 0.01, 0.99))
               for start in (1, 2)])[["repeat", "fold", "start", "cell_id", "label", "probability"]].to_parquet(
        run_dir / "ensemble_predictions.parquet")
    folds.to_parquet(run_dir / "folds.parquet")
    pd.DataFrame([{**SETTINGS[0], "n_starts": 5, "n_models": 10,
                   **{f"test_{key}": value for key, value in metrics.items()}}]).to_csv(
        run_dir / "ensemble_test_results.csv", index=False)
    return metrics


# ---------------------------------------------------------------------------
# runs.py
# ---------------------------------------------------------------------------


def copy_as_second_run(runs_dir, name="mlp_tapered", added=0.02):
    """The fake run copied as another experiment, its fold scores `added` higher: two models to compare."""
    shutil.copytree(runs_dir / NAME, runs_dir / name)
    cv_folds = pd.read_csv(runs_dir / name / "cv_folds.csv")
    cv_folds["validation_roc_auc"] += added
    cv_folds.to_csv(runs_dir / name / "cv_folds.csv", index=False)


def test_status_record_ranking_and_chosen_setting(tmp_path):
    assert run_status(tmp_path / NAME) == "not started"
    run_dir = make_run_folder(tmp_path, finished=False)
    assert run_status(run_dir) == "running"
    assert run_record(run_dir) == {"commit": "0123456789abcdef", "uncommitted changes": "no"}
    ranked = ranked_settings(run_dir)
    assert list(ranked["setting"]) == [1, 2]       # best mean first, whatever the file's order
    assert list(ranked["rank"]) == [1, 2]
    assert best_finished_run([NAME], tmp_path) is None

    finished_dir = make_run_folder(tmp_path / "finished")
    assert run_status(finished_dir) == "done"
    test_results, chosen = chosen_setting(finished_dir)
    assert chosen["setting"] == test_results["setting"] == 1
    assert best_finished_run([NAME, "mlp_tapered"], tmp_path / "finished") == NAME


def test_repeat_offsets_spread_evenly_over_one_block():
    assert repeat_offsets_km({"block_size_km": 200, "n_repeats": 3}) == pytest.approx([0, 200 / 3, 400 / 3])
    assert repeat_offsets_km({"block_size_km": 200, "n_repeats": 1}) == [0]


def test_fold_table_counts_blocks_pixels_halves_and_burned_share():
    folds = pd.DataFrame({"repeat": 1, "cell_id": range(6), "block_id": [1, 1, 2, 3, 3, 3],
                          "fold": [1, 1, 1, 2, 2, 2], "half": [1, 2, 2, 1, 1, 2],
                          "distance_km": [10, 20, 30, 5, 5, 50]})
    cv_folds = pd.DataFrame({"setting": [1, 1, 2, 2], "repeat": 1, "fold": [1, 2, 1, 2],
                             "validation_burned_share": [0.1, 0.2, 0.1, 0.2]})
    table = fold_table(folds, cv_folds)
    assert list(table["blocks"]) == [2, 1]
    assert list(table["pixels"]) == [3, 3]
    assert list(table["half_1_pixels"]) == [1, 2]
    assert list(table["half_2_pixels"]) == [2, 1]
    assert list(table["median_distance_km"]) == [20, 5]
    assert list(table["half_2_burned_share"]) == [0.1, 0.2]


def test_same_split_compares_each_runs_folds(tmp_path):
    folds = pd.DataFrame({"repeat": [1, 1], "cell_id": [1, 2], "fold": [1, 2]})
    for name, run_folds in [("same", folds), ("other", folds.assign(fold=[2, 1]))]:
        (tmp_path / name).mkdir()
        run_folds.to_parquet(tmp_path / name / "folds.parquet")
    assert same_split(["same", "other", "missing"], folds, tmp_path) == {"same": True, "other": False}


def test_explore_summary_burned_share_and_data_file_check(tmp_path, capsys):
    explore_dir, run_dir = tmp_path / "explore_data", tmp_path / "run"
    explore_dir.mkdir()
    run_dir.mkdir()
    (explore_dir / "summary.txt").write_text("Rows (pixels): 10\nburned01 = 1 in 16.6% of pixels\n")
    # data_file.txt as record_data_file writes it: the path, then size and time.
    # The explore summary read the copy in data/, the run the source on Z:
    # (data_dir since 2026-12-21): the same file, so the same data
    (explore_dir / "data_file.txt").write_text("file: /repo/data/table.csv\n"
                                               "100 bytes, modified 2026-12-10 12:43:30\n")
    (run_dir / "data_file.txt").write_text("file: /mnt/z/Datasets/table.csv\n"
                                           "100 bytes, modified 2026-12-10 12:43:30\n")
    assert explored_burned_percent(explore_dir) == 16.6
    assert same_data_file(run_dir, explore_dir)
    folds = pd.DataFrame({"repeat": [1], "cell_id": [1], "fold": [1]})
    folds.to_parquet(run_dir / "folds.parquet")
    sections.print_split_checks(["run"], folds, run_dir, runs_dir=tmp_path, explore_dir=explore_dir)
    assert capsys.readouterr().out == ("Every run so far used these folds: `run` yes. The runs read the data "
                                       "file the explore summary describes: yes.\n\n")
    # A different size, or the same size modified later: another version of the file
    (run_dir / "data_file.txt").write_text("file: /mnt/z/Datasets/table.csv\n"
                                           "999 bytes, modified 2026-12-10 12:43:30\n")
    assert not same_data_file(run_dir, explore_dir)
    (run_dir / "data_file.txt").write_text("file: /mnt/z/Datasets/table.csv\n"
                                           "100 bytes, modified 2026-12-20 09:00:00\n")
    assert not same_data_file(run_dir, explore_dir)


def test_glossary_rows_keep_escaped_pipes_and_have_the_metric_terms():
    glossary = read_glossary()
    assert len(glossary["`nn.Sequential`"]) == 4               # the \|> in its last cell did not split it
    assert "\\|>" in glossary["`nn.Sequential`"][3]
    assert set(sections.METRIC_GLOSSARY_TERMS.values()) <= set(glossary)


def test_confusion_counts_and_threshold_sweep_agree_with_compute_metrics():
    labels, probabilities = fake_predictions(5000, seed=1)
    counts = confusion_counts(labels, probabilities, 0.5)
    assert sum(counts.values()) == 5000
    sweep = threshold_sweep(labels, probabilities, thresholds=[0.3, 0.5, 0.7])
    for _, row in sweep.iterrows():
        expected = compute_metrics(labels, probabilities, threshold=row["threshold"])
        for metric in ["recall", "specificity", "precision", "true_skill_statistic"]:
            assert row[metric] == pytest.approx(expected[metric])
    assert counts["true_positives"] / (counts["true_positives"] + counts["false_negatives"]) == pytest.approx(
        compute_metrics(labels, probabilities)["recall"])


def test_threshold_sweep_leaves_precision_undefined_when_nothing_is_flagged():
    sweep = threshold_sweep([0, 1, 1], [0.1, 0.2, 0.3], thresholds=[0.5])
    assert np.isnan(sweep.loc[0, "precision"])
    assert sweep.loc[0, "recall"] == 0


def test_calibration_table_matches_sklearn_and_counts_every_pixel():
    labels, probabilities = fake_predictions(5000, seed=2)
    table = calibration_table(labels, probabilities, n_bins=10)
    assert table["pixels"].sum() == 5000
    # Each bin's mean predicted probability, recomputed by hand from its pixels
    bins = np.searchsorted(np.linspace(0, 1, 11)[1:-1], probabilities)
    by_hand = pd.DataFrame({"bin": bins, "probability": probabilities, "label": labels}).groupby("bin").mean()
    assert table["predicted"].to_numpy() == pytest.approx(by_hand["probability"].to_numpy())
    assert table["observed"].to_numpy() == pytest.approx(by_hand["label"].to_numpy())


def test_no_skill_scores_are_what_a_constant_prediction_scores():
    labels, _ = fake_predictions(5000, seed=3)
    burned_share = labels.mean()
    constant = compute_metrics(labels, np.full(len(labels), burned_share))
    no_skill = no_skill_scores(burned_share)
    for metric in ["roc_auc", "brier_skill_score", "log_loss"]:
        assert constant[metric] == pytest.approx(no_skill[metric], abs=1e-9)
    assert no_skill["average_precision"] == pytest.approx(burned_share)
    assert "recall" not in no_skill


def test_metric_table_has_one_row_per_finished_run(tmp_path):
    make_run_folder(tmp_path)
    table = metric_table([NAME, "mlp_tapered"], "roc_auc", tmp_path)
    assert list(table["model"]) == ["FeedforwardSingle"]
    assert table.loc[0, "cross_validation_mean"] == pytest.approx(0.785)   # setting 1: (0.76 + 0.81) / 2
    assert table.loc[0, "no_skill_test"] == 0.5
    assert np.isnan(metric_table([NAME], "recall", tmp_path).loc[0, "no_skill_test"])


def test_fold_scores_of_the_chosen_setting_and_their_paired_differences(tmp_path):
    make_run_folder(tmp_path)
    copy_as_second_run(tmp_path)
    scores = chosen_fold_scores([NAME, "mlp_tapered", "mlp_two_layer"], runs_dir=tmp_path)
    # Only finished runs (mlp_two_layer hasn't started); the final model's setting (1), fold by fold
    assert list(scores["model"].unique()) == ["FeedforwardSingle", "FeedforwardTapered"]
    assert scores.loc[scores["model"] == "FeedforwardSingle", "score"].tolist() == pytest.approx([0.76, 0.81])
    differences = paired_differences(scores, "FeedforwardSingle")
    assert set(differences["model"]) == {"FeedforwardTapered"}
    assert differences["difference"].tolist() == pytest.approx([0.02, 0.02])
    # A model with two scores on one fold is refused, not averaged
    with pytest.raises(ValueError):
        paired_differences(pd.concat([scores, scores]), "FeedforwardSingle")
    assert chosen_fold_scores(["mlp_two_layer"], runs_dir=tmp_path).empty


def test_ensemble_fold_scores_and_metric_table_read_step_d(tmp_path):
    run_dir = make_run_folder(tmp_path)
    copy_as_second_run(tmp_path)          # a finished run whose ensemble hasn't run
    assert not has_ensemble(run_dir)
    metrics = add_ensemble(run_dir)
    assert has_ensemble(run_dir)
    names = [NAME, "mlp_tapered"]
    scores = chosen_fold_scores(names, runs_dir=tmp_path, ensemble=True)
    # Only the run with an ensemble, and its averaged starts, not the grid search's training
    assert list(scores["model"].unique()) == ["FeedforwardSingle"]
    assert scores["score"].tolist() == pytest.approx([0.79, 0.84])
    table = metric_table(names, "roc_auc", tmp_path, ensemble=True)
    assert list(table["model"]) == ["FeedforwardSingle"]
    assert table.loc[0, "cross_validation_mean"] == pytest.approx(0.815)
    assert table.loc[0, "cross_validation_sd"] == pytest.approx(np.std([0.79, 0.84], ddof=1))
    assert table.loc[0, "test"] == pytest.approx(metrics["roc_auc"])
    # Without ensemble=True: the grid search and the final model, as before
    assert metric_table([NAME], "roc_auc", tmp_path).loc[0, "cross_validation_mean"] == pytest.approx(0.785)


# ---------------------------------------------------------------------------
# figures.py: every figure draws on the fake run
# ---------------------------------------------------------------------------

def test_every_figure_draws(tmp_path):
    run_dir = make_run_folder(tmp_path)
    cv_folds, cv_history = pd.read_csv(run_dir / "cv_folds.csv"), pd.read_csv(run_dir / "cv_history.csv")
    ranked = ranked_settings(run_dir)
    hyperparameters = ["dropout", "hidden_size", "learning_rate"]
    labels, probabilities = fake_predictions(2000, seed=4)
    drawn = [
        figures.settings_vs_places(cv_folds, ranked),
        figures.learning_curves(cv_history, cv_folds, ranked.iloc[0], hyperparameters),
        figures.learning_curves_by_rate(cv_history, cv_folds, ranked, hyperparameters),
        figures.confusion_matrix_figure(confusion_counts(labels, probabilities)),
        figures.roc_figure(labels, probabilities),
        figures.precision_recall_figure(labels, probabilities),
        figures.threshold_figure(threshold_sweep(labels, probabilities), "recall"),
        figures.calibration_figure(calibration_table(labels, probabilities), labels, probabilities),
        figures.log_loss_figure(0.5, 0.47),
    ]
    assert all(isinstance(figure, Figure) for figure in drawn)
    # One panel per learning rate
    assert len(drawn[2].axes) == ranked["learning_rate"].nunique()
    plt.close("all")


def test_fold_maps_paint_each_round_on_the_grid():
    data = {"grid": {"n_rows": 4, "n_columns": 5, "cell_size_m": 1200, "x_first_column": 0.0, "y_top_row": 0.0},
            "n_folds": 2, "n_repeats": 1, "block_size_km": 200}
    splits = pd.DataFrame({"cell_id": [1, 2, 3, 8, 9], "split": ["pool", "pool", "pool", "pool", "test"]})
    folds = pd.DataFrame({"repeat": 1, "cell_id": [1, 2, 3, 8], "block_id": [1, 1, 2, 2], "fold": [1, 1, 2, 2]})
    figure = figures.fold_maps(splits, folds, data, repeat=1)
    image = figure.axes[0].images[0].get_array()
    # Round 1: cells 1 and 2 validate (2), cells 3 and 8 train (1), cell 9 is test (3), the rest empty (0)
    assert image[0, 0] == 2 and image[0, 1] == 2 and image[0, 2] == 1 and image[1, 2] == 1
    assert image[1, 3] == 3 and image[3, 4] == 0
    plt.close("all")


def test_comparison_figures_draw_and_count_the_folds_won():
    fold_scores = pd.DataFrame({"model": ["A", "A", "B", "B"], "repeat": 1, "fold": [1, 2, 1, 2],
                                "score": [0.70, 0.80, 0.72, 0.79]})
    metric_rows = pd.DataFrame({"model": ["A", "B"], "cross_validation_mean": [0.75, 0.755], "test": [0.74, 0.70]})
    by_model = figures.fold_scores_by_model(fold_scores, metric_rows)
    paired = figures.paired_differences_figure(paired_differences(fold_scores, "A"), "A")
    assert isinstance(by_model, Figure) and isinstance(paired, Figure)
    # B - A: +0.02 on fold 1, -0.01 on fold 2
    assert [text.get_text() for text in paired.axes[0].texts] == ["higher on 1 of 2, mean +0.005"]
    plt.close("all")


# ---------------------------------------------------------------------------
# sections.py: what a report chunk prints
# ---------------------------------------------------------------------------

def test_run_results_print_progress_ranking_and_test_set(tmp_path, capsys):
    sections.print_run_results(NAME, runs_dir=tmp_path)
    assert "Not started yet" in capsys.readouterr().out
    make_run_folder(tmp_path)
    sections.print_run_results(NAME, runs_dir=tmp_path)
    printed = capsys.readouterr().out
    assert "#### FeedforwardSingle" in printed
    assert "4 of 216 trainings" in printed            # 18 settings x 4 folds x 3 repeats in the real config
    assert "commit `0123456`" in printed
    assert "Final model: setting 1" in printed
    plt.close("all")


def test_run_results_pieces_work_on_their_own(tmp_path, capsys, monkeypatch):
    # Record the figures instead of displaying them, to check which ones each piece draws
    shown = []
    monkeypatch.setattr(sections, "show", shown.append)
    pieces = [sections.print_settings_ranking, sections.print_settings_vs_places, sections.print_learning_curves,
              sections.print_learning_curves_by_rate, sections.print_final_model]
    # Before the run starts, each piece says so in one line, instead of failing
    for piece in pieces:
        piece(NAME, runs_dir=tmp_path)
        assert "has not started yet" in capsys.readouterr().out
    assert shown == []

    make_run_folder(tmp_path, finished=False)
    sections.print_run_status(NAME, runs_dir=tmp_path)
    assert "Still running" in capsys.readouterr().out
    # top=1: the best setting only, and where the rest are
    sections.print_settings_ranking(NAME, top=1, runs_dir=tmp_path)
    printed = capsys.readouterr().out
    assert "The 1 best of 2 settings" in printed and printed.count("<tr") == 2   # the header row and setting 1
    sections.print_final_model(NAME, runs_dir=tmp_path)
    assert "not trained yet" in capsys.readouterr().out
    # One figure per figure piece; the learning curves are the best setting's (setting 1)
    sections.print_settings_vs_places(NAME, runs_dir=tmp_path)
    sections.print_learning_curves(NAME, runs_dir=tmp_path)
    sections.print_learning_curves_by_rate(NAME, runs_dir=tmp_path)
    assert len(shown) == 3
    assert shown[1]._suptitle.get_text().startswith("Learning curves of setting 1 ")
    plt.close("all")


def test_ranking_names_fixed_settings_once_and_shows_folds_done_only_while_running(tmp_path, capsys):
    # The real configs: cnn_patch lists one hidden size and one patch size, mlp_single none
    searched, fixed = searched_and_fixed(load_experiment("cnn_patch")[0])
    assert fixed == {"hidden_size": 128, "patch_size": 9}
    assert sorted(searched) == ["dropout", "learning_rate", "weight_decay"]
    assert searched_and_fixed(load_experiment(NAME)[0])[1] == {}

    run_dir = make_run_folder(tmp_path)   # 2 of the 12 folds per setting: still running
    sections.print_settings_ranking(NAME, runs_dir=tmp_path)
    printed = capsys.readouterr().out
    assert "folds done" in printed and "Held at one value" not in printed
    assert "ROC AUC, half 1" not in printed and "average precision, half 2" in printed
    # Every setting on all 12 folds: the column goes
    results = pd.read_csv(run_dir / "cv_results.csv").assign(folds_done=12)
    results.to_csv(run_dir / "cv_results.csv", index=False)
    sections.print_settings_ranking(NAME, runs_dir=tmp_path)
    assert "folds done" not in capsys.readouterr().out


def test_comparison_table_and_fold_comparison_print(tmp_path, capsys):
    sections.print_fold_comparison([NAME], "FeedforwardSingle", runs_dir=tmp_path)
    assert "No run has finished yet" in capsys.readouterr().out
    run_dir = make_run_folder(tmp_path)
    sections.print_comparison([NAME, "mlp_tapered"], runs_dir=tmp_path)
    printed = capsys.readouterr().out
    # The mean test probability beside the burned share; the unstarted run gets a row too
    test_predictions = pd.read_parquet(run_dir / "test_predictions.parquet")
    assert (f"{test_predictions['probability'].mean():.2f} ({test_predictions['label'].mean():.2f})"
            in printed)
    assert "FeedforwardTapered" in printed and "not started" in printed
    # One model only: its fold scores, but nothing to compare it with yet
    sections.print_fold_comparison([NAME], "FeedforwardSingle", runs_dir=tmp_path)
    assert "must finish before" in capsys.readouterr().out
    copy_as_second_run(tmp_path)
    sections.print_fold_comparison([NAME, "mlp_tapered"], "FeedforwardSingle", runs_dir=tmp_path)
    assert "must finish before" not in capsys.readouterr().out
    plt.close("all")


def test_ensemble_table_and_ensemble_fold_comparison_print(tmp_path, capsys, monkeypatch):
    shown = []
    monkeypatch.setattr(sections, "show", shown.append)
    run_dir = make_run_folder(tmp_path)
    copy_as_second_run(tmp_path)
    sections.print_ensemble([NAME, "mlp_tapered"], runs_dir=tmp_path)
    assert "not finished yet" in capsys.readouterr().out
    metrics = add_ensemble(run_dir)
    sections.print_ensemble([NAME, "mlp_tapered"], runs_dir=tmp_path)
    printed = capsys.readouterr().out
    test_results = pd.read_csv(run_dir / "test_results.csv").iloc[0]
    # Each cell: single model -> ensemble; the cross-validation of setting 1 is 0.785, its ensemble's 0.815
    assert "0.785 → 0.815" in printed
    assert f"{test_results['test_roc_auc']:.3f} → {metrics['roc_auc']:.3f}" in printed
    assert "10 models" in printed and "5 random starts" in printed
    # The run without an ensemble keeps its row
    assert "FeedforwardTapered" in printed and "not finished yet" in printed
    # The ensemble fold comparison: one model with an ensemble, so nothing to compare it with yet
    sections.print_fold_comparison([NAME, "mlp_tapered"], "FeedforwardSingle", runs_dir=tmp_path, ensemble=True)
    assert "must finish before" in capsys.readouterr().out
    assert shown[0].axes[0].get_legend().get_texts()[-1].get_text() == "test set (ensemble)"
    plt.close("all")


def test_calibration_corrects_each_fold_with_its_own_training_share(tmp_path, capsys):
    run_dir = make_run_folder(tmp_path)
    add_ensemble(run_dir)
    assert trained_downsampled(load_experiment(NAME)[0]) and not trained_downsampled(load_experiment("unet")[0])
    predictions = pd.read_parquet(run_dir / "ensemble_predictions.parquet")
    labels = predictions[predictions["start"] == 1].set_index("fold")["label"]
    shares = training_burned_shares(run_dir)
    # Round 1 trains on fold 2 and round 2 on fold 1
    assert shares["training_burned_share"].tolist() == pytest.approx([labels[2].mean(), labels[1].mean()])

    places = calibrated_ensemble(NAME, runs_dir=tmp_path).set_index("place")
    # By hand: average the starts, keep half 2, correct with the other fold's share, mean over the folds
    halves = pd.read_parquet(run_dir / "folds.parquet")
    averaged = (predictions.groupby(["fold", "cell_id"], as_index=False)["probability"].mean()
                .merge(halves[["cell_id", "half"]], on="cell_id").query("half == 2"))
    by_hand = []
    for fold, training_share in [(1, labels[2].mean()), (2, labels[1].mean())]:
        beta = training_share / (1 - training_share)
        p = averaged.loc[averaged["fold"] == fold, "probability"]
        by_hand.append(np.mean(beta * p / (beta * p + 1 - p)))
    assert places.loc["cross-validation", "mean_probability_corrected"] == pytest.approx(np.mean(by_hand))
    # The test set: corrected with the mean of the rounds' shares
    test = pd.read_parquet(run_dir / "ensemble_test_predictions.parquet")
    beta = shares["training_burned_share"].mean() / (1 - shares["training_burned_share"].mean())
    p = test["probability"]
    assert places.loc["test set", "mean_probability_corrected"] == pytest.approx(np.mean(beta * p / (beta * p + 1 - p)))
    assert places.loc["test set", "mean_probability"] == pytest.approx(p.mean())

    sections.print_calibration([NAME, "mlp_tapered"], runs_dir=tmp_path)
    printed = capsys.readouterr().out
    cross_validation = places.loc["cross-validation"]
    assert (f"{cross_validation['mean_probability']:.3f} → {cross_validation['mean_probability_corrected']:.3f} "
            f"({cross_validation['burned_share']:.3f})") in printed
    assert "fixed (trained 1:1)" in printed and "ensemble not finished yet" in printed



def test_out_of_fold_predictions_average_the_starts_and_correct_each_round(tmp_path):
    run_dir = make_run_folder(tmp_path)
    add_ensemble(run_dir)
    pixels = out_of_fold_predictions(NAME, runs_dir=tmp_path)
    # Every pool pixel once in its repeat, with its half
    assert len(pixels) == 1000 and pixels["cell_id"].is_unique
    halves = pd.read_parquet(run_dir / "folds.parquet").set_index("cell_id")["half"]
    assert (pixels.set_index("cell_id")["half"] == halves.loc[pixels["cell_id"]].to_numpy()).all()
    # The ensemble: the mean of the two starts, pixel by pixel
    predictions = pd.read_parquet(run_dir / "ensemble_predictions.parquet")
    by_hand = predictions.groupby("cell_id")["probability"].mean()
    assert pixels.set_index("cell_id")["probability"].sort_index().to_numpy() == pytest.approx(by_hand.to_numpy())
    # Calibrated with each round's own training share: round 1 trains on fold 2, round 2 on fold 1
    labels = predictions[predictions["start"] == 1].set_index("fold")["label"]
    for fold, other in [(1, 2), (2, 1)]:
        rows = pixels[pixels["fold"] == fold]
        assert rows["calibrated"].to_numpy() == pytest.approx(
            undo_downsampling(rows["probability"].to_numpy(), labels[other].mean()))
    # A rewritten file is read again, not taken from the cache
    predictions["probability"] = 0.5
    predictions.to_parquet(run_dir / "ensemble_predictions.parquet")
    modified = (run_dir / "ensemble_predictions.parquet").stat().st_mtime + 100
    os.utime(run_dir / "ensemble_predictions.parquet", (modified, modified))
    assert (out_of_fold_predictions(NAME, runs_dir=tmp_path)["probability"] == 0.5).all()


def test_threshold_rules_table_chooses_on_half_1_and_scores_half_2(tmp_path):
    run_dir = make_run_folder(tmp_path)
    add_ensemble(run_dir)
    pixels = out_of_fold_predictions(NAME, runs_dir=tmp_path)
    half_1, half_2 = pixels[pixels["half"] == 1], pixels[pixels["half"] == 2]
    table = threshold_rules_table(NAME, runs_dir=tmp_path)
    pd.testing.assert_frame_equal(table, threshold_rules(half_1["label"], half_1["calibrated"], half_2["label"],
                                                         half_2["calibrated"], cost_ratio=4))
    thresholds = table.set_index("rule")["threshold"]
    assert chosen_threshold(NAME, "maximum TSS", runs_dir=tmp_path) == thresholds["maximum TSS"]
    assert chosen_threshold(NAME, "cost ratio", cost_ratio=4, runs_dir=tmp_path) == thresholds["cost ratio 4"]


def test_maps_paint_each_cell_in_place_and_count_the_outcomes():
    # A 5 x 4 grid, every cell with a value: 0 at the top left (cell 1) up to 1 at the bottom right (cell 20)
    grid = {"cell_size_m": 1200, "x_first_column": 600, "y_top_row": 6000, "n_rows": 5, "n_columns": 4}
    cell_ids = pd.Index(np.arange(1, 21), name="cell_id")
    probabilities = pd.Series(np.linspace(0, 1, 20), index=cell_ids)

    def drawn(figure):
        return [axis.get_images()[0] for axis in figure.axes if axis.get_images()]

    images = drawn(figures.probability_map({"a": probabilities, "b": probabilities}, grid))
    assert len(images) == 2
    assert images[0].get_array()[0, 0] == 0 and images[0].get_array()[4, 3] == 1
    # Four panels as 2 x 2, classes, and a window in km
    figure = figures.probability_map({name: probabilities for name in "abcd"}, grid, classes=(0.05, 0.15, 0.3),
                                     window=(0, 3, 1, 6))
    assert len(drawn(figure)) == 4 and figure.axes[0].get_xlim() == (0, 3)
    assert len({round(axis.get_position().y0, 3) for axis in figure.axes if axis.get_images()}) == 2

    # Outcomes: 3 caught, 1 missed, 2 false alarms, 14 correctly left out
    names = ["caught"] * 3 + ["missed"] + ["false alarm"] * 2 + ["correctly left out"] * 14
    figure = figures.outcome_map({"model": pd.Series(names, index=cell_ids)}, grid)
    title = figure.axes[0].get_title(loc="left")
    assert "caught 75% of the burned cells" in title and "flagged 25% of all cells" in title
    # Each cell's colour code is its outcome's place in OUTCOMES
    assert drawn(figure)[0].get_array()[0, 0] == OUTCOMES.index("caught")
    assert len(drawn(figures.change_map({"change": probabilities - 0.5}, grid))) == 1
    plt.close("all")


def test_threshold_and_map_pieces_print(tmp_path, capsys, monkeypatch):
    shown = []
    monkeypatch.setattr(sections, "show", shown.append)
    run_dir = make_run_folder(tmp_path)
    copy_as_second_run(tmp_path)        # mlp_tapered: finished, but without an ensemble
    add_ensemble(run_dir)
    architecture = load_experiment(NAME)[0]["model"]["architecture"]

    sections.print_threshold_rules([NAME, "mlp_tapered"], runs_dir=tmp_path)
    printed = capsys.readouterr().out
    assert "as many as burned" in printed and "cost ratio 4" in printed and "ensemble not finished yet" in printed
    assert printed.count("<tr") == 6        # the header, 4 rules and the run still waiting

    sections.print_probability_maps([NAME, "mlp_tapered"], runs_dir=tmp_path)
    assert "not mapped: FeedforwardTapered" in capsys.readouterr().out
    titles = [axis.get_title(loc="left") for axis in shown[-1].axes if axis.get_images()]
    assert titles == ["burned 2010-2024", architecture]

    sections.print_outcome_maps([NAME], rule="cost ratio", runs_dir=tmp_path)
    assert '"cost ratio 4"' in capsys.readouterr().out
    assert shown[-1].axes[0].get_title(loc="left").startswith(f"{architecture} (threshold 0.200)")
    plt.close("all")


def test_final_model_line_says_how_the_pool_was_balanced(tmp_path, capsys):
    make_run_folder(tmp_path)
    sections.print_final_model(NAME, runs_dir=tmp_path)
    assert "on the whole pool, downsampled 1:1" in capsys.readouterr().out


@pytest.mark.parametrize("metric", list(sections.METRIC_GLOSSARY_TERMS))
def test_every_metric_tab_prints(tmp_path, capsys, metric):
    sections.print_metric(metric, [NAME], runs_dir=tmp_path)
    assert "No run has finished yet" in capsys.readouterr().out
    make_run_folder(tmp_path)
    sections.print_metric(metric, [NAME], runs_dir=tmp_path)
    printed = capsys.readouterr().out
    assert "(glossary)" in printed and "FeedforwardSingle" in printed
    assert "best finished model in cross-validation" in printed
    plt.close("all")


def test_a_metric_tab_illustrates_the_run_it_is_given(tmp_path, capsys):
    # The best in cross-validation is the second run (+0.02), but the report names the first
    make_run_folder(tmp_path)
    copy_as_second_run(tmp_path)
    sections.print_metric("roc_auc", [NAME, "mlp_tapered"], runs_dir=tmp_path, illustrated=NAME)
    printed = capsys.readouterr().out
    assert "FeedforwardSingle's final model" in printed and "chosen for the figures" in printed
    # A named run that hasn't finished says so, instead of falling back to another
    sections.print_metric("roc_auc", [NAME, "cnn_patch"], runs_dir=tmp_path, illustrated="cnn_patch")
    assert "`cnn_patch` has not finished yet" in capsys.readouterr().out
    plt.close("all")


def test_glossary_section_stops_on_an_unknown_term(capsys):
    sections.print_glossary(["ROC AUC (area under the receiver operating characteristic curve)"])
    assert "| ROC AUC (area under the receiver operating characteristic curve) |" in capsys.readouterr().out
    with pytest.raises(ValueError, match="renamed"):
        sections.print_glossary(["Not a term"])
