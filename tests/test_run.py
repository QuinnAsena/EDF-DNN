"""Tests for edf_dnn.train.run: run folder, configs, pixel table, splits (step a),
training on the folds and saving the results (step b), the final model (step c).

All writing goes to pytest's temporary folders, never to the real runs/.
Run with:  pixi run test
"""

import shutil

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from sklearn.preprocessing import MinMaxScaler

import edf_dnn.train.run as run
from edf_dnn.data.batching import batch_loader, table_to_tensors
from edf_dnn.data.normalise import load_scaler
from edf_dnn.data.splits import assign_folds, hold_out_test
from edf_dnn.models import ARCHITECTURES, get_architecture
from edf_dnn.train.loop import predict_probabilities
from edf_dnn.train.run import (
    REPO_ROOT,
    cross_validate,
    grid_settings,
    load_pixel_table,
    prepare_run_folder,
    record_data_file,
    save_splits,
    train_final_model,
    train_one_fold,
)

DATA = {"target": "burned01", "variables": ["elevation"]}
CPU = torch.device("cpu")


def test_run_folder_records_what_produced_the_run(tmp_path):
    experiment = {"name": "test_run", "overwrite": False, "model": {"hidden_size": [8]}}

    run_dir = prepare_run_folder(experiment, DATA, runs_dir=tmp_path)

    assert run_dir == tmp_path / "test_run"
    saved = yaml.safe_load(open(run_dir / "config.yaml"))
    assert saved == {"experiment": experiment, "data": DATA}
    assert (run_dir / "git_commit.txt").read_text().startswith("commit:")


def test_existing_run_folder_is_only_replaced_with_overwrite(tmp_path):
    experiment = {"name": "test_run", "overwrite": False}
    run_dir = prepare_run_folder(experiment, DATA, runs_dir=tmp_path)
    (run_dir / "old_result.csv").write_text("from the previous run")

    # Without overwrite: refuse, and leave the old run alone
    with pytest.raises(FileExistsError, match="overwrite"):
        prepare_run_folder(experiment, DATA, runs_dir=tmp_path)
    assert (run_dir / "old_result.csv").exists()

    # With overwrite: a fresh, empty run folder
    prepare_run_folder({**experiment, "overwrite": True}, DATA, runs_dir=tmp_path)
    assert not (run_dir / "old_result.csv").exists()


@pytest.mark.parametrize("bad_name", ["", ".", "..", "nested/name"])
def test_names_that_could_delete_other_folders_are_refused(tmp_path, bad_name):
    (tmp_path / "other_run").mkdir()

    with pytest.raises(ValueError, match="plain folder name"):
        prepare_run_folder({"name": bad_name, "overwrite": True}, DATA, runs_dir=tmp_path)
    assert (tmp_path / "other_run").exists()


def test_experiment_configs_are_consistent():
    # Each config's name must match its file name (two configs with the same
    # name would overwrite each other's run folder), its architecture must be
    # a model class that exists, and its grid must build
    paths = sorted((REPO_ROOT / "configs" / "experiments").glob("*.yaml"))
    assert paths
    for path in paths:
        experiment = yaml.safe_load(open(path))
        assert experiment["name"] == path.stem, path.name
        assert experiment["model"]["architecture"] in ARCHITECTURES, path.name
        assert grid_settings(experiment), path.name


def test_pixel_table_is_read_with_the_data_settings(tmp_path):
    # Two points in the real data's format on a 2 x 3 grid of 1.2 km cells:
    # the bottom-right cell (row 1, column 2), then the top-left one.
    # read_pixel_table's own tests (test_grid.py) check the rest
    pd.DataFrame({"PointID": [7, 8], "x": [3000.0, 600.0], "y": [600.0, 1800.0],
                  "burned01": [1, 0], "elevation": [5.0, 1.0]}).to_csv(tmp_path / "points.csv", index=False)
    grid = {"crs": "ESRI:102001", "cell_size_m": 1200, "x_first_column": 600, "y_top_row": 1800,
            "n_rows": 2, "n_columns": 3}
    # An absolute path is used as it is; data_dir = source_dir: the source
    # itself is read, so there is no copy to check (test_source.py)
    data = {**DATA, "data_dir": str(tmp_path), "source_dir": str(tmp_path),
            "historical_table": "points.csv", "grid": grid, "carry_along": ["PointID"]}

    historical_data = load_pixel_table(data)

    assert list(historical_data.columns) == ["cell_id", "x", "y", "PointID", "burned01", "elevation"]
    assert historical_data["cell_id"].tolist() == [1, 6]    # row x 3 + column + 1, in cell order
    assert historical_data["PointID"].tolist() == [8, 7]


def copy_of_points(tmp_path):
    """A source file of two points in 'network' and a faithful copy in 'data', with their data settings."""
    (tmp_path / "network").mkdir()
    (tmp_path / "data").mkdir()
    pd.DataFrame({"PointID": [7, 8], "x": [3000.0, 600.0], "y": [600.0, 1800.0],
                  "burned01": [1, 0], "elevation": [5.0, 1.0]}).to_csv(tmp_path / "network" / "points.csv",
                                                                     index=False)
    shutil.copy2(tmp_path / "network" / "points.csv", tmp_path / "data" / "points.csv")   # keeps the modified time
    grid = {"crs": "ESRI:102001", "cell_size_m": 1200, "x_first_column": 600, "y_top_row": 1800,
            "n_rows": 2, "n_columns": 3}
    return {**DATA, "data_dir": str(tmp_path / "data"), "source_dir": str(tmp_path / "network"),
            "historical_table": "points.csv", "grid": grid, "carry_along": ["PointID"]}


def test_pixel_table_is_not_read_from_a_copy_that_differs_from_the_source(tmp_path):
    data = copy_of_points(tmp_path)
    assert len(load_pixel_table(data)) == 2   # the faithful copy is read

    # The colleague updates the source; the copy is now out of date
    with open(tmp_path / "network" / "points.csv", "a") as file:
        file.write("9,1800.0,1800.0,1,3.0\n")
    with pytest.raises(RuntimeError, match="differs from the source"):
        load_pixel_table(data)


def test_a_run_stops_on_bad_data_before_touching_its_run_folder(tmp_path, monkeypatch):
    # An out-of-date copy (or an unmounted drive) must stop main() before
    # prepare_run_folder, which deletes an existing run when overwrite is true
    data = copy_of_points(tmp_path)
    with open(tmp_path / "network" / "points.csv", "a") as file:
        file.write("9,1800.0,1800.0,1,3.0\n")
    experiment = {"name": "would_be_replaced", "overwrite": True}
    monkeypatch.setattr(run, "load_configs", lambda path: (experiment, {**data, "random_seed": 1984}))
    folder_calls = []
    monkeypatch.setattr(run, "prepare_run_folder", lambda *arguments: folder_calls.append(arguments))

    with pytest.raises(RuntimeError, match="differs from the source"):
        run.main("any.yaml")
    assert folder_calls == []   # the run folder was never touched


def test_run_records_which_version_of_the_data_it_read(tmp_path):
    data = copy_of_points(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    record_data_file(data, run_dir)

    recorded = (run_dir / "data_file.txt").read_text()
    size = (tmp_path / "data" / "points.csv").stat().st_size
    assert recorded.startswith(f"file: {tmp_path / 'data' / 'points.csv'}\n{size:,} bytes, modified ")


def test_splits_file_lists_every_pixel_once(tmp_path):
    pool = pd.DataFrame({"cell_id": [1, 2, 4, 5], "fold": [1, 2, 1, 2]})
    test = pd.DataFrame({"cell_id": [3]})

    save_splits(pool, test, tmp_path)

    splits = pd.read_csv(tmp_path / "splits.csv")
    assert splits["cell_id"].tolist() == [1, 2, 3, 4, 5]
    assert splits["split"].tolist() == ["fold_1", "fold_2", "test", "fold_1", "fold_2"]


# ---------------------------------------------------------------------------
# Step (b): every setting on every fold, on 300 made-up pixels
# ---------------------------------------------------------------------------
FOLD_DATA = {"target": "burned01", "variables": ["first", "second"],
             "random_seed": 1984, "n_folds": 3}
EXPERIMENT = {
    "model": {"architecture": "FeedforwardSingle", "hidden_size": [8], "dropout": [0.0]},
    "training": {"learning_rate": [0.01], "batch_size": 64, "max_epochs": 5, "patience": 3},
}


def make_pool(pixel_count=300):
    """Pixels with two random predictors; 'burned' when the first is above 0.6 (about 40%)."""
    generator = np.random.default_rng(1984)
    pool = pd.DataFrame({"cell_id": np.arange(1, pixel_count + 1),
                         "first": generator.random(pixel_count),
                         "second": generator.random(pixel_count)})
    pool["burned01"] = (pool["first"] > 0.6).astype(float)
    pool["fold"] = assign_folds(pool, "burned01", FOLD_DATA["n_folds"], seed=1984)
    return pool


def test_grid_has_every_combination():
    experiment = {"model": {"hidden_size": [128, 256], "dropout": [0.1, 0.2]},
                  "training": {"learning_rate": [1e-3, 5e-4, 1e-4]}}

    settings = grid_settings(experiment)

    assert len(settings) == 2 * 2 * 3
    assert {"hidden_size": 256, "dropout": 0.1, "learning_rate": 1e-4} in settings
    assert len({tuple(sorted(setting.items())) for setting in settings}) == 12   # no repeats


def test_one_fold_predicts_exactly_its_validation_pixels():
    pool = make_pool()
    setting = grid_settings(EXPERIMENT)[0]

    history, best_epoch, predictions = train_one_fold(pool, 2, setting, EXPERIMENT, FOLD_DATA, CPU)

    assert sorted(predictions["cell_id"]) == sorted(pool.loc[pool["fold"] == 2, "cell_id"])
    assert predictions["probability"].between(0, 1).all()
    assert 1 <= len(history) <= 5                   # never more than max_epochs
    assert 1 <= best_epoch <= len(history)


def test_scaler_is_fitted_on_all_training_pixels_and_nothing_else(monkeypatch):
    # Not on validation pixels (leakage), and not on the downsampled pixels only
    pool = make_pool()
    fitted_on = []

    class RecordingScaler(MinMaxScaler):
        """MinMaxScaler that notes which rows it was fitted on."""
        def fit(self, features, *arguments, **keywords):
            fitted_on.append(features.index)
            return super().fit(features, *arguments, **keywords)

    monkeypatch.setattr(run, "MinMaxScaler", RecordingScaler)   # swap in the recording version
    train_one_fold(pool, 2, grid_settings(EXPERIMENT)[0], EXPERIMENT, FOLD_DATA, CPU)

    assert fitted_on[0].equals(pool.index[pool["fold"] != 2])


def test_one_fold_gives_the_same_result_when_rerun():
    # The seed is reset inside train_one_fold, so earlier random numbers don't matter
    pool = make_pool()
    setting = grid_settings(EXPERIMENT)[0]

    _, _, first_run = train_one_fold(pool, 1, setting, EXPERIMENT, FOLD_DATA, CPU)
    torch.rand(100)                                  # use up some random numbers in between
    _, _, second_run = train_one_fold(pool, 1, setting, EXPERIMENT, FOLD_DATA, CPU)

    assert first_run.equals(second_run)


def test_cross_validation_files_cover_every_setting_and_fold(tmp_path):
    pool = make_pool()
    experiment = {**EXPERIMENT, "model": {**EXPERIMENT["model"], "hidden_size": [4, 8]}}   # 2 settings

    summary = cross_validate(pool, experiment, FOLD_DATA, CPU, tmp_path)

    folds = pd.read_csv(tmp_path / "cv_folds.csv")
    assert len(folds) == 2 * 3                                   # 2 settings x 3 folds
    results = pd.read_csv(tmp_path / "cv_results.csv")
    assert results["folds_done"].tolist() == [3, 3]
    assert results["validation_roc_auc_mean"].is_monotonic_decreasing   # best setting first
    assert summary["setting"].tolist() == results["setting"].tolist()
    history = pd.read_csv(tmp_path / "cv_history.csv")
    assert set(zip(history["setting"], history["fold"])) == set(zip(folds["setting"], folds["fold"]))
    # Every pool pixel is predicted exactly once per setting (by the model that didn't train on it)
    predictions = pd.read_parquet(tmp_path / "cv_predictions.parquet")
    for _, one_setting in predictions.groupby("setting"):
        assert sorted(one_setting["cell_id"]) == pool["cell_id"].tolist()


def test_results_are_saved_after_every_fold(tmp_path, monkeypatch):
    # Simulate a crash in the second fold: the first fold must already be on disk
    real_train_one_fold = run.train_one_fold
    calls = []

    def crash_on_second_fold(*arguments):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("simulated crash")
        return real_train_one_fold(*arguments)

    monkeypatch.setattr(run, "train_one_fold", crash_on_second_fold)   # swap in the crashing version
    with pytest.raises(RuntimeError, match="simulated crash"):
        cross_validate(make_pool(), EXPERIMENT, FOLD_DATA, CPU, tmp_path)

    assert len(pd.read_csv(tmp_path / "cv_folds.csv")) == 1


# ---------------------------------------------------------------------------
# Step (c): the final model, on a finished run folder of 360 made-up pixels
# ---------------------------------------------------------------------------
TWO_SETTINGS = {**EXPERIMENT, "model": {**EXPERIMENT["model"], "hidden_size": [4, 8]}}


def make_finished_run(run_dir, monkeypatch):
    """A run folder after steps (a) and (b), as train_final_model expects to find it.

    load_pixel_table is swapped for one that returns the made-up pixels.
    Returns the pool and test pixels.
    """
    historical_data = make_pool(360).drop(columns="fold")
    pool, test = hold_out_test(historical_data, "burned01", 0.2, seed=1984)
    pool["fold"] = assign_folds(pool, "burned01", FOLD_DATA["n_folds"], seed=1984)
    run_dir.mkdir()
    with open(run_dir / "config.yaml", "w") as file:
        yaml.safe_dump({"experiment": TWO_SETTINGS, "data": FOLD_DATA}, file)
    save_splits(pool, test, run_dir)
    cross_validate(pool, TWO_SETTINGS, FOLD_DATA, CPU, run_dir)
    monkeypatch.setattr(run, "load_pixel_table", lambda data: historical_data)
    return pool, test


def test_final_model_trains_the_best_setting_and_scores_only_test_pixels(tmp_path, monkeypatch):
    run_dir = tmp_path / "finished_run"
    _, test = make_finished_run(run_dir, monkeypatch)

    test_results = train_final_model(run_dir, CPU)

    best_row = pd.read_csv(run_dir / "cv_results.csv").iloc[0]   # best mean validation ROC AUC
    assert test_results["hidden_size"] == best_row["hidden_size"]
    assert test_results["epochs"] == round(best_row["best_epoch_median"])
    assert len(pd.read_csv(run_dir / "final_history.csv")) == test_results["epochs"]
    test_predictions = pd.read_parquet(run_dir / "test_predictions.parquet")
    assert sorted(test_predictions["cell_id"]) == sorted(test["cell_id"])
    saved_results = pd.read_csv(run_dir / "test_results.csv")
    assert saved_results.loc[0, "test_roc_auc"] == pytest.approx(test_results["test_roc_auc"])


def test_final_scaler_is_fitted_on_the_whole_pool_and_nothing_else(tmp_path, monkeypatch):
    # Not on test pixels (leakage), and not on the downsampled pixels only
    run_dir = tmp_path / "finished_run"
    pool, _ = make_finished_run(run_dir, monkeypatch)
    fitted_on = []

    class RecordingScaler(MinMaxScaler):
        """MinMaxScaler that keeps a copy of what it was fitted on."""
        def fit(self, features, *arguments, **keywords):
            fitted_on.append(features.copy())
            return super().fit(features, *arguments, **keywords)

    monkeypatch.setattr(run, "MinMaxScaler", RecordingScaler)
    # A class made inside a test can't be pickled; saving is checked in the next test
    monkeypatch.setattr(run, "save_scaler", lambda scaler, run_dir: None)
    train_final_model(run_dir, CPU)

    # Matched by value: the made-up predictors are random decimals, so no two pixels share one
    assert sorted(fitted_on[0]["first"]) == sorted(pool["first"])


def test_saved_model_and_scaler_reproduce_the_test_predictions(tmp_path, monkeypatch):
    # What predict.py will do: rebuild the model from model.pt and scaler.pkl alone
    run_dir = tmp_path / "finished_run"
    _, test = make_finished_run(run_dir, monkeypatch)
    test_results = train_final_model(run_dir, CPU)

    architecture = get_architecture(TWO_SETTINGS["model"]["architecture"])
    model = architecture(2, test_results["hidden_size"], test_results["dropout"])
    model.load_state_dict(torch.load(run_dir / "model.pt"))
    scaler = load_scaler(run_dir)
    loader = batch_loader(table_to_tensors(test, FOLD_DATA["variables"], scaler), 64, shuffle=False)
    reloaded = predict_probabilities(model, loader, CPU)

    saved = pd.read_parquet(run_dir / "test_predictions.parquet")
    compared = saved.merge(reloaded, on="cell_id", suffixes=("_saved", "_reloaded"))
    assert len(compared) == len(test)
    assert np.allclose(compared["probability_saved"], compared["probability_reloaded"])


def test_final_model_waits_for_cross_validation_to_finish(tmp_path, monkeypatch):
    run_dir = tmp_path / "finished_run"
    make_finished_run(run_dir, monkeypatch)
    folds = pd.read_csv(run_dir / "cv_folds.csv")
    folds.iloc[:-1].to_csv(run_dir / "cv_folds.csv", index=False)   # as if the last fold were still running

    with pytest.raises(RuntimeError, match="finish it"):
        train_final_model(run_dir, CPU)
    assert not (run_dir / "model.pt").exists()


def test_final_model_refuses_data_that_changed_since_the_run(tmp_path, monkeypatch):
    run_dir = tmp_path / "finished_run"
    make_finished_run(run_dir, monkeypatch)
    one_pixel_fewer = run.load_pixel_table(None).iloc[1:]
    monkeypatch.setattr(run, "load_pixel_table", lambda data: one_pixel_fewer)

    with pytest.raises(ValueError, match="no longer matches"):
        train_final_model(run_dir, CPU)
