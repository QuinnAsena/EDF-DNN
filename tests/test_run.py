"""Tests for edf_dnn.train.run: run folder, configs, pixel table, splits (step a),
training on the folds and saving the results (step b), the final model (step c),
the ensemble of random starts (step d); the same for the U-Net.

All writing goes to pytest's temporary folders, never to the real runs/.
Run with:  pixi run test
"""

import shutil

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import MinMaxScaler

import edf_dnn.train.run as run
from edf_dnn.data.batching import IGNORED_LABEL, batch_loader, table_to_tensors
from edf_dnn.data.blocks import assign_blocks
from edf_dnn.data.normalise import load_scaler
from edf_dnn.models import ARCHITECTURES, get_architecture
from edf_dnn.train.loop import MaskedBCEWithLogitsLoss, predict_probabilities
from edf_dnn.train.run import (
    REPO_ROOT,
    cross_validate,
    fold_split,
    grid_settings,
    load_pixel_table,
    make_splits,
    prepare_run_folder,
    record_data_file,
    save_splits,
    train_ensemble,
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


# ---------------------------------------------------------------------------
# Steps (a) and (b) on 400 made-up pixels: a 20 x 20 km square of 1 km
# pixels, in 2 km blocks (100 blocks of 4 pixels); two repeats, the second
# on blocks shifted by 1 km
# ---------------------------------------------------------------------------
FOLD_DATA = {"target": "burned01", "variables": ["first", "second"], "random_seed": 1984,
             "test_fraction": 0.2, "n_folds": 3, "block_size_km": 2, "n_repeats": 2,
             "grid": {"n_rows": 20, "n_columns": 20}}
EXPERIMENT = {
    "model": {"architecture": "FeedforwardSingle", "hidden_size": [8], "dropout": [0.0]},
    "training": {"learning_rate": [0.01], "batch_size": 64, "max_epochs": 5, "patience": 3},
}


def make_pixels(side=20):
    """side x side pixels of 1 km in cell order, two random predictors; 'burned' when the first is above 0.6."""
    generator = np.random.default_rng(1984)
    row, column = np.divmod(np.arange(side * side), side)
    pixels = pd.DataFrame({"cell_id": np.arange(1, side * side + 1),
                           "x": 500.0 + 1000 * column, "y": 500.0 + 1000 * (side - 1 - row),
                           "first": generator.random(side * side),
                           "second": generator.random(side * side)})
    pixels["burned01"] = (pixels["first"] > 0.6).astype(float)   # about 40% burned
    return pixels


def make_pool():
    """The made-up pixels' pool and its folds table, as make_splits gives them."""
    pool, _, folds = make_splits(make_pixels(), FOLD_DATA)
    return pool, folds


def test_splits_are_whole_blocks_in_test_folds_and_halves():
    pixels = make_pixels()

    pool, test, folds = make_splits(pixels, FOLD_DATA)

    # Every pixel in the pool or the test set, none in both, and no block in both
    assert sorted([*pool["cell_id"], *test["cell_id"]]) == pixels["cell_id"].tolist()
    assert set(pool["block_id"]).isdisjoint(test["block_id"])
    assert len(test) == pytest.approx(0.2 * len(pixels), abs=8)   # whole blocks of 4: close, not exact
    # Per repeat: one row per pool pixel, three folds, each with both halves
    assert folds["repeat"].unique().tolist() == [1, 2]
    for _, one_repeat in folds.groupby("repeat"):
        assert sorted(one_repeat["cell_id"]) == sorted(pool["cell_id"])
        assert sorted(one_repeat["fold"].unique()) == [1, 2, 3]
        assert set(one_repeat["half"]) == {1, 2}
        assert (one_repeat.groupby("fold")["half"].nunique() == 2).all()
        # Each block whole: in one fold and one half
        assert (one_repeat.groupby("block_id")[["fold", "half"]].nunique() == 1).all().all()


def test_named_test_blocks_replace_the_dealt_test_set():
    # make_pixels' 2 km blocks: column x // 2 km and row y // 2 km, 0 to 9
    pixels = make_pixels()
    named = {**FOLD_DATA, "test_blocks": [[0, 0], [4, 5], [9, 9]]}

    pool, test, folds = make_splits(pixels, named)

    # The three blocks of 4 pixels, and the rest dealt into folds as before
    assert len(test) == 12
    assert set(zip(test["x"] // 2000, test["y"] // 2000)) == {(0, 0), (4, 5), (9, 9)}
    assert sorted([*pool["cell_id"], *test["cell_id"]]) == pixels["cell_id"].tolist()
    assert sorted(folds.loc[folds["repeat"] == 1, "cell_id"]) == sorted(pool["cell_id"])


def test_repeats_deal_shifted_blocks_and_keep_the_test_set():
    pixels = make_pixels()

    pool, test, folds = make_splits(pixels, FOLD_DATA)

    first, second = folds[folds["repeat"] == 1], folds[folds["repeat"] == 2]
    # Repeat 1 is the test set's grid: the same blocks as splits.csv's
    assert first.set_index("cell_id")["block_id"].sort_index().equals(
        pool.set_index("cell_id")["block_id"].sort_index())
    # Repeat 2: blocks shifted by 2 km / 2 repeats = 1 km in x and y, the
    # same pixel groups as assign_blocks with that offset gives
    shifted = assign_blocks(pixels, block_size_km=2, offset_km=1).set_axis(pixels["cell_id"])
    pairs = second.assign(expected=second["cell_id"].map(shifted))[["block_id", "expected"]]
    assert len(pairs.drop_duplicates()) == pairs["block_id"].nunique() == pairs["expected"].nunique()
    # ... which cut across repeat 1's blocks, so the folds are new
    assert (second.groupby("block_id")["cell_id"].apply(
        lambda cells: first.set_index("cell_id").loc[cells, "block_id"].nunique()) > 1).any()
    compared = first.merge(second, on="cell_id", suffixes=("_first", "_second"))
    assert (compared["fold_first"] != compared["fold_second"]).any()


def test_distance_is_to_the_nearest_pixel_of_another_fold():
    pool, folds = make_pool()
    located = folds.merge(pool[["cell_id", "x", "y"]], on="cell_id")

    # Every pool pixel in every repeat, the slow way: its distance to each
    # pixel of another fold in the same repeat
    for _, pixel in located.iterrows():
        others = located[(located["repeat"] == pixel["repeat"]) & (located["fold"] != pixel["fold"])]
        nearest_km = np.hypot(others["x"] - pixel["x"], others["y"] - pixel["y"]).min() / 1000
        assert pixel["distance_km"] == pytest.approx(nearest_km)


def test_splits_files_list_every_pixel_once(tmp_path):
    pixels = make_pixels()
    pool, test, folds = make_splits(pixels, FOLD_DATA)

    save_splits(pool, test, folds, tmp_path)

    splits = pd.read_csv(tmp_path / "splits.csv")
    assert splits["cell_id"].tolist() == pixels["cell_id"].tolist()
    assert sorted(splits.loc[splits["split"] == "test", "cell_id"]) == sorted(test["cell_id"])
    assert sorted(splits.loc[splits["split"] == "pool", "cell_id"]) == sorted(pool["cell_id"])
    saved_folds = pd.read_parquet(tmp_path / "folds.parquet")
    pd.testing.assert_frame_equal(saved_folds,
                                  folds.sort_values(["repeat", "cell_id"]).reset_index(drop=True))


def test_fold_split_matches_pixels_to_their_fold_and_half_by_cell_id():
    pool, folds = make_pool()
    shuffled = folds.sample(frac=1, random_state=1984)   # the folds table's row order must not matter

    training, validation = fold_split(pool, shuffled, repeat=2, fold=2, data=FOLD_DATA)

    second_repeat = folds[folds["repeat"] == 2]
    in_fold_2 = second_repeat[second_repeat["fold"] == 2]
    assert sorted(training["cell_id"]) == sorted(second_repeat.loc[second_repeat["fold"] != 2, "cell_id"])
    compared = validation.merge(in_fold_2, on="cell_id", suffixes=("", "_expected"))
    assert len(compared) == len(validation) == len(in_fold_2)
    assert (compared["half"] == compared["half_expected"]).all()
    # Only what training needs
    assert list(training.columns) == ["cell_id", "burned01", "first", "second"]


def test_grid_has_every_combination():
    experiment = {"model": {"architecture": "FeedforwardTwo", "hidden_size": [128, 256], "dropout": [0.1, 0.2]},
                  "training": {"learning_rate": [1e-3, 5e-4, 1e-4]}}

    settings = grid_settings(experiment)

    assert len(settings) == 2 * 2 * 3
    assert {"hidden_size": 256, "dropout": 0.1, "learning_rate": 1e-4} in settings
    assert len({tuple(sorted(setting.items())) for setting in settings}) == 12   # no repeats


def test_early_stopping_sees_only_half_1_and_the_whole_fold_is_predicted(monkeypatch):
    pool, folds = make_pool()
    training, validation = fold_split(pool, folds, 1, 2, FOLD_DATA)
    watched = []
    real_fit = run.fit

    def recording_fit(model, training_loader, validation_loader, *arguments):
        """fit() that notes which pixels early stopping watches (the loader's cell_ids)."""
        watched.extend(validation_loader.dataset.tensors[2].tolist())
        return real_fit(model, training_loader, validation_loader, *arguments)

    monkeypatch.setattr(run, "fit", recording_fit)   # swap in the recording version
    history, best_epoch, predictions = train_one_fold(training, validation, grid_settings(EXPERIMENT)[0],
                                                      EXPERIMENT, FOLD_DATA, CPU)

    assert sorted(watched) == sorted(validation.loc[validation["half"] == 1, "cell_id"])
    # Every validation pixel predicted once, with its own half
    compared = predictions.merge(validation, on="cell_id", suffixes=("", "_expected"))
    assert len(compared) == len(predictions) == len(validation)
    assert (compared["half"] == compared["half_expected"]).all()
    assert predictions["probability"].between(0, 1).all()
    assert 1 <= len(history) <= 5                   # never more than max_epochs
    assert 1 <= best_epoch <= len(history)
    assert "stopping_half_roc_auc" in history.columns
    assert not any(name.startswith("validation_") for name in history.columns)


def test_scaler_is_fitted_on_all_training_pixels_and_nothing_else(monkeypatch):
    # Not on validation pixels (leakage), and not on the downsampled pixels only
    pool, folds = make_pool()
    training, validation = fold_split(pool, folds, 1, 2, FOLD_DATA)
    fitted_on = []

    class RecordingScaler(MinMaxScaler):
        """MinMaxScaler that notes which rows it was fitted on."""
        def fit(self, features, *arguments, **keywords):
            fitted_on.append(features.index)
            return super().fit(features, *arguments, **keywords)

    monkeypatch.setattr(run, "MinMaxScaler", RecordingScaler)   # swap in the recording version
    train_one_fold(training, validation, grid_settings(EXPERIMENT)[0], EXPERIMENT, FOLD_DATA, CPU)

    assert len(fitted_on) == 1                       # one scaler, used for both halves
    assert fitted_on[0].equals(training.index)


def test_one_fold_gives_the_same_result_when_rerun():
    # The seed is reset inside train_one_fold, so earlier random numbers don't matter
    pool, folds = make_pool()
    training, validation = fold_split(pool, folds, 1, 1, FOLD_DATA)
    setting = grid_settings(EXPERIMENT)[0]

    _, _, first_run = train_one_fold(training, validation, setting, EXPERIMENT, FOLD_DATA, CPU)
    torch.rand(100)                                  # use up some random numbers in between
    _, _, second_run = train_one_fold(training, validation, setting, EXPERIMENT, FOLD_DATA, CPU)

    assert first_run.equals(second_run)


def test_cross_validation_files_cover_every_setting_and_fold(tmp_path):
    pool, folds = make_pool()
    experiment = {**EXPERIMENT, "model": {**EXPERIMENT["model"], "hidden_size": [4, 8]}}   # 2 settings

    summary = cross_validate(pool, folds, experiment, FOLD_DATA, CPU, tmp_path)

    cv_folds = pd.read_csv(tmp_path / "cv_folds.csv")
    assert len(cv_folds) == 2 * 2 * 3                            # 2 settings x 2 repeats x 3 folds
    results = pd.read_csv(tmp_path / "cv_results.csv")
    assert results["folds_done"].tolist() == [6, 6]              # the mean is over repeats x folds
    assert results["validation_roc_auc_mean"].is_monotonic_decreasing   # best setting first
    assert "stopping_half_roc_auc_mean" in results.columns
    assert summary["setting"].tolist() == results["setting"].tolist()
    history = pd.read_csv(tmp_path / "cv_history.csv")
    runs = ["setting", "repeat", "fold"]
    assert set(map(tuple, history[runs].to_numpy())) == set(map(tuple, cv_folds[runs].to_numpy()))
    # Every pool pixel is predicted exactly once per setting and repeat (by
    # the model that didn't train on it)
    predictions = pd.read_parquet(tmp_path / "cv_predictions.parquet")
    for _, one_run in predictions.groupby(["setting", "repeat"]):
        assert sorted(one_run["cell_id"]) == sorted(pool["cell_id"])
    # Repeat 1 first, for every setting: the plain blocked result is complete early
    assert cv_folds["repeat"].tolist() == [1] * 6 + [2] * 6


def test_validation_scores_are_on_half_2_and_the_stopping_score_on_half_1(tmp_path):
    pool, folds = make_pool()

    cross_validate(pool, folds, EXPERIMENT, FOLD_DATA, CPU, tmp_path)

    cv_folds = pd.read_csv(tmp_path / "cv_folds.csv")
    # Each prediction with its half, from the folds table, matched by repeat and cell_id
    predictions = pd.read_parquet(tmp_path / "cv_predictions.parquet").merge(
        folds[["repeat", "cell_id", "half"]], on=["repeat", "cell_id"])
    for _, row in cv_folds.iterrows():
        one_fold = predictions[(predictions["setting"] == row["setting"])
                               & (predictions["repeat"] == row["repeat"])
                               & (predictions["fold"] == row["fold"])]
        half_1, half_2 = one_fold[one_fold["half"] == 1], one_fold[one_fold["half"] == 2]
        assert row["validation_roc_auc"] == pytest.approx(
            roc_auc_score(half_2["label"], half_2["probability"]))
        assert row["stopping_half_roc_auc"] == pytest.approx(
            roc_auc_score(half_1["label"], half_1["probability"]))
    # The model kept its best epoch on half 1: the history's half-1 score at
    # that epoch is the stopping score
    history = pd.read_csv(tmp_path / "cv_history.csv")
    best_epochs = cv_folds.merge(history, left_on=["setting", "repeat", "fold", "best_epoch"],
                                 right_on=["setting", "repeat", "fold", "epoch"],
                                 suffixes=("", "_history"))
    assert len(best_epochs) == len(cv_folds)
    assert best_epochs["stopping_half_roc_auc"].to_numpy() == pytest.approx(
        best_epochs["stopping_half_roc_auc_history"].to_numpy())


def test_every_training_gets_the_learning_rate_and_dropout_of_its_setting(tmp_path, monkeypatch):
    # A grid that varies learning rate and dropout. If either never reached
    # the model (or every training got the first setting), the grid search
    # would compare identical models, and its files would still look right
    real_new_model = run.new_model
    built = []

    def recording_new_model(setting, *arguments):
        """new_model() that notes what the optimizer and the dropout layers were given."""
        model, optimizer, loss_function = real_new_model(setting, *arguments)
        built.append({"learning_rate": optimizer.param_groups[0]["lr"],
                      "dropouts": {layer.p for layer in model.modules() if isinstance(layer, torch.nn.Dropout)}})
        return model, optimizer, loss_function

    monkeypatch.setattr(run, "new_model", recording_new_model)   # swap in the recording version
    experiment = {"model": {**EXPERIMENT["model"], "dropout": [0.0, 0.3]},
                  "training": {**EXPERIMENT["training"], "learning_rate": [0.01, 0.001]}}
    pool, folds = make_pool()
    cross_validate(pool, folds, experiment, FOLD_DATA, CPU, tmp_path)

    # One model per row of cv_folds.csv, in the order they were trained: each
    # got the values its row says it was trained with
    cv_folds = pd.read_csv(tmp_path / "cv_folds.csv")
    assert len(built) == len(cv_folds) == 4 * 2 * 3                 # 4 settings x 2 repeats x 3 folds
    for model_built, row in zip(built, cv_folds.to_dict("records")):
        assert model_built["learning_rate"] == row["learning_rate"]
        assert model_built["dropouts"] == {row["dropout"]}
    # and every setting was trained on every fold of every repeat
    trained = cv_folds.groupby(["learning_rate", "dropout"]).size()
    assert trained.to_dict() == {(0.001, 0.0): 6, (0.001, 0.3): 6, (0.01, 0.0): 6, (0.01, 0.3): 6}


def recording_training_tables(monkeypatch):
    """Swap run.make_loader for one that notes every table a model trains on; returns that list."""
    real_make_loader = run.make_loader
    trained_on = []

    def recording_make_loader(table, *arguments, **keywords):
        if keywords.get("training"):
            trained_on.append(table)
        return real_make_loader(table, *arguments, **keywords)

    monkeypatch.setattr(run, "make_loader", recording_make_loader)
    return trained_on


def assert_downsampled(trained_on, pixels):
    """All of `pixels`' burned pixels, as many of its unburned ones, and nothing else."""
    burned = pixels.loc[pixels["burned01"] == 1, "cell_id"]
    assert sorted(trained_on.loc[trained_on["burned01"] == 1, "cell_id"]) == sorted(burned)
    assert (trained_on["burned01"] == 0).sum() == len(burned)
    assert set(trained_on["cell_id"]) <= set(pixels["cell_id"])


def test_a_fold_trains_on_every_burned_pixel_and_as_many_unburned(monkeypatch):
    # The made-up pixels are about 40% burned: without downsampling, a model
    # would train on more unburned pixels than burned ones
    trained_on = recording_training_tables(monkeypatch)
    pool, folds = make_pool()
    training, validation = fold_split(pool, folds, 1, 2, FOLD_DATA)

    train_one_fold(training, validation, grid_settings(EXPERIMENT)[0], EXPERIMENT, FOLD_DATA, CPU)

    assert len(trained_on) == 1
    assert_downsampled(trained_on[0], training)


def test_balance_false_trains_on_every_training_pixel_at_the_real_share(tmp_path, monkeypatch):
    # The side check of 2026-12-28: an MLP or CNN with `balance: false` is not downsampled,
    # in a fold and in the final model; the default (no key) still is
    unbalanced = {**TWO_SETTINGS, "training": {**TWO_SETTINGS["training"], "balance": False}}
    assert run.downsamples(TWO_SETTINGS) and not run.downsamples(unbalanced)
    trained_on = recording_training_tables(monkeypatch)
    pool, folds = make_pool()
    training, validation = fold_split(pool, folds, 1, 2, FOLD_DATA)
    train_one_fold(training, validation, grid_settings(unbalanced)[0], unbalanced, FOLD_DATA, CPU)
    assert sorted(trained_on[0]["cell_id"]) == sorted(training["cell_id"])

    run_dir = tmp_path / "finished_run"
    pool, _ = make_finished_run(run_dir, monkeypatch, experiment=unbalanced)
    trained_on.clear()                                 # from here on: the final model only
    train_final_model(run_dir, CPU)
    assert len(trained_on) == 1 and sorted(trained_on[0]["cell_id"]) == sorted(pool["cell_id"])


@pytest.mark.parametrize("balance", ["no", 1, None])
def test_balance_must_be_true_or_false(balance):
    with pytest.raises(ValueError, match="balance must be true or false"):
        run.downsamples({**TWO_SETTINGS, "training": {**TWO_SETTINGS["training"], "balance": balance}})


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
    pool, folds = make_pool()
    with pytest.raises(RuntimeError, match="simulated crash"):
        cross_validate(pool, folds, EXPERIMENT, FOLD_DATA, CPU, tmp_path)

    assert len(pd.read_csv(tmp_path / "cv_folds.csv")) == 1


# ---------------------------------------------------------------------------
# Step (c): the final model, on a finished run folder of the 400 made-up pixels
# ---------------------------------------------------------------------------
TWO_SETTINGS = {"name": "finished_run", "device": "cpu", **EXPERIMENT,
                "model": {**EXPERIMENT["model"], "hidden_size": [4, 8]}}


DATA_FILE_RECORD = "file: points.csv\n1,234 bytes, modified 2026-12-10 09:00\n"


def make_finished_run(run_dir, monkeypatch, experiment=TWO_SETTINGS):
    """A run folder after steps (a) and (b), as train_final_model expects to find it.

    load_pixel_table is swapped for one that returns the made-up pixels, and
    data_file_record for one that describes an unchanged data file.
    Returns the pool and test pixels.
    """
    historical_data = make_pixels()
    pool, test, folds = make_splits(historical_data, FOLD_DATA)
    run_dir.mkdir()
    with open(run_dir / "config.yaml", "w") as file:
        yaml.safe_dump({"experiment": experiment, "data": FOLD_DATA}, file)
    (run_dir / "data_file.txt").write_text(DATA_FILE_RECORD)
    save_splits(pool, test, folds, run_dir)
    grid_pixels = historical_data if run.uses_grid(experiment) else None
    cross_validate(pool, folds, experiment, FOLD_DATA, CPU, run_dir, grid_pixels=grid_pixels)
    monkeypatch.setattr(run, "load_pixel_table", lambda data: historical_data)
    monkeypatch.setattr(run, "data_file_record", lambda data: DATA_FILE_RECORD)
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
    # Each test pixel's distance to the nearest pool pixel, checked the slow way
    pool = run.load_pixel_table(None).query("cell_id not in @test.cell_id")
    located = test_predictions.merge(test[["cell_id", "x", "y"]], on="cell_id")
    for _, pixel in located.iterrows():
        nearest_km = np.hypot(pool["x"] - pixel["x"], pool["y"] - pixel["y"]).min() / 1000
        assert pixel["distance_km"] == pytest.approx(nearest_km)
    saved_results = pd.read_csv(run_dir / "test_results.csv")
    assert saved_results.loc[0, "test_roc_auc"] == pytest.approx(test_results["test_roc_auc"])


def test_final_model_trains_the_winning_setting_for_the_median_best_epoch(tmp_path, monkeypatch):
    # Six trainings (1 setting x 2 repeats x 3 folds) whose best epochs are
    # set here: 1, 1, 2, 2, 5, 5. Median 2, mean 2.7 (rounds to 3), maximum 5,
    # so a final model trained for the mean or the maximum would show.
    # Elsewhere the best epochs fall wherever training puts them, which
    # needn't tell the three apart
    real_fit = run.fit
    best_epochs = iter([1, 1, 2, 2, 5, 5])

    def fit_with_known_best_epochs(*arguments):
        """The real fit (5 epochs: patience 100 never stops it), reporting the next best epoch from the list."""
        history, _ = real_fit(*arguments)
        return history, next(best_epochs)

    monkeypatch.setattr(run, "fit", fit_with_known_best_epochs)
    # One setting, with a dropout and learning rate that aren't the defaults
    experiment = {"name": "finished_run", "device": "cpu",
                  "model": {**EXPERIMENT["model"], "dropout": [0.3]},
                  "training": {**EXPERIMENT["training"], "learning_rate": [0.005], "patience": 100}}
    run_dir = tmp_path / "finished_run"
    make_finished_run(run_dir, monkeypatch, experiment)
    real_new_model = run.new_model
    built = []

    def recording_new_model(*arguments):
        model, optimizer, loss_function = real_new_model(*arguments)
        built.append((optimizer.param_groups[0]["lr"],
                      {layer.p for layer in model.modules() if isinstance(layer, torch.nn.Dropout)}))
        return model, optimizer, loss_function

    monkeypatch.setattr(run, "new_model", recording_new_model)
    test_results = train_final_model(run_dir, CPU)

    results = pd.read_csv(run_dir / "cv_results.csv")
    assert results.loc[0, "best_epoch_median"] == 2
    assert results.loc[0, "best_epoch_mean"] == pytest.approx(16 / 6)
    assert test_results["epochs"] == 2
    assert len(pd.read_csv(run_dir / "final_history.csv")) == 2
    assert built == [(0.005, {0.3})]                  # the final model got the winner's values


def test_the_final_model_trains_on_every_burned_pool_pixel_and_as_many_unburned(tmp_path, monkeypatch):
    run_dir = tmp_path / "finished_run"
    pool, _ = make_finished_run(run_dir, monkeypatch)
    trained_on = recording_training_tables(monkeypatch)   # from here on: the final model only

    train_final_model(run_dir, CPU)

    assert len(trained_on) == 1
    assert_downsampled(trained_on[0], pool)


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


def test_final_model_refuses_a_data_file_that_changed_since_the_run(tmp_path, monkeypatch):
    run_dir = tmp_path / "finished_run"
    make_finished_run(run_dir, monkeypatch)
    # The colleague updated the file: a new size and modified time
    monkeypatch.setattr(run, "data_file_record",
                        lambda data: "file: points.csv\n1,240 bytes, modified 2026-12-18 10:00\n")

    with pytest.raises(ValueError, match="changed since"):
        train_final_model(run_dir, CPU)
    assert not (run_dir / "model.pt").exists()


def test_final_model_refuses_data_that_changed_since_the_run(tmp_path, monkeypatch):
    run_dir = tmp_path / "finished_run"
    make_finished_run(run_dir, monkeypatch)
    one_pixel_fewer = run.load_pixel_table(None).iloc[1:]
    monkeypatch.setattr(run, "load_pixel_table", lambda data: one_pixel_fewer)

    with pytest.raises(ValueError, match="no longer matches"):
        train_final_model(run_dir, CPU)


# ---------------------------------------------------------------------------
# Resuming an interrupted run
# ---------------------------------------------------------------------------
def crash_on_training(number, monkeypatch):
    """Swap train_one_fold for a version that crashes on its `number`-th call."""
    real_train_one_fold = run.train_one_fold
    calls = []

    def crashing(*arguments):
        calls.append(1)
        if len(calls) == number:
            raise RuntimeError("simulated crash")
        return real_train_one_fold(*arguments)

    monkeypatch.setattr(run, "train_one_fold", crashing)


def test_resume_finishes_a_crashed_cross_validation_as_if_it_never_stopped(tmp_path, monkeypatch):
    pool, folds = make_pool()
    (tmp_path / "uninterrupted").mkdir()
    cross_validate(pool, folds, TWO_SETTINGS, FOLD_DATA, CPU, tmp_path / "uninterrupted")
    crashed = tmp_path / "crashed"
    crashed.mkdir()
    crash_on_training(5, monkeypatch)
    with pytest.raises(RuntimeError, match="simulated crash"):
        cross_validate(pool, folds, TWO_SETTINGS, FOLD_DATA, CPU, crashed)
    monkeypatch.undo()                               # the real train_one_fold again
    trained = []
    real_train_one_fold = run.train_one_fold
    monkeypatch.setattr(run, "train_one_fold",
                        lambda *arguments: trained.append(1) or real_train_one_fold(*arguments))

    cross_validate(pool, folds, TWO_SETTINGS, FOLD_DATA, CPU, crashed, resume=True)

    assert len(trained) == 2 * 2 * 3 - 4             # only the trainings not finished before the crash
    for name in ["cv_folds.csv", "cv_results.csv", "cv_history.csv"]:
        expected = pd.read_csv(tmp_path / "uninterrupted" / name).drop(columns="minutes", errors="ignore")
        resumed = pd.read_csv(crashed / name).drop(columns="minutes", errors="ignore")
        if name == "cv_results.csv":                 # minutes aren't in it, but the order of equal rows may be
            expected, resumed = expected.sort_values("setting"), resumed.sort_values("setting")
        pd.testing.assert_frame_equal(resumed.reset_index(drop=True), expected.reset_index(drop=True))
    pd.testing.assert_frame_equal(pd.read_parquet(crashed / "cv_predictions.parquet"),
                                  pd.read_parquet(tmp_path / "uninterrupted" / "cv_predictions.parquet"))


def test_resume_reruns_a_training_saved_only_in_part(tmp_path, monkeypatch):
    # As if the crash came after the predictions were written but before
    # cv_folds.csv: the last training's rows are in two files but not the third
    pool, folds = make_pool()
    crash_on_training(3, monkeypatch)
    with pytest.raises(RuntimeError, match="simulated crash"):
        cross_validate(pool, folds, EXPERIMENT, FOLD_DATA, CPU, tmp_path)
    monkeypatch.undo()
    cv_folds = pd.read_csv(tmp_path / "cv_folds.csv")
    cv_folds.iloc[:-1].to_csv(tmp_path / "cv_folds.csv", index=False)

    cross_validate(pool, folds, EXPERIMENT, FOLD_DATA, CPU, tmp_path, resume=True)

    runs = ["setting", "repeat", "fold"]
    resumed_folds = pd.read_csv(tmp_path / "cv_folds.csv")
    assert not resumed_folds.duplicated(runs).any() and len(resumed_folds) == 2 * 3
    predictions = pd.read_parquet(tmp_path / "cv_predictions.parquet")
    assert not predictions.duplicated([*runs, "cell_id"]).any()
    history = pd.read_csv(tmp_path / "cv_history.csv")
    assert not history.duplicated([*runs, "epoch"]).any()


def test_a_run_resumes_only_with_the_configs_and_data_it_started_with(tmp_path, monkeypatch):
    run_dir = tmp_path / "finished_run"
    make_finished_run(run_dir, monkeypatch)
    run.check_run_unchanged(run_dir, TWO_SETTINGS, FOLD_DATA)   # unchanged: no error

    with pytest.raises(ValueError, match="configs changed"):
        run.check_run_unchanged(run_dir, TWO_SETTINGS, {**FOLD_DATA, "n_folds": 4})
    monkeypatch.setattr(run, "data_file_record", lambda data: "file: points.csv\nanother version\n")
    with pytest.raises(ValueError, match="historical table changed"):
        run.check_run_unchanged(run_dir, TWO_SETTINGS, FOLD_DATA)


def test_no_partial_files_are_left_behind(tmp_path):
    pool, folds = make_pool()

    cross_validate(pool, folds, EXPERIMENT, FOLD_DATA, CPU, tmp_path)

    assert not list(tmp_path.glob("*.partial"))
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "cv_folds.csv", "cv_history.csv", "cv_predictions.parquet", "cv_results.csv"]


def test_main_resumes_an_interrupted_run_in_its_own_folder(tmp_path, monkeypatch):
    # A run whose last training never finished: main --resume runs only that
    # one, on the split saved in the folder, then the final model
    run_dir = tmp_path / "runs" / "finished_run"
    run_dir.parent.mkdir()
    make_finished_run(run_dir, monkeypatch)
    cv_folds = pd.read_csv(run_dir / "cv_folds.csv")
    cv_folds.iloc[:-1].to_csv(run_dir / "cv_folds.csv", index=False)
    monkeypatch.setattr(run, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(run, "load_configs", lambda path: (TWO_SETTINGS, FOLD_DATA))
    monkeypatch.setattr(run, "make_splits", lambda *arguments: pytest.fail("the saved split must be reused"))
    trained = []
    real_train_one_fold = run.train_one_fold
    monkeypatch.setattr(run, "train_one_fold",
                        lambda *arguments: trained.append(1) or real_train_one_fold(*arguments))
    monkeypatch.setattr(run, "N_STARTS", 1)

    run.main("any.yaml", resume=True)

    assert len(trained) == 1
    pd.testing.assert_frame_equal(pd.read_csv(run_dir / "cv_folds.csv").drop(columns="minutes"),
                                  cv_folds.drop(columns="minutes"))
    assert (run_dir / "model.pt").exists()                    # step (c)
    assert (run_dir / "ensemble_test_results.csv").exists()   # then step (d)


# ---------------------------------------------------------------------------
# CNNs: patches cut from the grid of the 400 made-up pixels (20 x 20 cells)
# ---------------------------------------------------------------------------
CNN_EXPERIMENT = {
    "name": "cnn_run", "device": "cpu",
    "model": {"architecture": "PatchCNN", "hidden_size": [8], "dropout": [0.0], "patch_size": [3]},
    "training": {"learning_rate": [0.01], "weight_decay": [0.0, 0.1], "batch_size": 64,
                 "max_epochs": 3, "patience": 2},
}


def test_grid_searches_patch_size_and_weight_decay_where_listed():
    settings = grid_settings(CNN_EXPERIMENT)

    assert len(settings) == 2                        # 1 x 1 x 1 x 1 patch size x 2 weight decays
    assert {setting["weight_decay"] for setting in settings} == {0.0, 0.1}
    assert all(setting["patch_size"] == 3 for setting in settings)
    assert set(grid_settings(EXPERIMENT)[0]) == {"hidden_size", "dropout", "learning_rate"}   # MLP: neither
    no_patch_size = {**CNN_EXPERIMENT, "model": {**CNN_EXPERIMENT["model"]}}
    del no_patch_size["model"]["patch_size"]
    with pytest.raises(ValueError, match="needs patch_size"):
        grid_settings(no_patch_size)


def test_a_cnn_gets_the_valid_channel_and_its_weight_decay():
    cnn, cnn_optimizer, _ = run.new_model(grid_settings(CNN_EXPERIMENT)[1], CNN_EXPERIMENT, FOLD_DATA, CPU)
    mlp, mlp_optimizer, _ = run.new_model(grid_settings(EXPERIMENT)[0], EXPERIMENT, FOLD_DATA, CPU)

    first_convolution = next(layer for layer in cnn.modules() if isinstance(layer, torch.nn.Conv2d))
    assert first_convolution.in_channels == 2 + 1     # two variables + valid
    assert cnn.patch_size == 3
    assert cnn_optimizer.param_groups[0]["weight_decay"] == 0.1
    assert mlp_optimizer.param_groups[0]["weight_decay"] == 0.0   # none unless the config searches it


def test_a_cnn_fold_cuts_patches_from_every_pixel_and_stops_on_half_1(monkeypatch):
    pixels = make_pixels()
    pool, _, folds = make_splits(pixels, FOLD_DATA)
    training, validation = fold_split(pool, folds, 1, 2, FOLD_DATA)
    on_grid, watched, patch_shapes = [], [], []
    real_table_to_grid, real_fit = run.table_to_grid, run.fit

    def recording_table_to_grid(table, *arguments):
        on_grid.append(sorted(table["cell_id"]))
        return real_table_to_grid(table, *arguments)

    def recording_fit(model, training_loader, validation_loader, *arguments):
        patch_shapes.append(tuple(next(iter(training_loader))[0].shape))
        watched.extend(validation_loader.dataset.cell_ids.tolist())
        return real_fit(model, training_loader, validation_loader, *arguments)

    monkeypatch.setattr(run, "table_to_grid", recording_table_to_grid)
    monkeypatch.setattr(run, "fit", recording_fit)
    _, best_epoch, predictions = train_one_fold(training, validation, grid_settings(CNN_EXPERIMENT)[0],
                                                CNN_EXPERIMENT, FOLD_DATA, CPU, grid_pixels=pixels)

    assert on_grid == [pixels["cell_id"].tolist()]   # one grid, of every pixel (test pixels' predictors too)
    assert patch_shapes == [(64, 3, 3, 3)]           # batch x (2 variables + valid) x 3 x 3
    assert sorted(watched) == sorted(validation.loc[validation["half"] == 1, "cell_id"])
    assert sorted(predictions["cell_id"]) == sorted(validation["cell_id"])
    assert 1 <= best_epoch <= 3


def test_a_cnn_run_trains_and_scores_its_final_model(tmp_path, monkeypatch):
    run_dir = tmp_path / "cnn_run"
    _, test = make_finished_run(run_dir, monkeypatch, experiment=CNN_EXPERIMENT)
    on_grid = []
    real_table_to_grid = run.table_to_grid
    monkeypatch.setattr(run, "table_to_grid",
                        lambda table, *arguments: on_grid.append(len(table)) or real_table_to_grid(table, *arguments))

    test_results = train_final_model(run_dir, CPU)

    assert on_grid == [len(make_pixels())]           # the test pixels' predictors are on the grid too

    best_row = pd.read_csv(run_dir / "cv_results.csv").iloc[0]
    assert test_results["patch_size"] == 3
    assert test_results["weight_decay"] == best_row["weight_decay"]
    test_predictions = pd.read_parquet(run_dir / "test_predictions.parquet")
    assert sorted(test_predictions["cell_id"]) == sorted(test["cell_id"])
    assert test_predictions["probability"].between(0, 1).all()


# ---------------------------------------------------------------------------
# Step (d): the ensemble of random starts, on a finished run folder of the
# 400 made-up pixels (2 repeats x 3 folds; 2 starts each keep it quick)
# ---------------------------------------------------------------------------
def test_ensemble_start_1_is_the_grid_search_training_of_the_best_setting(tmp_path, monkeypatch):
    run_dir = tmp_path / "finished_run"
    make_finished_run(run_dir, monkeypatch)

    train_ensemble(run_dir, CPU, n_starts=2)

    best_setting = pd.read_csv(run_dir / "cv_results.csv").loc[0, "setting"]
    cv_folds = pd.read_csv(run_dir / "cv_folds.csv")
    searched = cv_folds[cv_folds["setting"] == best_setting]
    starts = pd.read_csv(run_dir / "ensemble_folds.csv")
    assert len(starts) == 2 * 3 * 2
    assert starts["seed"].tolist() == [1984, 1985] * 6
    compared = starts[starts["start"] == 1].merge(searched, on=["repeat", "fold"], suffixes=("", "_searched"))
    assert len(compared) == 2 * 3
    assert (compared["best_epoch"] == compared["best_epoch_searched"]).all()
    assert np.allclose(compared["validation_roc_auc"], compared["validation_roc_auc_searched"])
    # ... down to every validation pixel's probability; start 2 is another model
    cv_predictions = pd.read_parquet(run_dir / "cv_predictions.parquet")
    cv_predictions = cv_predictions[cv_predictions["setting"] == best_setting]
    ensemble_predictions = pd.read_parquet(run_dir / "ensemble_predictions.parquet")
    keys = ["repeat", "fold", "cell_id"]
    for start, same in [(1, True), (2, False)]:
        one_start = ensemble_predictions[ensemble_predictions["start"] == start]
        pixels = one_start.merge(cv_predictions, on=keys, suffixes=("", "_searched"))
        assert len(pixels) == len(cv_predictions)
        assert np.allclose(pixels["probability"], pixels["probability_searched"]) == same


def test_ensemble_starts_train_on_the_same_pixels_from_different_weights(tmp_path, monkeypatch):
    run_dir = tmp_path / "finished_run"
    make_finished_run(run_dir, monkeypatch)
    trained_on = recording_training_tables(monkeypatch)   # from here on: the ensemble only

    train_ensemble(run_dir, CPU, n_starts=2)

    assert len(trained_on) == 2 * 3 * 2
    # A fold's two starts train one after the other, on the same downsampled pixels
    for first_start, second_start in zip(trained_on[::2], trained_on[1::2]):
        assert first_start["cell_id"].tolist() == second_start["cell_id"].tolist()
    one_fold = run_dir / "ensemble" / "repeat1_fold1"
    first_weights, second_weights = (torch.load(one_fold / f"start{start}.pt") for start in (1, 2))
    assert any(not torch.equal(first_weights[name], second_weights[name]) for name in first_weights)


def test_ensemble_stops_on_half_1_and_trains_on_no_test_pixel(tmp_path, monkeypatch):
    run_dir = tmp_path / "finished_run"
    _, test = make_finished_run(run_dir, monkeypatch)
    trained_on = recording_training_tables(monkeypatch)
    watched = []
    real_fit = run.fit

    def recording_fit(model, training_loader, validation_loader, *arguments):
        """fit() that notes which pixels early stopping watches (the loader's cell_ids)."""
        watched.append(sorted(validation_loader.dataset.tensors[2].tolist()))
        return real_fit(model, training_loader, validation_loader, *arguments)

    monkeypatch.setattr(run, "fit", recording_fit)
    train_ensemble(run_dir, CPU, n_starts=2)

    folds = pd.read_parquet(run_dir / "folds.parquet")
    half_1 = folds[folds["half"] == 1]
    expected = [sorted(half_1.loc[(half_1["repeat"] == repeat) & (half_1["fold"] == fold), "cell_id"])
                for repeat in (1, 2) for fold in (1, 2, 3) for _ in range(2)]   # each fold's half 1, twice
    assert watched == expected
    assert all(set(test["cell_id"]).isdisjoint(table["cell_id"]) for table in trained_on)


def test_ensemble_test_probability_is_the_mean_of_its_saved_models(tmp_path, monkeypatch):
    # What predict.py will do: rebuild every model from its weights and its fold's scaler
    run_dir = tmp_path / "finished_run"
    _, test = make_finished_run(run_dir, monkeypatch)

    results = train_ensemble(run_dir, CPU, n_starts=2)

    best = pd.read_csv(run_dir / "cv_results.csv").iloc[0]
    architecture = get_architecture(TWO_SETTINGS["model"]["architecture"])
    by_model = []
    for fold_dir in sorted((run_dir / "ensemble").iterdir()):
        loader = batch_loader(table_to_tensors(test, FOLD_DATA["variables"], load_scaler(fold_dir)), 64,
                              shuffle=False)
        for start in (1, 2):
            model = architecture(2, int(best["hidden_size"]), best["dropout"])
            model.load_state_dict(torch.load(fold_dir / f"start{start}.pt"))
            by_model.append(predict_probabilities(model, loader, CPU).set_index("cell_id")["probability"])
    by_model = pd.concat(by_model, axis=1)
    assert by_model.shape[1] == results["n_models"] == 2 * 3 * 2
    saved = pd.read_parquet(run_dir / "ensemble_test_predictions.parquet").set_index("cell_id")
    assert sorted(saved.index) == sorted(test["cell_id"])
    assert np.allclose(saved["probability"], by_model.mean(axis=1).loc[saved.index])
    assert np.allclose(saved["probability_sd"], by_model.std(axis=1).loc[saved.index])
    assert results["test_roc_auc"] == pytest.approx(roc_auc_score(saved["label"], saved["probability"]))
    assert pd.read_csv(run_dir / "ensemble_test_results.csv").loc[0, "n_models"] == 12


def test_ensemble_cross_validation_scores_the_average_of_the_starts_on_half_2(tmp_path, monkeypatch):
    run_dir = tmp_path / "finished_run"
    make_finished_run(run_dir, monkeypatch)

    results = train_ensemble(run_dir, CPU, n_starts=2)

    predictions = pd.read_parquet(run_dir / "ensemble_predictions.parquet")
    halves = pd.read_parquet(run_dir / "folds.parquet")[["repeat", "cell_id", "half"]]
    averaged = (predictions.groupby(["repeat", "fold", "cell_id"], as_index=False)
                .agg(label=("label", "first"), probability=("probability", "mean"))
                .merge(halves, on=["repeat", "cell_id"]))
    per_fold = pd.read_csv(run_dir / "ensemble_results.csv").set_index(["repeat", "fold"])
    for (repeat, fold), one_fold in averaged[averaged["half"] == 2].groupby(["repeat", "fold"]):
        expected = roc_auc_score(one_fold["label"], one_fold["probability"])
        assert per_fold.loc[(repeat, fold), "validation_roc_auc"] == pytest.approx(expected)
    assert results["validation_roc_auc_mean"] == pytest.approx(per_fold["validation_roc_auc"].mean())
    starts = pd.read_csv(run_dir / "ensemble_folds.csv")
    assert results["one_start_validation_roc_auc_mean"] == pytest.approx(starts["validation_roc_auc"].mean())



def test_ensemble_saves_each_fold_s_scaler_fitted_on_its_training_pixels_only(tmp_path, monkeypatch):
    # Every pixel of the other folds, before downsampling: no validation or
    # test pixel, and not the downsampled pixels only
    run_dir = tmp_path / "finished_run"
    pool, _ = make_finished_run(run_dir, monkeypatch)

    train_ensemble(run_dir, CPU, n_starts=2)

    folds = pd.read_parquet(run_dir / "folds.parquet")
    variables = FOLD_DATA["variables"]
    minima = set()
    for repeat in (1, 2):
        for fold in (1, 2, 3):
            training, _ = fold_split(pool, folds, repeat, fold, FOLD_DATA)
            scaler = load_scaler(run_dir / "ensemble" / f"repeat{repeat}_fold{fold}")
            assert np.allclose(scaler.data_min_, training[variables].min())
            assert np.allclose(scaler.data_max_, training[variables].max())
            minima.add(tuple(scaler.data_min_))
    assert len(minima) > 1                            # one scaler per fold, not one for all


def test_every_start_predicts_its_fold_s_pixels_with_its_best_epoch_s_weights(tmp_path, monkeypatch):
    run_dir = tmp_path / "finished_run"
    pool, _ = make_finished_run(run_dir, monkeypatch)

    train_ensemble(run_dir, CPU, n_starts=2)

    patience, max_epochs = TWO_SETTINGS["training"]["patience"], TWO_SETTINGS["training"]["max_epochs"]
    folds = pd.read_parquet(run_dir / "folds.parquet")
    starts = pd.read_csv(run_dir / "ensemble_folds.csv")
    history = pd.read_csv(run_dir / "ensemble_history.csv")
    predictions = (pd.read_parquet(run_dir / "ensemble_predictions.parquet")
                   .merge(folds[["repeat", "cell_id", "half"]], on=["repeat", "cell_id"])
                   .merge(pool[["cell_id", "burned01"]], on="cell_id"))
    assert (predictions["label"] == predictions["burned01"]).all()   # each pixel's own label
    keys = ["repeat", "fold", "start"]
    for (repeat, fold, start), one_start in predictions.groupby(keys):
        # Exactly the fold's pixels, each once
        in_fold = folds[(folds["repeat"] == repeat) & (folds["fold"] == fold)]
        assert sorted(one_start["cell_id"]) == sorted(in_fold["cell_id"])
        row = starts[(starts["repeat"] == repeat) & (starts["fold"] == fold) & (starts["start"] == start)].iloc[0]
        curve = history[(history["repeat"] == repeat) & (history["fold"] == fold) & (history["start"] == start)]
        # The best epoch is the first with the highest half-1 ROC AUC, and
        # training ran `patience` epochs past it (or stopped at the cap)
        assert row["best_epoch"] == curve.loc[curve["stopping_half_roc_auc"].idxmax(), "epoch"]
        assert row["epochs_run"] == len(curve) == min(row["best_epoch"] + patience, max_epochs)
        # The saved predictions come from the best epoch's weights: their
        # half-1 ROC AUC is the curve's at that epoch
        half_1 = one_start[one_start["half"] == 1]
        recomputed = roc_auc_score(half_1["label"], half_1["probability"])
        assert recomputed == pytest.approx(curve["stopping_half_roc_auc"].max())
        assert row["stopping_half_roc_auc"] == pytest.approx(recomputed)


def test_ensemble_resumes_after_a_crash_as_if_it_never_stopped(tmp_path, monkeypatch):
    uninterrupted, crashed = tmp_path / "uninterrupted", tmp_path / "crashed"
    make_finished_run(uninterrupted, monkeypatch)
    train_ensemble(uninterrupted, CPU, n_starts=2)
    make_finished_run(crashed, monkeypatch)
    real_train_model_on_fold = run.train_model_on_fold
    calls = []

    def crash_on_fifth(*arguments, **keywords):
        calls.append(1)
        if len(calls) == 5:
            raise RuntimeError("simulated crash")
        return real_train_model_on_fold(*arguments, **keywords)

    monkeypatch.setattr(run, "train_model_on_fold", crash_on_fifth)
    with pytest.raises(RuntimeError, match="simulated crash"):
        train_ensemble(crashed, CPU, n_starts=2)
    calls.clear()
    monkeypatch.setattr(run, "train_model_on_fold",
                        lambda *arguments, **keywords: calls.append(1) or real_train_model_on_fold(*arguments,
                                                                                                    **keywords))

    train_ensemble(crashed, CPU, n_starts=2)

    assert len(calls) == 2 * 3 * 2 - 4                # only the trainings not finished before the crash
    pd.testing.assert_frame_equal(pd.read_csv(crashed / "ensemble_folds.csv").drop(columns="minutes"),
                                  pd.read_csv(uninterrupted / "ensemble_folds.csv").drop(columns="minutes"))
    pd.testing.assert_frame_equal(pd.read_parquet(crashed / "ensemble_test_predictions.parquet"),
                                  pd.read_parquet(uninterrupted / "ensemble_test_predictions.parquet"))


def test_ensemble_waits_for_cross_validation_and_refuses_changed_data(tmp_path, monkeypatch):
    run_dir = tmp_path / "finished_run"
    make_finished_run(run_dir, monkeypatch)
    cv_folds = pd.read_csv(run_dir / "cv_folds.csv")
    cv_folds.iloc[:-1].to_csv(run_dir / "cv_folds.csv", index=False)   # as if the last fold were still running

    with pytest.raises(RuntimeError, match="finish it"):
        train_ensemble(run_dir, CPU, n_starts=2)
    cv_folds.to_csv(run_dir / "cv_folds.csv", index=False)
    monkeypatch.setattr(run, "data_file_record", lambda data: "file: points.csv\nanother version\n")
    with pytest.raises(ValueError, match="changed since"):
        train_ensemble(run_dir, CPU, n_starts=2)
    assert not (run_dir / "ensemble").exists()


def test_a_cnn_ensemble_scores_the_test_set_with_every_fold_s_grid(tmp_path, monkeypatch):
    run_dir = tmp_path / "cnn_run"
    _, test = make_finished_run(run_dir, monkeypatch, experiment=CNN_EXPERIMENT)
    on_grid = []
    real_table_to_grid = run.table_to_grid
    monkeypatch.setattr(run, "table_to_grid",
                        lambda table, *arguments: on_grid.append(len(table)) or real_table_to_grid(table, *arguments))

    results = train_ensemble(run_dir, CPU, n_starts=2)

    assert on_grid == [len(make_pixels())] * (2 * 3 * 2)   # one grid of every pixel per training
    assert results["n_models"] == 12 and results["patch_size"] == 3
    saved = pd.read_parquet(run_dir / "ensemble_test_predictions.parquet").set_index("cell_id")
    assert sorted(saved.index) == sorted(test["cell_id"])
    assert saved["probability"].between(0, 1).all()
    # Rebuilt from the saved files alone: each fold's scaler scales the whole
    # grid again, every model of that fold cuts its test patches from it
    setting = {"hidden_size": 8, "dropout": 0.0, "learning_rate": 0.01, "patch_size": 3,
               "weight_decay": results["weight_decay"]}
    by_model = []
    for fold_dir in sorted((run_dir / "ensemble").iterdir()):
        scaler = load_scaler(fold_dir)
        grid = real_table_to_grid(make_pixels(), FOLD_DATA["variables"], scaler, (20, 20))
        loader = run.make_loader(test, scaler, grid, setting, CNN_EXPERIMENT, FOLD_DATA)
        for start in (1, 2):
            model = get_architecture("PatchCNN")(2 + 1, 3, 8, 0.0)
            model.load_state_dict(torch.load(fold_dir / f"start{start}.pt"))
            by_model.append(predict_probabilities(model, loader, CPU).set_index("cell_id")["probability"])
    by_model = pd.concat(by_model, axis=1)
    assert np.allclose(saved["probability"], by_model.mean(axis=1).loc[saved.index])


def test_main_ensemble_only_runs_step_d_alone(tmp_path, monkeypatch):
    run_dir = tmp_path / "runs" / "finished_run"
    run_dir.parent.mkdir()
    make_finished_run(run_dir, monkeypatch)
    monkeypatch.setattr(run, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(run, "load_configs", lambda path: (TWO_SETTINGS, FOLD_DATA))
    monkeypatch.setattr(run, "cross_validate", lambda *arguments: pytest.fail("step (b) must not run"))
    monkeypatch.setattr(run, "train_final_model", lambda *arguments: pytest.fail("step (c) must not run"))
    monkeypatch.setattr(run, "N_STARTS", 1)

    run.main("any.yaml", ensemble_only=True)

    assert len(pd.read_csv(run_dir / "ensemble_folds.csv")) == 2 * 3 * 1
    assert not (run_dir / "model.pt").exists()


# ---------------------------------------------------------------------------
# The U-Net: tiles of 16 cells on the 20 x 20 made-up grid (9 tiles), no
# downsampling, the masked loss; the same steps and files as the others
# ---------------------------------------------------------------------------
UNET_EXPERIMENT = {
    "name": "unet_run", "device": "cpu",
    "model": {"architecture": "UNet", "base_maps": [4], "tile_size": [16], "dropout": [0.0]},
    "training": {"learning_rate": [0.01], "weight_decay": [0.0, 0.1], "batch_size": 512,
                 "max_epochs": 3, "patience": 2},
}


def labelled_cells(loader):
    """The cell_ids that carry a label on any of a tile loader's tiles (read from its dataset, no shuffling)."""
    dataset = loader.dataset
    _, labels, cell_ids = dataset[list(range(len(dataset)))]
    return set(cell_ids[labels != IGNORED_LABEL].tolist())


def answered_cells(loader):
    """The cell_ids a prediction loader's tiles answer for, as many times as they do."""
    dataset = loader.dataset
    _, _, cell_ids = dataset[list(range(len(dataset)))]
    return sorted(cell_ids[cell_ids > 0].tolist())


def test_grid_searches_base_maps_and_tile_size_for_the_unet():
    settings = grid_settings(UNET_EXPERIMENT)

    assert len(settings) == 2                        # 1 x 1 x 1 x 1 x 2 weight decays
    assert set(settings[0]) == {"base_maps", "tile_size", "dropout", "learning_rate", "weight_decay"}
    no_tile_size = {**UNET_EXPERIMENT, "model": {**UNET_EXPERIMENT["model"]}}
    del no_tile_size["model"]["tile_size"]
    with pytest.raises(ValueError, match="needs tile_size"):
        grid_settings(no_tile_size)


def test_grid_searches_levels_for_the_unet_where_listed_and_refuses_tiles_it_cannot_halve():
    with_levels = {**UNET_EXPERIMENT, "model": {**UNET_EXPERIMENT["model"], "levels": [2, 4]}}
    settings = grid_settings(with_levels)

    assert len(settings) == 4                        # 2 levels x 2 weight decays
    assert sorted({setting["levels"] for setting in settings}) == [2, 4]
    assert "levels" not in grid_settings(UNET_EXPERIMENT)[0]   # not listed: the U-Net's default
    # 16 cells halve 4 times (16 / 2^4 = 1) but not 5: refused before any training
    too_deep = {**UNET_EXPERIMENT, "model": {**UNET_EXPERIMENT["model"], "levels": [3, 5]}}
    with pytest.raises(ValueError, match="doesn't divide by 2\\^5"):
        grid_settings(too_deep)


@pytest.mark.parametrize("levels", [None, 2, 4])
def test_a_unet_is_built_with_its_setting_s_levels(levels):
    setting = {"base_maps": 4, "tile_size": 16, "dropout": 0.0, "learning_rate": 0.01}
    if levels is not None:
        setting["levels"] = levels
    model, _, _ = run.new_model(setting, UNET_EXPERIMENT, FOLD_DATA, CPU)

    assert model.levels == (3 if levels is None else levels)   # 3: the U-Net's default, as before
    assert len(model.down) == model.levels


def test_a_unet_run_with_levels_reads_them_back_as_whole_numbers(tmp_path, monkeypatch):
    # finished_run reads the chosen setting from cv_results.csv, where
    # numbers can come back as decimals (3.0): a model of 3.0 levels can't
    # be built, so levels must come back whole, and the saved weights must
    # fit the model rebuilt from them
    experiment = {**UNET_EXPERIMENT, "model": {**UNET_EXPERIMENT["model"], "levels": [2, 3]},
                  "training": {**UNET_EXPERIMENT["training"], "weight_decay": [0.0]}}
    run_dir = tmp_path / "unet_levels_run"
    make_finished_run(run_dir, monkeypatch, experiment=experiment)

    _, _, best_row, setting = run.finished_run(run_dir)
    test_results = train_final_model(run_dir, CPU)
    train_ensemble(run_dir, CPU, n_starts=1)

    assert isinstance(setting["levels"], int) and setting["levels"] == int(best_row["levels"])
    assert test_results["levels"] == setting["levels"]
    for fold_dir in sorted((run_dir / "ensemble").iterdir()):
        model = get_architecture("UNet")(2 + 1, 4, 0.0, levels=setting["levels"])
        model.load_state_dict(torch.load(fold_dir / "start1.pt"))   # fails if the depth differs


def test_a_unet_is_never_downsampled_and_refuses_balance_true():
    unet = yaml.safe_load(open(REPO_ROOT / "configs" / "experiments" / "unet.yaml"))
    assert not run.downsamples(unet)
    assert not run.downsamples({**unet, "training": {**unet["training"], "balance": False}})
    with pytest.raises(ValueError, match="can't be downsampled"):
        run.downsamples({**unet, "training": {**unet["training"], "balance": True}})


def test_a_unet_gets_the_valid_channel_the_masked_loss_and_its_weight_decay():
    unet, optimizer, loss_function = run.new_model(grid_settings(UNET_EXPERIMENT)[1], UNET_EXPERIMENT,
                                                   FOLD_DATA, CPU)

    first_convolution = next(layer for layer in unet.modules() if isinstance(layer, torch.nn.Conv2d))
    assert first_convolution.in_channels == 2 + 1     # two variables + valid
    assert first_convolution.out_channels == 4        # base_maps
    assert isinstance(loss_function, MaskedBCEWithLogitsLoss)
    assert optimizer.param_groups[0]["weight_decay"] == 0.1


def test_a_unet_fold_learns_from_every_training_pixel_and_stops_on_half_1(monkeypatch):
    pixels = make_pixels()
    pool, _, folds = make_splits(pixels, FOLD_DATA)
    training, validation = fold_split(pool, folds, 1, 2, FOLD_DATA)
    seen = {}
    real_fit = run.fit

    def recording_fit(model, training_loader, validation_loader, *arguments):
        seen["labelled"] = labelled_cells(training_loader)
        seen["watched"] = answered_cells(validation_loader)
        seen["tiles"] = tuple(next(iter(training_loader))[0].shape)
        return real_fit(model, training_loader, validation_loader, *arguments)

    monkeypatch.setattr(run, "fit", recording_fit)
    _, best_epoch, predictions = train_one_fold(training, validation, grid_settings(UNET_EXPERIMENT)[0],
                                                UNET_EXPERIMENT, FOLD_DATA, CPU, grid_pixels=pixels)

    # Every training pixel, burned and unburned (not downsampled: the made-up
    # pixels are about 40% burned), and no pixel of another fold or the test set
    assert seen["labelled"] == set(training["cell_id"])
    assert (training["burned01"] == 0).sum() > (training["burned01"] == 1).sum()
    assert seen["tiles"] == (2, 3, 16, 16)            # 512 cells per batch = 2 tiles of 16 x 16
    assert seen["watched"] == sorted(validation.loc[validation["half"] == 1, "cell_id"])
    assert sorted(predictions["cell_id"]) == sorted(validation["cell_id"])   # each pixel once
    assert 1 <= best_epoch <= 3


def test_a_unet_run_trains_its_final_model_and_ensemble_from_the_saved_files(tmp_path, monkeypatch):
    run_dir = tmp_path / "unet_run"
    pool, test = make_finished_run(run_dir, monkeypatch, experiment=UNET_EXPERIMENT)
    trained_on = recording_training_tables(monkeypatch)

    test_results = train_final_model(run_dir, CPU)
    ensemble_results = train_ensemble(run_dir, CPU, n_starts=2)

    # Step (c): the whole pool, not downsampled; step (d): each fold's training pixels
    assert sorted(trained_on[0]["cell_id"]) == sorted(pool["cell_id"])
    assert all(set(test["cell_id"]).isdisjoint(table["cell_id"]) for table in trained_on)
    assert test_results["tile_size"] == 16 and test_results["base_maps"] == 4
    assert ensemble_results["n_models"] == 2 * 3 * 2
    for file in ("test_predictions.parquet", "ensemble_test_predictions.parquet"):
        saved = pd.read_parquet(run_dir / file)
        assert sorted(saved["cell_id"]) == sorted(test["cell_id"])   # every test pixel once
        assert saved["probability"].between(0, 1).all()

    # Start 1 of each fold is the grid search's training of the best setting
    best_setting = pd.read_csv(run_dir / "cv_results.csv").loc[0, "setting"]
    cv_predictions = pd.read_parquet(run_dir / "cv_predictions.parquet")
    cv_predictions = cv_predictions[cv_predictions["setting"] == best_setting]
    start_1 = pd.read_parquet(run_dir / "ensemble_predictions.parquet").query("start == 1")
    paired = start_1.merge(cv_predictions, on=["repeat", "fold", "cell_id"], suffixes=("", "_searched"))
    assert len(paired) == len(cv_predictions)
    assert np.allclose(paired["probability"], paired["probability_searched"])

    # Rebuilt from the saved files alone, as predict.py will: each fold's
    # scaler scales the grid, every model of the fold predicts the test tiles
    setting = {"base_maps": 4, "tile_size": 16, "dropout": 0.0, "learning_rate": 0.01,
               "weight_decay": ensemble_results["weight_decay"]}
    by_model = []
    for fold_dir in sorted((run_dir / "ensemble").iterdir()):
        scaler = load_scaler(fold_dir)
        grid = run.table_to_grid(make_pixels(), FOLD_DATA["variables"], scaler, (20, 20))
        loader = run.make_loader(test, scaler, grid, setting, UNET_EXPERIMENT, FOLD_DATA)
        for start in (1, 2):
            model = get_architecture("UNet")(2 + 1, 4, 0.0)
            model.load_state_dict(torch.load(fold_dir / f"start{start}.pt"))
            by_model.append(predict_probabilities(model, loader, CPU).set_index("cell_id")["probability"])
    saved = pd.read_parquet(run_dir / "ensemble_test_predictions.parquet").set_index("cell_id")
    assert np.allclose(saved["probability"], pd.concat(by_model, axis=1).mean(axis=1).loc[saved.index])
