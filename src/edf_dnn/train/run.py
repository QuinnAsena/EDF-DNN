"""Entry point: train one experiment described by a config file.

Usage (from the repo root):
    pixi run python -m edf_dnn.train.run configs/experiments/mlp_two_layer.yaml
    pixi run python -m edf_dnn.train.run configs/experiments/mlp_two_layer.yaml --final-only
    pixi run python -m edf_dnn.train.run configs/experiments/mlp_two_layer.yaml --resume
    pixi run python -m edf_dnn.train.run configs/experiments/mlp_two_layer.yaml --ensemble-only

Reads the experiment config plus configs/data.yaml, and writes everything to
runs/<experiment name>/. If that folder already exists, the run stops unless
the config sets `overwrite: true`. With --final-only, only step (c) runs, on
the existing run folder, once its cross-validation has finished;
--ensemble-only, likewise, runs only step (d), and started again after a
stop it keeps the trainings it finished. With --resume, an interrupted run
continues in its folder: the trainings it finished are kept and the rest
run, if the configs and the data file are unchanged since it started.

Four steps:
  (a) configs, run folder, pixel table; the test set, folds and halves
  (b) every hyperparameter setting on every fold of every repeat
  (c) final model: the best setting retrained on the whole pool, scored once on the test set
  (d) ensemble: the best setting from N_STARTS random starts on every fold of
      every repeat, each stopped early on its fold's half 1; the average of
      all their predictions scores the test set once (NOTES 2026-12-22)

The split is spatial (data/blocks.py): the test set is whole blocks of the
grid (block_size_km in data.yaml), and the rest, the pool, is dealt into
n_folds folds, whole blocks at a time. Each fold's blocks are dealt again
into two halves. When a fold validates, half 1 chooses the epoch (early
stopping) and half 2 gives the scores: the scores then come from pixels
that had no say in the epoch, so they are not flattered by that choice
(NOTES 2026-12-17; reports/modelling_process.qmd).

Three kinds of model, the same steps for each: the MLPs see one pixel's
row of the table; the CNNs a patch cut from the predictor grid around
the pixel; the U-Net a tile of that grid, predicting all of its cells at
once (its labels only on the pixels it may learn from: TileDataset, and
MaskedBCEWithLogitsLoss). Every model's predictions come out one row per
pixel, so the steps and files below are the same for all of them.

With n_repeats > 1 (repeated spatial cross-validation) the pool is dealt
into folds and halves again on block grids shifted by a fraction of a
block, while the test set stays put. Every setting is trained on every
fold of every repeat, and the best setting is the one with the best mean
over all of them. Repeat 1 runs first for every setting, so the plain
blocked result is complete early.

Files in runs/<name>/:
  config.yaml, git_commit.txt  (a) what produced the run
  data_file.txt                (a) which version of the historical table it read (size, modified time)
  splits.csv                   (a) every pixel: test or pool, and its block
  folds.parquet                (a) every pool pixel's fold and half per repeat, and its distance to the nearest
                                   training pixel when its fold validates (joined to the cv_ files by repeat and cell_id)
  cv_folds.csv                 (b) one row per setting, repeat and fold: best epoch, minutes, validation metrics
                                   (on half 2), and stopping_half_roc_auc (on half 1, to compare)
  cv_results.csv               (b) one row per setting: mean and sd over its repeats x folds, best first
  cv_history.csv               (b) every epoch of every setting, repeat and fold: training loss, metrics on
                                   half 1 (the learning curves early stopping watched)
  cv_predictions.parquet       (b) every validation pixel's probability (both halves), per setting, repeat and fold
  model.pt, scaler.pkl         (c) the final model's weights and its scaler (what predict.py loads)
  final_history.csv            (c) the final model's training loss per epoch
  test_predictions.parquet     (c) every test pixel's probability, and its distance to the nearest pool pixel
  test_results.csv             (c) one row: the setting, its epochs, the test metrics
  ensemble/repeat<r>_fold<f>/  (d) per fold: scaler.pkl; per start s: start<s>.pt (weights), start<s>.csv
                                   (its scores, written last), start<s>_history.csv, start<s>_validation.parquet,
                                   start<s>_test.parquet (its probability for every test pixel)
  ensemble_git_commit.txt      (d) the code that trained the ensemble (git_commit.txt names step (b)'s)
  ensemble_folds.csv           (d) one row per repeat, fold and start: seed, best epoch, minutes, scores
                                   (half 2), as in cv_folds.csv
  ensemble_results.csv         (d) one row per repeat and fold: the average of its starts, scored on half 2
  ensemble_history.csv         (d) every epoch of every start: training loss, metrics on half 1
  ensemble_predictions.parquet (d) every validation pixel's probability, per repeat, fold and start
  ensemble_test_predictions.parquet (d) every test pixel: the mean probability over all the models, their sd
                                   (how much they disagree), and its distance to the nearest pool pixel
  ensemble_test_results.csv    (d) one row: the setting, the number of models, cross-validation's means
                                   (one start, and the average of the starts), the test metrics
The cv_ files are rewritten after every fold, so a crash loses only the fold in progress
(--resume picks up from there).
"""

import argparse
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import MinMaxScaler

from edf_dnn.data.batching import PatchDataset, TileDataset, batch_loader, table_to_grid, table_to_tensors
from edf_dnn.data.blocks import (assign_block_folds, assign_blocks, distance_to_training_km,
                                 hold_out_named_blocks, hold_out_test_blocks)
from edf_dnn.data.grid import read_pixel_table
from edf_dnn.data.normalise import save_scaler
from edf_dnn.data.source import REPO_ROOT, describe_file, historical_table_path
from edf_dnn.data.splits import downsample
from edf_dnn.models import PATCH_ARCHITECTURES, TILE_ARCHITECTURES, get_architecture
from edf_dnn.train.loop import (MaskedBCEWithLogitsLoss, choose_device, fit, predict_probabilities,
                                train_one_epoch)
from edf_dnn.train.metrics import compute_metrics

# The two halves of every validation fold: early stopping watches half 1,
# the reported scores come from half 2, which had no say in the epoch
STOPPING_HALF, SCORING_HALF = 1, 2

# Pixels per batch when only predicting: no gradients are kept, so big
# batches are cheap, and the predictions are the same at any batch size
# (evaluation mode: dropout off, batch norm on its saved averages)
PREDICTION_BATCH_SIZE = 4096
# The same for tiles, in cells: 64 tiles of 64 x 64 cells, or 256 of 32 x 32
PREDICTION_TILE_CELLS = 64 * 64 * 64

# Step (d): random starts of the best setting on every fold. One network is
# partly luck: the start alone moves the CNN's half-2 ROC AUC by about 0.02
# and how high its probabilities run. Averaging 5 starts' predictions raised
# the CNN from 0.765 to 0.790 and FeedforwardTwo from 0.769 to 0.773 (NOTES 2026-12-22)
N_STARTS = 5

# The settings that count cells or units: read back from a CSV file as whole numbers
WHOLE_NUMBER_SETTINGS = ("hidden_size", "patch_size", "base_maps", "tile_size", "levels")


def load_configs(experiment_path):
    """Read an experiment config and the shared data config, as plain dictionaries."""
    with open(experiment_path) as file:
        experiment = yaml.safe_load(file)   # YAML -> nested dicts and lists, like yaml::read_yaml()
    with open(REPO_ROOT / "configs" / "data.yaml") as file:
        data = yaml.safe_load(file)
    return experiment, data


def git_commit():
    """The current git commit, and whether there were uncommitted changes."""
    def git(*arguments):
        return subprocess.run(["git", *arguments], cwd=REPO_ROOT,
                              capture_output=True, text=True).stdout.strip()
    commit = git("rev-parse", "HEAD") or "unknown"
    changed = "yes" if git("status", "--porcelain") else "no"
    return f"commit: {commit}\nuncommitted changes: {changed}\n"


def prepare_run_folder(experiment, data, runs_dir=REPO_ROOT / "runs"):
    """Create runs/<name>/ and record what produced the run in it.

    Writes config.yaml (both configs, as used) and git_commit.txt. An
    existing folder is only replaced when the experiment says `overwrite: true`.
    """
    name = experiment["name"]
    # The folder gets deleted when overwriting, so the name must be one plain
    # folder name: an empty name or ".." would point at runs/ itself or above
    if not name or name in {".", ".."} or Path(name).name != name:
        raise ValueError(f"Experiment name must be a plain folder name, got {name!r}")

    run_dir = Path(runs_dir) / name
    if run_dir.exists():
        if not experiment.get("overwrite", False):
            raise FileExistsError(f"{run_dir} already exists; set overwrite: true to replace it")
        shutil.rmtree(run_dir)   # delete the old run, like unlink(run_dir, recursive = TRUE)
    run_dir.mkdir(parents=True)

    # Record exactly what produced this run
    with open(run_dir / "config.yaml", "w") as file:
        yaml.safe_dump({"experiment": experiment, "data": data}, file, sort_keys=False)
    (run_dir / "git_commit.txt").write_text(git_commit())
    return run_dir


def load_pixel_table(data):
    """The historical table -> one row per pixel, with its cell_id on the grid in data.yaml."""
    # The copy in data_dir, after checking that it still matches the source
    # (data/source.py): a copy that differs stops the run here
    return read_pixel_table(historical_table_path(data), data["grid"], data["target"],
                            data["variables"], data["carry_along"])


def data_file_record(data):
    """What data_file.txt says about the historical table as it is now: path, size, modified time."""
    path = historical_table_path(data)
    return f"file: {path}\n{describe_file(path)}\n"


def record_data_file(data, run_dir):
    """Write data_file.txt: which version of the historical table the run read."""
    (Path(run_dir) / "data_file.txt").write_text(data_file_record(data))


def check_run_unchanged(run_dir, experiment, data):
    """Before resuming a run: the same configs and the same data file as when it started.

    Raises ValueError if config.yaml or data_file.txt no longer match, so a
    run never mixes trainings from two versions of the settings or the data.
    """
    with open(Path(run_dir) / "config.yaml") as file:
        saved_config = yaml.safe_load(file)
    if saved_config != {"experiment": experiment, "data": data}:
        raise ValueError(f"The configs changed since {run_dir} started (config.yaml): "
                         "start a new run instead")
    if (Path(run_dir) / "data_file.txt").read_text() != data_file_record(data):
        raise ValueError(f"The historical table changed since {run_dir} started (data_file.txt): "
                         "start a new run instead")


def read_saved_splits(historical_data, run_dir):
    """The pool and test pixels exactly as the run split them (splits.csv), matched by cell_id.

    Returns (pool, test), each with its block_id
    """
    splits = pd.read_csv(Path(run_dir) / "splits.csv")
    matched = historical_data.merge(splits, on="cell_id")   # like dplyr::inner_join()
    if len(matched) != len(splits) or len(matched) != len(historical_data):
        raise ValueError("The pixel table no longer matches splits.csv: the data changed since this run")
    return matched[matched["split"] == "pool"], matched[matched["split"] == "test"]


def deal_folds(pool, data):
    """Deal the pool's blocks into folds, and each fold's blocks into two halves.

    `pool` needs x, y and block_id columns. Whole blocks at a time and
    stratified, like the test set: similar sizes and burned shares.

    Returns
    -------
    One row per pool pixel (same index as the pool): cell_id, block_id,
    fold, half, and distance_km, the distance from the pixel to the nearest
    training pixel when its fold validates (= the nearest pixel of another fold)
    """
    target, seed = data["target"], data["random_seed"]
    folds = pool[["cell_id", "x", "y", "block_id", target]].copy()
    folds["fold"] = assign_block_folds(folds, target, data["n_folds"], seed)
    folds["half"] = 0
    folds["distance_km"] = np.nan
    for fold in range(1, data["n_folds"] + 1):
        validating = folds["fold"] == fold
        # The fold's blocks dealt into two halves, the way the folds were
        # dealt. .loc[rows] = Series matches rows by index, not by position
        folds.loc[validating, "half"] = assign_block_folds(folds[validating], target, 2, seed)
        folds.loc[validating, "distance_km"] = distance_to_training_km(folds[~validating],
                                                                       folds[validating])
    return folds[["cell_id", "block_id", "fold", "half", "distance_km"]]


def make_splits(historical_data, data):
    """Step (a): the test set of whole blocks; the rest, the pool, dealt into folds and halves.

    The test set is data.yaml's test_blocks where it lists them (so it stays
    the same place when the table changes), and otherwise dealt
    (test_fraction).

    With n_repeats > 1 the pool is dealt again on shifted block grids:
    repeat r shifts the grid by (r - 1) x block_size_km / n_repeats in x and
    y, so its blocks, folds and halves are new. Repeat 1 is the unshifted
    grid, and the test set stays on it in every repeat.

    Returns
    -------
    pool  : the pool's pixels, with their block_id (repeat 1's grid)
    test  : the test pixels, with their block_id
    folds : one row per pool pixel and repeat: repeat, cell_id, block_id, fold, half, distance_km
    """
    target, seed, block_size_km = data["target"], data["random_seed"], data["block_size_km"]
    with_blocks = historical_data.assign(block_id=assign_blocks(historical_data, block_size_km))
    if data.get("test_blocks"):
        pool, test = hold_out_named_blocks(with_blocks, block_size_km, data["test_blocks"])
    else:
        pool, test = hold_out_test_blocks(with_blocks, target, data["test_fraction"], seed)

    folds = []
    for repeat in range(1, data["n_repeats"] + 1):
        offset_km = (repeat - 1) * block_size_km / data["n_repeats"]
        # Blocks numbered over the whole table, like the test set's, then
        # matched to the pool's rows by index; only the columns deal_folds needs
        blocks = assign_blocks(historical_data, block_size_km, offset_km)
        shifted_pool = pool[["cell_id", "x", "y", target]].assign(block_id=blocks)
        folds.append(deal_folds(shifted_pool, data).assign(repeat=repeat))
    folds = pd.concat(folds, ignore_index=True)   # stack the repeats, like dplyr::bind_rows()
    return pool, test, folds[["repeat", "cell_id", "block_id", "fold", "half", "distance_km"]]


def save_splits(pool, test, folds, run_dir):
    """Write splits.csv (every pixel: test or pool, and its block) and folds.parquet (the pool's folds)."""
    splits = pd.concat([
        pd.DataFrame({"cell_id": test["cell_id"], "split": "test", "block_id": test["block_id"]}),
        pd.DataFrame({"cell_id": pool["cell_id"], "split": "pool", "block_id": pool["block_id"]}),
    ]).sort_values("cell_id")
    splits.to_csv(run_dir / "splits.csv", index=False)
    folds.sort_values(["repeat", "cell_id"]).to_parquet(run_dir / "folds.parquet", index=False)


def fold_split(pool, folds, repeat, fold, data):
    """One fold's training pixels, and its validation pixels with their half.

    Pixels are matched to their fold and half by cell_id. Only the columns
    training needs are kept (cell_id, target, variables), so the copies stay small.

    Returns (training, validation); validation has a "half" column
    """
    one_repeat = folds[folds["repeat"] == repeat].set_index("cell_id")
    # map() looks each pool pixel's cell_id up in the repeat's table, like
    # dplyr::left_join() then pull(); the result lines up with the pool's rows
    fold_of_pixel = pool["cell_id"].map(one_repeat["fold"])
    half_of_pixel = pool["cell_id"].map(one_repeat["half"])
    columns = ["cell_id", data["target"], *data["variables"]]
    validating = fold_of_pixel == fold
    training = pool.loc[~validating, columns]
    validation = pool.loc[validating, columns].assign(half=half_of_pixel[validating])
    return training, validation


def uses_patches(experiment):
    """True for the CNNs, whose samples are patches cut from the grid; False for the per-pixel MLPs."""
    return experiment["model"]["architecture"] in PATCH_ARCHITECTURES


def uses_tiles(experiment):
    """True for the U-Net, whose samples are tiles cut from the grid, every cell predicted at once."""
    return experiment["model"]["architecture"] in TILE_ARCHITECTURES


def downsamples(experiment):
    """Whether training pixels are downsampled 1:1: every burned pixel and as many unburned ones.

    The MLPs and the CNNs are, as in the colleague's models, unless their
    config says `balance: false` under `training` (then they train on every
    training pixel at the real burned share, like the U-Net; a side check,
    NOTES 2026-12-28). The U-Net never is: a tile is a solid piece of map
    (decision D4, NOTES 2026-12-22), so `balance: true` is refused for it.
    """
    balance = experiment["training"].get("balance", True)
    if not isinstance(balance, bool):
        raise ValueError(f"training: balance must be true or false, got {balance!r}")
    if uses_tiles(experiment):
        if "balance" in experiment["training"] and balance:
            raise ValueError("The U-Net can't be downsampled (whole tiles): leave out `balance` or set it false")
        return False
    return balance


def uses_grid(experiment):
    """True for the models that read the predictor grid (CNNs and the U-Net); False for the MLPs."""
    return uses_patches(experiment) or uses_tiles(experiment)


def grid_settings(experiment):
    """Every combination of the listed hyperparameter values, like expand.grid() in R.

    Always dropout and learning_rate; hidden_size, and patch_size for a
    CNN (required), or for the U-Net base_maps and tile_size (both
    required) and levels where the config lists it (otherwise the U-Net's
    default, 3); weight_decay where the config lists it.

    Returns a list of dicts, e.g. {"dropout": 0.1, "hidden_size": 128, "learning_rate": 0.001}.
    """
    if uses_tiles(experiment):
        # The U-Net's size: its width (feature maps at the first level), its
        # depth (poolings on the way down) and its tiles; no hidden layer
        for name in ("base_maps", "tile_size"):
            if name not in experiment["model"]:
                raise ValueError(f"{experiment['model']['architecture']} needs {name} in the config's "
                                 "model section")
        grid = {"base_maps": experiment["model"]["base_maps"], "tile_size": experiment["model"]["tile_size"],
                "dropout": experiment["model"]["dropout"],
                "learning_rate": experiment["training"]["learning_rate"]}
        if "levels" in experiment["model"]:
            grid["levels"] = experiment["model"]["levels"]
        if "weight_decay" in experiment["training"]:
            grid["weight_decay"] = experiment["training"]["weight_decay"]
        settings = list(ParameterGrid(grid))
        # Each pooling halves the tile, so its side must divide by 2^levels
        # (64 by 16 for 4 levels). The model itself refuses such a tile, but
        # only at the first batch, hours into a grid search: refuse it here
        for setting in settings:
            if "levels" in setting and setting["tile_size"] % 2 ** setting["levels"]:
                raise ValueError(f"tile_size {setting['tile_size']} doesn't divide by 2^{setting['levels']} "
                                 f"= {2 ** setting['levels']}: a U-Net with {setting['levels']} levels "
                                 "can't halve it that often")
        return settings
    grid = {"hidden_size": experiment["model"]["hidden_size"],
            "dropout": experiment["model"]["dropout"],
            "learning_rate": experiment["training"]["learning_rate"]}
    if uses_patches(experiment) and "patch_size" not in experiment["model"]:
        raise ValueError(f"{experiment['model']['architecture']} needs patch_size in the config's model section")
    if "patch_size" in experiment["model"]:
        grid["patch_size"] = experiment["model"]["patch_size"]
    if "weight_decay" in experiment["training"]:
        grid["weight_decay"] = experiment["training"]["weight_decay"]
    return list(ParameterGrid(grid))


def prepare_inputs(training, experiment, data, grid_pixels=None, device=None):
    """The scaler, from the training pixels; for a CNN or the U-Net also the scaled predictor grid.

    One recipe for every fold and for the final model. `training` is a
    fold's training pixels (or the whole pool). `grid_pixels` (CNNs and
    the U-Net): every pixel whose predictors a patch or tile may show, i.e.
    the whole table, test pixels included; only predictors go on the grid,
    never labels. device: where the U-Net's grid goes. It is moved there
    once (about 2 GB on the real data) and every tile is cut from it there:
    copying the tiles to the GPU batch by batch would take longer than the
    training. A CNN's grid stays on the CPU (each PatchDataset keeps its own copy).

    Returns (scaler, grid); grid is None for an MLP
    """
    # The scaler from the training pixels only, all of them (before
    # downsampling), then applied unchanged to everything else
    scaler = MinMaxScaler().fit(training[data["variables"]])
    grid = None
    if uses_grid(experiment):
        grid_shape = (data["grid"]["n_rows"], data["grid"]["n_columns"])
        grid = table_to_grid(grid_pixels, data["variables"], scaler, grid_shape)
    if uses_tiles(experiment) and device is not None:
        grid = grid.to(device)
    return scaler, grid


def make_loader(table, scaler, grid, setting, experiment, data, training=False):
    """Mini-batches of a table's pixels: rows of scaled predictors (MLP), patches (CNN) or tiles (U-Net).

    Patches and tiles are cut from the grid. training=True: the config's
    batch_size, in a new random order every epoch; for the U-Net, the tiles
    holding the table's pixels (labels on those pixels only). Otherwise
    PREDICTION_BATCH_SIZE pixels (or PREDICTION_TILE_CELLS cells of tiles)
    at a time, in order; for the U-Net, the tiles that centre the table's pixels.
    batch_size counts pixels for every model: for the U-Net, cells, so a
    batch holds batch_size / tile_size^2 tiles (65,536 cells: 16 tiles of
    64 x 64, or 64 of 32 x 32), the same amount of map at either tile size.
    """
    if uses_tiles(experiment):
        tile_cells = setting["tile_size"] ** 2
        dataset = TileDataset(grid, table, setting["tile_size"], data["target"], training=training)
        cells = experiment["training"]["batch_size"] if training else PREDICTION_TILE_CELLS
        return batch_loader(dataset, max(1, cells // tile_cells), shuffle=training)
    if grid is None:
        dataset = table_to_tensors(table, data["variables"], scaler, data["target"])
    else:
        dataset = PatchDataset(grid, table, setting["patch_size"], data["target"])
    batch_size = experiment["training"]["batch_size"] if training else PREDICTION_BATCH_SIZE
    return batch_loader(dataset, batch_size, shuffle=training)


def new_model(setting, experiment, data, device, seed=None):
    """A fresh model for one hyperparameter setting, with its optimizer and loss function.

    seed: the random start (starting weights, batch order, dropout); data.yaml's
    random_seed unless given (step (d) trains several starts of one setting).
    """
    # Reset the random numbers before every model, like set.seed() before each
    # model in R: starting weights, batch order and dropout are then the same
    # whatever order the settings and folds run in, so any one can be rerun alone
    torch.manual_seed(data["random_seed"] if seed is None else seed)
    architecture = get_architecture(experiment["model"]["architecture"])
    if uses_tiles(experiment):
        # The variables plus the valid channel; one logit per cell of the
        # tile. levels only where the grid searches it: otherwise the
        # U-Net's own default (3), as in the runs before it was an axis
        depth = {"levels": setting["levels"]} if "levels" in setting else {}
        model = architecture(len(data["variables"]) + 1, setting["base_maps"], setting["dropout"],
                             **depth).to(device)
    elif uses_patches(experiment):
        # The variables plus the valid channel (1 where a cell has data)
        model = architecture(len(data["variables"]) + 1, setting["patch_size"],
                             setting["hidden_size"], setting["dropout"]).to(device)
    else:
        model = architecture(len(data["variables"]), setting["hidden_size"], setting["dropout"]).to(device)
    # AdamW: Adam with weight decay applied to the weights directly (each
    # step shrinks them by learning rate x weight decay), the recommended form
    # (Loshchilov & Hutter 2019, https://arxiv.org/abs/1711.05101). With
    # weight_decay 0, the default here, it is exactly Adam
    optimizer = torch.optim.AdamW(model.parameters(), lr=setting["learning_rate"],
                                  weight_decay=setting.get("weight_decay", 0.0))
    # Binary cross-entropy on the logits, sigmoid inside. A U-Net's tiles
    # also hold cells it may not learn from (label -1): the masked version
    # leaves them out
    loss_function = MaskedBCEWithLogitsLoss() if uses_tiles(experiment) else torch.nn.BCEWithLogitsLoss()
    return model, optimizer, loss_function


def train_model_on_fold(training, validation, setting, experiment, data, device, grid_pixels=None, seed=None):
    """train_one_fold's recipe, also returning the model, its scaler and grid, to predict other pixels with.

    seed: the random start (new_model). Downsampling keeps data.yaml's
    random_seed whatever the start, so every start trains on the same pixels.
    Training pixels are downsampled 1:1 unless `downsamples` says not: the
    U-Net never is (a tile is a solid piece of map, so it trains on every
    training pixel at the real shares; decision D4, NOTES 2026-12-22), and
    an MLP or CNN isn't when its config says `balance: false`.

    Returns (model, scaler, grid, history, best_epoch, predictions): the last
    three as train_one_fold's; grid is None for an MLP
    """
    training_settings = experiment["training"]
    stopping = validation[validation["half"] == STOPPING_HALF]
    scaler, grid = prepare_inputs(training, experiment, data, grid_pixels, device)
    balanced = downsample(training, data["target"], data["random_seed"]) if downsamples(experiment) else training
    training_loader = make_loader(balanced, scaler, grid, setting, experiment, data, training=True)
    stopping_loader = make_loader(stopping, scaler, grid, setting, experiment, data)
    model, optimizer, loss_function = new_model(setting, experiment, data, device, seed)

    history, best_epoch = fit(model, training_loader, stopping_loader, loss_function,
                              optimizer, device, training_settings["max_epochs"],
                              training_settings["patience"])
    # fit() calls its metrics validation_...; here they are on half 1 only
    history = history.rename(columns=lambda name: name.replace("validation_", "stopping_half_"))
    # A CNN's patch datasets each hold a padded copy of the grid (about 2 GB
    # on the real data): let them go before the next one is made. (A U-Net's
    # tile datasets share the grid, and hold only its labels and cell_ids)
    del training_loader, stopping_loader

    # The whole fold, both halves, with the same scaler: half 2 for the
    # scores, half 1 to compare. The half is matched by cell_id
    predictions = predict_probabilities(model, make_loader(validation, scaler, grid, setting, experiment, data),
                                        device)
    predictions = predictions.merge(validation[["cell_id", "half"]], on="cell_id")
    return model, scaler, grid, history, best_epoch, predictions


def train_one_fold(training, validation, setting, experiment, data, device, grid_pixels=None):
    """Train a fresh model on `training`, stopping early on half 1 of `validation`; predict all of `validation`.

    `training` and `validation` come from fold_split; `grid_pixels` is for
    CNNs and the U-Net (prepare_inputs). The same steps as
    manual_zone/scratch/walkthrough_mlp.py, sections 3 to 7, with the
    validation fold split in two.

    Returns
    -------
    history     : one row per epoch: training loss, and the metrics on half 1
                  that early stopping watched (stopping_half_roc_auc, ...)
    best_epoch  : the epoch whose weights the model kept
    predictions : cell_id, label, probability and half for every validation pixel
    """
    # The grid search keeps only the scores and predictions: the model, its
    # scaler and the grid of a CNN or U-Net (about 2 GB) are let go straight away
    _, _, _, history, best_epoch, predictions = train_model_on_fold(training, validation, setting, experiment,
                                                                     data, device, grid_pixels)
    return history, best_epoch, predictions


def summarise_settings(fold_results, hyperparameters):
    """One row per setting: mean and sd of each score over its folds, and its best epochs.

    The scores: the validation metrics (half 2) and stopping_half_roc_auc (half 1).
    """
    folds = pd.DataFrame(fold_results)
    scores = [name for name in folds.columns if name.startswith(("validation_", "stopping_half_"))]
    by_setting = folds.groupby(["setting", *hyperparameters])   # like dplyr::group_by()
    summary = pd.concat([
        by_setting.size().rename("folds_done"),
        by_setting["best_epoch"].median().rename("best_epoch_median"),
        by_setting["best_epoch"].mean().rename("best_epoch_mean"),
        by_setting[scores].mean().add_suffix("_mean"),
        by_setting[scores].std().add_suffix("_sd"),   # pandas std = R's sd() (n - 1)
    ], axis=1)
    return summary.reset_index().sort_values("validation_roc_auc_mean", ascending=False)


def write_whole(path, write):
    """Write a file under a temporary name, then rename it into place.

    A crash mid-write then leaves the previous version whole, never half a
    file: renaming within one disk is all-or-nothing.
    """
    temporary = path.with_name(path.name + ".partial")
    write(temporary)
    temporary.replace(path)


def save_cross_validation(histories, fold_results, predictions, hyperparameters, run_dir):
    """Write the cv_ files from everything finished so far; returns the per-setting summary.

    cv_folds.csv goes last: a training counts as done once it is in
    cv_folds.csv (finished_trainings goes by it), so a crash between two
    files can't leave a half-saved training counted as done.
    """
    summary = summarise_settings(fold_results, hyperparameters)
    # Millions of rows: parquet is smaller and faster than CSV, and keeps the
    # column types (in R: arrow::read_parquet())
    write_whole(run_dir / "cv_predictions.parquet",
                lambda path: pd.concat(predictions).to_parquet(path, index=False))
    write_whole(run_dir / "cv_history.csv", lambda path: pd.concat(histories).to_csv(path, index=False))
    write_whole(run_dir / "cv_results.csv", lambda path: summary.to_csv(path, index=False))
    write_whole(run_dir / "cv_folds.csv", lambda path: pd.DataFrame(fold_results).to_csv(path, index=False))
    return summary


def finished_trainings(run_dir):
    """What an interrupted cross-validation saved: fold results, histories and predictions.

    A training is finished if it is in cv_folds.csv (written last); rows of
    any other training in the other files are dropped, and it runs again.

    Returns (fold_results, history, predictions) as tables
    """
    fold_results = pd.read_csv(run_dir / "cv_folds.csv")
    runs = fold_results[["setting", "repeat", "fold"]]
    # An inner join on the finished trainings keeps only their rows, like dplyr::semi_join()
    history = pd.read_csv(run_dir / "cv_history.csv").merge(runs, on=list(runs.columns))
    predictions = pd.read_parquet(run_dir / "cv_predictions.parquet").merge(runs, on=list(runs.columns))
    return fold_results, history, predictions


def cross_validate(pool, folds, experiment, data, device, run_dir, resume=False, grid_pixels=None):
    """Train every hyperparameter setting on every fold, saving the results after each fold.

    `folds` is make_splits' table: each pool pixel's fold and half, per repeat.
    With resume=True, the trainings already in run_dir's cv_ files are kept
    and skipped (main checks first that the configs and data are unchanged).
    grid_pixels: for CNNs and the U-Net, every pixel's predictors (prepare_inputs).

    Returns the per-setting summary (as in cv_results.csv), best mean validation ROC AUC first.
    """
    settings = grid_settings(experiment)
    hyperparameters = list(settings[0])   # the setting's names: dropout, hidden_size, learning_rate
    histories, fold_results, predictions = [], [], []
    done = set()
    if resume and (run_dir / "cv_folds.csv").exists():
        saved_folds, saved_history, saved_predictions = finished_trainings(run_dir)
        fold_results = saved_folds.to_dict("records")   # back to a list of rows, one dict each
        histories, predictions = [saved_history], [saved_predictions]
        done = set(zip(saved_folds["setting"], saved_folds["repeat"], saved_folds["fold"]))
        print(f"Resuming: {len(done)} trainings already done, kept", flush=True)

    for repeat in sorted(folds["repeat"].unique()):
        for setting_number, setting in enumerate(settings, start=1):
            for fold in range(1, data["n_folds"] + 1):
                if (setting_number, repeat, fold) in done:
                    continue
                training, validation = fold_split(pool, folds, repeat, fold, data)
                started = time.perf_counter()
                history, best_epoch, fold_predictions = train_one_fold(training, validation, setting,
                                                                       experiment, data, device, grid_pixels)
                minutes = (time.perf_counter() - started) / 60
                # The scores on half 2, which had no say in the epoch; and
                # the ROC AUC on half 1, which chose it, to see how much the
                # choice flatters (compare with the logistic regression's gap)
                scored = fold_predictions[fold_predictions["half"] == SCORING_HALF]
                chose = fold_predictions[fold_predictions["half"] == STOPPING_HALF]
                metrics = compute_metrics(scored["label"], scored["probability"])

                # Label every row with its setting, repeat and fold, so the runs can be told apart
                labels = {"setting": setting_number, **setting, "repeat": int(repeat), "fold": fold}
                histories.append(history.assign(**labels)[[*labels, *history.columns]])
                # The half and the distance to training are in folds.parquet,
                # once per pixel, rather than here once per setting. Tens of
                # millions of rows in a big grid, so the labels are stored as
                # 16-bit integers (to 32,767), a quarter of the default's memory
                predictions.append(fold_predictions.assign(setting=setting_number, repeat=int(repeat),
                                                           fold=fold)
                                   [["setting", "repeat", "fold", "cell_id", "label", "probability"]]
                                   .astype({"setting": "int16", "repeat": "int16", "fold": "int16"}))
                fold_results.append({
                    **labels, "best_epoch": best_epoch, "epochs_run": len(history),
                    "minutes": round(minutes, 2),
                    **{f"validation_{name}": value for name, value in metrics.items()},
                    "stopping_half_roc_auc": roc_auc_score(chose["label"], chose["probability"])})

                # Rewrite the files now, so a crash (or a laptop restart) mid-grid
                # loses only the fold in progress
                summary = save_cross_validation(histories, fold_results, predictions,
                                                hyperparameters, run_dir)
                # flush=True: show the line straight away, also when output goes to a log file
                print(f"repeat {repeat}, setting {setting_number}/{len(settings)} {setting}, "
                      f"fold {fold}: best epoch {best_epoch} of {len(history)}, validation ROC AUC "
                      f"{metrics['roc_auc']:.3f} (half 1: {fold_results[-1]['stopping_half_roc_auc']:.3f}), "
                      f"{minutes:.1f} min", flush=True)
    return summarise_settings(fold_results, hyperparameters)


def finished_run(run_dir):
    """A run folder whose cross-validation has finished: its configs and its best setting.

    Steps (c) and (d) read everything from the run folder (config.yaml,
    splits.csv, the cv_ files), so their result is the same straight after
    cross-validation or days later with --final-only or --ensemble-only.
    Refuses a data file that changed since the run started, and an
    unfinished cross-validation.

    Returns (experiment, data, best_row, setting): best_row is cv_results.csv's
    first row (the best mean validation ROC AUC), setting its hyperparameters
    """
    with open(run_dir / "config.yaml") as file:
        saved_config = yaml.safe_load(file)
    experiment, data = saved_config["experiment"], saved_config["data"]
    # The same data file as cross-validation read (size and modified time),
    # or the final models would train on different pixels or values
    if (run_dir / "data_file.txt").read_text() != data_file_record(data):
        raise ValueError(f"The historical table changed since {run_dir} started (data_file.txt)")

    # Cross-validation must be complete, or the "best" setting is only the best so far
    folds_done = len(pd.read_csv(run_dir / "cv_folds.csv"))
    folds_expected = len(grid_settings(experiment)) * data["n_repeats"] * data["n_folds"]
    if folds_done != folds_expected:
        raise RuntimeError(f"Cross-validation has {folds_done} of {folds_expected} folds; "
                           "finish it before the final model and the ensemble")

    # The winner: cv_results.csv is sorted best mean validation ROC AUC first.
    # Its values may come back as decimals (256.0): sizes back to whole numbers
    best_row = pd.read_csv(run_dir / "cv_results.csv").iloc[0]
    setting = {name: int(best_row[name]) if name in WHOLE_NUMBER_SETTINGS else float(best_row[name])
               for name in grid_settings(experiment)[0]}
    return experiment, data, best_row, setting


def train_final_model(run_dir, device):
    """Step (c): retrain the best setting on the whole pool, then score the test set once.

    Everything comes from the run folder (finished_run), so the result is the
    same straight after cross-validation or a day later with --final-only.

    Returns test_results: the setting, its epochs and minutes, and the test metrics.
    """
    experiment, data, best_row, setting = finished_run(run_dir)
    # No pixels are left to stop on, so the number of epochs comes from
    # cross-validation: the median of the best epochs over repeats x folds (one odd fold
    # can't pull it; the mean is saved alongside, to compare)
    epochs = int(round(best_row["best_epoch_median"]))

    # Pool and test pixels exactly as in steps (a) and (b), matched by cell_id
    historical_data = load_pixel_table(data)
    pool, test = read_saved_splits(historical_data, run_dir)

    # The same recipe as one fold: the whole pool takes the place of the
    # training folds, the test set the place of the validation fold
    print(f"Final model: setting {int(best_row['setting'])} {setting}, {epochs} epochs "
          f"on all {len(pool):,} pool pixels{' (downsampled)' if downsamples(experiment) else ''}",
          flush=True)
    # (for a CNN or the U-Net, the grid shows every pixel's predictors, scaled with the pool's scaler)
    scaler, grid = prepare_inputs(pool, experiment, data, historical_data, device)
    balanced = downsample(pool, data["target"], data["random_seed"]) if downsamples(experiment) else pool
    training_loader = make_loader(balanced, scaler, grid, setting, experiment, data, training=True)
    model, optimizer, loss_function = new_model(setting, experiment, data, device)

    # A fixed number of epochs and no early stopping: the test set must not
    # steer training in any way, or its score would flatter the model
    started = time.perf_counter()
    training_losses = []
    for epoch in range(epochs):
        training_losses.append(train_one_epoch(model, training_loader, loss_function, optimizer, device))
    minutes = (time.perf_counter() - started) / 60
    del training_loader

    # What predict.py will load: the weights (a state_dict: every layer's
    # numbers, by name, like saveRDS() of the coefficients) and the scaler
    torch.save(model.state_dict(), run_dir / "model.pt")
    save_scaler(scaler, run_dir)

    # The test set, scored once. Each test pixel keeps its distance to the
    # nearest pool pixel, the test side's version of folds.parquet's distance_km
    test_predictions = predict_probabilities(
        model, make_loader(test, scaler, grid, setting, experiment, data), device)
    test_distance = pd.DataFrame({"cell_id": test["cell_id"],
                                  "distance_km": distance_to_training_km(pool, test)})
    test_predictions = test_predictions.merge(test_distance, on="cell_id")
    test_metrics = compute_metrics(test_predictions["label"], test_predictions["probability"])

    pd.DataFrame({"epoch": range(1, epochs + 1), "training_loss": training_losses}).to_csv(
        run_dir / "final_history.csv", index=False)
    test_predictions.to_parquet(run_dir / "test_predictions.parquet", index=False)
    test_results = {"setting": int(best_row["setting"]), **setting, "epochs": epochs,
                    "best_epoch_mean": best_row["best_epoch_mean"], "minutes": round(minutes, 2),
                    **{f"test_{name}": value for name, value in test_metrics.items()}}
    pd.DataFrame([test_results]).to_csv(run_dir / "test_results.csv", index=False)

    print(f"Test set: ROC AUC {test_metrics['roc_auc']:.3f} "
          f"(cross-validation mean {best_row['validation_roc_auc_mean']:.3f}), "
          f"average precision {test_metrics['average_precision']:.3f}, {minutes:.1f} min", flush=True)
    return test_results


def train_ensemble(run_dir, device, n_starts=None):
    """Step (d): the best setting from several random starts on every fold; their average scores the test set once.

    One network is partly luck: its random start (starting weights, batch
    order, dropout) moves its score and how high its probabilities run, the
    CNN's most. Averaging several starts' predictions cancels part of that
    (NOTES 2026-12-22). Step (c)'s model can't stop early (no pixels are
    left to stop on), so here the cross-validation models themselves make the
    final model: on every fold of every repeat, n_starts trainings of the best
    setting by train_one_fold's recipe, each stopping early on the fold's half
    1, from seeds random_seed, random_seed + 1, ... (start 1 is the grid
    search's own training again). Downsampling keeps random_seed, so every
    start trains on the same pixels. Every model then predicts the test set,
    and each test pixel's probabilities are averaged. Predictions, never
    weights: two equally good networks can be organised differently (neuron 7
    in one doing the job of neuron 52 in the other), so averaging their
    weights would break both; a random forest averages its trees'
    predictions the same way.

    Like step (c), it reads everything from the run folder (finished_run).
    Each training is saved in ensemble/ as it finishes, its scores last, so
    started again after a stop it trains only what is missing.

    n_starts: N_STARTS unless given.

    Returns ensemble_results: the setting, the number of models,
    cross-validation's means and the test metrics (ensemble_test_results.csv)
    """
    n_starts = N_STARTS if n_starts is None else n_starts
    experiment, data, best_row, setting = finished_run(run_dir)
    historical_data = load_pixel_table(data)
    pool, test = read_saved_splits(historical_data, run_dir)
    folds = pd.read_parquet(run_dir / "folds.parquet")
    # A CNN's or the U-Net's grid shows every pixel's predictors (test pixels' too, never labels)
    grid_pixels = historical_data[["cell_id", *data["variables"]]] if uses_grid(experiment) else None
    del historical_data
    # The grid search's training of this setting on each fold, to compare with start 1
    cv_folds = pd.read_csv(run_dir / "cv_folds.csv")
    grid_search = cv_folds[cv_folds["setting"] == best_row["setting"]].set_index(["repeat", "fold"])

    ensemble_dir = run_dir / "ensemble"
    ensemble_dir.mkdir(exist_ok=True)
    # The code that trained the ensemble (git_commit.txt names cross-validation's)
    (run_dir / "ensemble_git_commit.txt").write_text(git_commit())
    print(f"Ensemble: setting {int(best_row['setting'])} {setting}, {n_starts} starts on each of the "
          f"{data['n_repeats'] * data['n_folds']} folds", flush=True)

    for repeat in sorted(folds["repeat"].unique()):
        for fold in range(1, data["n_folds"] + 1):
            fold_dir = ensemble_dir / f"repeat{repeat}_fold{fold}"
            fold_dir.mkdir(exist_ok=True)
            training, validation = fold_split(pool, folds, repeat, fold, data)
            for start in range(1, n_starts + 1):
                if (fold_dir / f"start{start}.csv").exists():
                    continue   # finished before a stop: kept
                seed = data["random_seed"] + start - 1
                started = time.perf_counter()
                model, scaler, grid, history, best_epoch, predictions = train_model_on_fold(
                    training, validation, setting, experiment, data, device, grid_pixels, seed=seed)
                # The test set, with this fold's scaler (and the grid scaled by it)
                test_predictions = predict_probabilities(
                    model, make_loader(test, scaler, grid, setting, experiment, data), device)
                del grid   # a grid is about 2 GB: let it go before the next start builds its own
                minutes = (time.perf_counter() - started) / 60
                scored = predictions[predictions["half"] == SCORING_HALF]
                chose = predictions[predictions["half"] == STOPPING_HALF]
                metrics = compute_metrics(scored["label"], scored["probability"])

                # Every file of the training first, its scores last: a
                # training counts as done once start<s>.csv is there
                torch.save(model.state_dict(), fold_dir / f"start{start}.pt")
                save_scaler(scaler, fold_dir)   # the fold's scaler, the same for every start
                history.to_csv(fold_dir / f"start{start}_history.csv", index=False)
                predictions.to_parquet(fold_dir / f"start{start}_validation.parquet", index=False)
                test_predictions[["cell_id", "probability"]].to_parquet(fold_dir / f"start{start}_test.parquet",
                                                                        index=False)
                scores = pd.DataFrame([{
                    "repeat": int(repeat), "fold": fold, "start": start, "seed": seed, "best_epoch": best_epoch,
                    "epochs_run": len(history), "minutes": round(minutes, 2),
                    **{f"validation_{name}": value for name, value in metrics.items()},
                    "stopping_half_roc_auc": roc_auc_score(chose["label"], chose["probability"])}])
                write_whole(fold_dir / f"start{start}.csv", lambda path: scores.to_csv(path, index=False))

                comparison = ""
                if start == 1 and (repeat, fold) in grid_search.index:
                    searched = grid_search.loc[(repeat, fold)]
                    comparison = (f" (the grid search: best epoch {int(searched['best_epoch'])}, "
                                  f"{searched['validation_roc_auc']:.3f})")
                print(f"repeat {repeat}, fold {fold}, start {start} (seed {seed}): best epoch {best_epoch} of "
                      f"{len(history)}, validation ROC AUC {metrics['roc_auc']:.3f}{comparison}, "
                      f"{minutes:.1f} min", flush=True)

    return summarise_ensemble(run_dir, data, test, pool, best_row, setting, n_starts)


def summarise_ensemble(run_dir, data, test, pool, best_row, setting, n_starts):
    """Step (d)'s results, from the trainings saved in ensemble/: the cross-validation and test files.

    On each fold, the average of its starts' probabilities is scored on half
    2, as one start's are. On the test set, every model's probability for
    each pixel is averaged (their sd, how much the models disagree, beside
    it) and scored once.

    Returns ensemble_results (ensemble_test_results.csv's row)
    """
    target = data["target"]
    scores, histories, validation, per_fold, by_model = [], [], [], [], []
    for repeat in range(1, data["n_repeats"] + 1):
        for fold in range(1, data["n_folds"] + 1):
            fold_dir = run_dir / "ensemble" / f"repeat{repeat}_fold{fold}"
            labels = {"repeat": repeat, "fold": fold}
            starts = []
            for start in range(1, n_starts + 1):
                scores.append(pd.read_csv(fold_dir / f"start{start}.csv"))
                history = pd.read_csv(fold_dir / f"start{start}_history.csv")
                histories.append(history.assign(**labels, start=start)[["repeat", "fold", "start",
                                                                        *history.columns]])
                starts.append(pd.read_parquet(fold_dir / f"start{start}_validation.parquet").assign(start=start))
                by_model.append(pd.read_parquet(fold_dir / f"start{start}_test.parquet")
                                .set_index("cell_id")["probability"])
            starts = pd.concat(starts)
            validation.append(starts.assign(**labels))
            # Each validation pixel's probability averaged over the starts,
            # like dplyr::summarise(mean(probability)) by pixel; scored on half 2
            averaged = starts.groupby("cell_id").agg(label=("label", "first"), half=("half", "first"),
                                                     probability=("probability", "mean"))
            scored = averaged[averaged["half"] == SCORING_HALF]
            metrics = compute_metrics(scored["label"], scored["probability"])
            per_fold.append({**labels, **{f"validation_{name}": value for name, value in metrics.items()},
                             "mean_probability": scored["probability"].mean(),
                             "burned_share": scored["label"].mean()})

    scores = pd.concat(scores, ignore_index=True)
    per_fold = pd.DataFrame(per_fold)
    write_whole(run_dir / "ensemble_folds.csv", lambda path: scores.to_csv(path, index=False))
    write_whole(run_dir / "ensemble_results.csv", lambda path: per_fold.to_csv(path, index=False))
    write_whole(run_dir / "ensemble_history.csv", lambda path: pd.concat(histories).to_csv(path, index=False))
    # The half is in folds.parquet, as for cv_predictions.parquet; 16-bit labels keep the file small
    validation = (pd.concat(validation)[["repeat", "fold", "start", "cell_id", "label", "probability"]]
                  .astype({"repeat": "int16", "fold": "int16", "start": "int16"}))
    write_whole(run_dir / "ensemble_predictions.parquet", lambda path: validation.to_parquet(path, index=False))

    # The test set: one column per model, lined up by cell_id; the mean and
    # sd across a row are the pixel's ensemble probability and spread
    by_model = pd.concat(by_model, axis=1)
    test_predictions = pd.DataFrame({
        "cell_id": test["cell_id"].to_numpy(), "label": test[target].to_numpy(),
        "distance_km": distance_to_training_km(pool, test)})
    test_predictions["probability"] = test_predictions["cell_id"].map(by_model.mean(axis=1))
    test_predictions["probability_sd"] = test_predictions["cell_id"].map(by_model.std(axis=1))   # R's sd()
    test_predictions = test_predictions[["cell_id", "label", "probability", "probability_sd", "distance_km"]]
    test_metrics = compute_metrics(test_predictions["label"], test_predictions["probability"])
    write_whole(run_dir / "ensemble_test_predictions.parquet",
                lambda path: test_predictions.to_parquet(path, index=False))

    metric_names = list(test_metrics)
    ensemble_results = {
        "setting": int(best_row["setting"]), **setting, "n_starts": n_starts, "n_models": by_model.shape[1],
        **{f"validation_{name}_mean": per_fold[f"validation_{name}"].mean() for name in metric_names},
        "one_start_validation_roc_auc_mean": scores["validation_roc_auc"].mean(),
        "minutes": round(scores["minutes"].sum(), 2),
        **{f"test_{name}": value for name, value in test_metrics.items()}}
    pd.DataFrame([ensemble_results]).to_csv(run_dir / "ensemble_test_results.csv", index=False)

    print(f"Ensemble of {by_model.shape[1]} models: cross-validation ROC AUC "
          f"{ensemble_results['validation_roc_auc_mean']:.3f} (one start "
          f"{ensemble_results['one_start_validation_roc_auc_mean']:.3f}); test set: ROC AUC "
          f"{test_metrics['roc_auc']:.3f}, average precision {test_metrics['average_precision']:.3f}", flush=True)
    return ensemble_results


def main(experiment_path, final_only=False, resume=False, ensemble_only=False):
    experiment, data = load_configs(experiment_path)
    if final_only:
        # Step (c) alone, on a run folder whose cross-validation has finished
        train_final_model(REPO_ROOT / "runs" / experiment["name"], choose_device(experiment["device"]))
        return
    if ensemble_only:
        # Step (d) alone, likewise; started again, it keeps the trainings it finished
        train_ensemble(REPO_ROOT / "runs" / experiment["name"], choose_device(experiment["device"]))
        return

    target = data["target"]
    # The data first, then the run folder: an unmounted network drive, a copy
    # that differs from its source, or a file read_pixel_table refuses stops
    # the run here, before an existing folder is replaced (with overwrite: true
    # the old order deleted the previous run first; NOTES 2026-12-16)
    historical_data = load_pixel_table(data)
    if resume:
        # An interrupted run: its own folder, split and finished trainings,
        # if the configs and the data file are still the ones it started with
        run_dir = REPO_ROOT / "runs" / experiment["name"]
        check_run_unchanged(run_dir, experiment, data)
        pool, test = read_saved_splits(historical_data, run_dir)
        folds = pd.read_parquet(run_dir / "folds.parquet")
    else:
        run_dir = prepare_run_folder(experiment, data)
        record_data_file(data, run_dir)
        pool, test, folds = make_splits(historical_data, data)
        save_splits(pool, test, folds, run_dir)
    # A CNN's or the U-Net's grid shows every pixel's predictors (test
    # pixels' too, never labels); an MLP needs only pool and test. Free the rest
    grid_pixels = historical_data[["cell_id", *data["variables"]]] if uses_grid(experiment) else None
    del historical_data

    print(f"Run folder: {run_dir}")
    print(f"Pixels: {len(pool) + len(test):,}; test {len(test):,} in {test['block_id'].nunique()} "
          f"blocks (burned {test[target].mean():.3f}), cross-validation pool {len(pool):,} "
          f"(burned {pool[target].mean():.3f})")
    burned = folds["cell_id"].map(pool.set_index("cell_id")[target])   # each pool pixel's label, by cell_id
    print(folds.assign(burned=burned).groupby(["repeat", "fold"]).agg(
        pixels=("cell_id", "size"), blocks=("block_id", "nunique"), burned_share=("burned", "mean"),
        median_distance_km=("distance_km", "median")).round(3))

    # Step (b): every hyperparameter setting on every fold of every repeat
    device = choose_device(experiment["device"])
    print(f"Device: {device}", flush=True)
    summary = cross_validate(pool, folds, experiment, data, device, run_dir, resume, grid_pixels)
    del grid_pixels
    # The headline columns only; cv_results.csv has every metric
    print(summary[["setting", *grid_settings(experiment)[0], "best_epoch_median",
                   "validation_roc_auc_mean", "validation_roc_auc_sd", "stopping_half_roc_auc_mean",
                   "validation_average_precision_mean"]].round(4).to_string(index=False))

    # Step (c): the best setting retrained on the whole pool, scored once on the test set
    train_final_model(run_dir, device)
    # Step (d): the best setting from N_STARTS starts on every fold, their average scored once on the test set
    train_ensemble(run_dir, device)


if __name__ == "__main__":
    # Runs only when started as a command (python -m edf_dnn.train.run ...),
    # not when imported, e.g. by the tests
    parser = argparse.ArgumentParser(description="Train one experiment from its config file.")
    parser.add_argument("config", help="experiment YAML, e.g. configs/experiments/mlp_two_layer.yaml")
    # A switch: present = True, absent = False. argparse turns the dash into
    # an underscore, so --final-only arrives as arguments.final_only
    parser.add_argument("--final-only", action="store_true",
                        help="only step (c), on a run folder whose cross-validation has finished")
    parser.add_argument("--resume", action="store_true",
                        help="continue an interrupted run: keep its finished trainings, run the rest")
    parser.add_argument("--ensemble-only", action="store_true",
                        help="only step (d), on a run folder whose cross-validation has finished")
    arguments = parser.parse_args()
    main(arguments.config, arguments.final_only, arguments.resume, arguments.ensemble_only)
