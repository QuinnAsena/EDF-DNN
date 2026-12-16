"""Entry point: train one experiment described by a config file.

Usage (from the repo root):
    pixi run python -m edf_dnn.train.run configs/experiments/mlp_two_layer.yaml
    pixi run python -m edf_dnn.train.run configs/experiments/mlp_two_layer.yaml --final-only

Reads the experiment config plus configs/data.yaml, and writes everything to
runs/<experiment name>/. If that folder already exists, the run stops unless
the config sets `overwrite: true`. With --final-only, only step (c) runs, on
the existing run folder, once its cross-validation has finished.

Three steps:
  (a) configs, run folder, pixel table, test set and folds
  (b) every hyperparameter setting on every fold
  (c) final model: the best setting retrained on the whole pool, scored once on the test set

Files in runs/<name>/:
  config.yaml, git_commit.txt  (a) what produced the run
  data_file.txt                (a) which version of the historical table it read (size, modified time)
  splits.csv                   (a) test pixels, and each other pixel's fold
  cv_folds.csv                 (b) one row per setting and fold: best epoch, minutes, validation metrics
  cv_results.csv               (b) one row per setting: mean and sd over its folds, best setting first
  cv_history.csv               (b) every epoch of every setting and fold (learning curves)
  cv_predictions.parquet       (b) every validation pixel's probability, per setting and fold
  model.pt, scaler.pkl         (c) the final model's weights and its scaler (what predict.py loads)
  final_history.csv            (c) the final model's training loss per epoch
  test_predictions.parquet     (c) every test pixel's probability
  test_results.csv             (c) one row: the setting, its epochs, the test metrics
The cv_ files are rewritten after every fold, so a crash loses only the fold in progress.
"""

import argparse
import shutil
import subprocess
import time
from pathlib import Path

import pandas as pd
import torch
import yaml
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import MinMaxScaler

from edf_dnn.data.batching import batch_loader, table_to_tensors
from edf_dnn.data.grid import read_pixel_table
from edf_dnn.data.normalise import save_scaler
from edf_dnn.data.source import REPO_ROOT, describe_file, historical_table_path
from edf_dnn.data.splits import assign_folds, downsample, hold_out_test
from edf_dnn.models import get_architecture
from edf_dnn.train.loop import choose_device, fit, predict_probabilities, train_one_epoch
from edf_dnn.train.metrics import compute_metrics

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


def record_data_file(data, run_dir):
    """Write data_file.txt: which version of the historical table the run read."""
    path = historical_table_path(data)
    (Path(run_dir) / "data_file.txt").write_text(f"file: {path}\n{describe_file(path)}\n")


def save_splits(pool, test, run_dir):
    """Write splits.csv: which pixels are test pixels, and each other pixel's fold."""
    splits = pd.concat([
        pd.DataFrame({"cell_id": test["cell_id"], "split": "test"}),
        pd.DataFrame({"cell_id": pool["cell_id"], "split": "fold_" + pool["fold"].astype(str)}),
    ]).sort_values("cell_id")
    splits.to_csv(run_dir / "splits.csv", index=False)


def grid_settings(experiment):
    """Every combination of the listed hyperparameter values, like expand.grid() in R.

    Returns a list of dicts, e.g. {"dropout": 0.1, "hidden_size": 128, "learning_rate": 0.001}.
    """
    return list(ParameterGrid({
        "hidden_size": experiment["model"]["hidden_size"],
        "dropout": experiment["model"]["dropout"],
        "learning_rate": experiment["training"]["learning_rate"],
    }))


def prepare_loaders(training, evaluation, experiment, data):
    """Scale, downsample and batch: one recipe for every fold and for the final model.

    `training` is a fold's training pixels (or the whole pool); `evaluation` is
    its validation fold (or the test set).

    Returns the scaler, the training loader and the evaluation loader.
    """
    target, variables = data["target"], data["variables"]
    # Scaler from the training pixels only, all of them (before downsampling),
    # then applied unchanged to the evaluation pixels
    scaler = MinMaxScaler().fit(training[variables])
    balanced = downsample(training, target, data["random_seed"])
    batch_size = experiment["training"]["batch_size"]
    training_loader = batch_loader(table_to_tensors(balanced, variables, scaler, target),
                                   batch_size, shuffle=True)
    evaluation_loader = batch_loader(table_to_tensors(evaluation, variables, scaler, target),
                                     batch_size, shuffle=False)
    return scaler, training_loader, evaluation_loader


def new_model(setting, experiment, data, device):
    """A fresh model for one hyperparameter setting, with its optimizer and loss function."""
    # Reset the random numbers before every model, like set.seed() before each
    # model in R: starting weights, batch order and dropout are then the same
    # whatever order the settings and folds run in, so any one can be rerun alone
    torch.manual_seed(data["random_seed"])
    architecture = get_architecture(experiment["model"]["architecture"])
    model = architecture(len(data["variables"]), setting["hidden_size"], setting["dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=setting["learning_rate"])
    loss_function = torch.nn.BCEWithLogitsLoss()
    return model, optimizer, loss_function


def train_one_fold(pool, fold, setting, experiment, data, device):
    """Train a fresh model on every fold but `fold`, then predict the pixels of `fold`.

    The same steps as manual_zone/scratch/walkthrough_mlp.py, sections 3 to 7.

    Returns
    -------
    history     : one row per epoch (training loss, validation metrics)
    best_epoch  : the epoch whose weights the model kept
    predictions : cell_id, label, probability for every validation pixel
    """
    training_settings = experiment["training"]
    training, validation = pool[pool["fold"] != fold], pool[pool["fold"] == fold]
    # The fold's scaler isn't needed afterwards (_ = ignore it)
    _, training_loader, validation_loader = prepare_loaders(training, validation, experiment, data)
    model, optimizer, loss_function = new_model(setting, experiment, data, device)

    history, best_epoch = fit(model, training_loader, validation_loader, loss_function,
                              optimizer, device, training_settings["max_epochs"],
                              training_settings["patience"])
    predictions = predict_probabilities(model, validation_loader, device)
    return history, best_epoch, predictions


def summarise_settings(fold_results, hyperparameters):
    """One row per setting: mean and sd of each validation metric over its folds, and its best epochs."""
    folds = pd.DataFrame(fold_results)
    metrics = [name for name in folds.columns if name.startswith("validation_")]
    by_setting = folds.groupby(["setting", *hyperparameters])   # like dplyr::group_by()
    summary = pd.concat([
        by_setting.size().rename("folds_done"),
        by_setting["best_epoch"].median().rename("best_epoch_median"),
        by_setting["best_epoch"].mean().rename("best_epoch_mean"),
        by_setting[metrics].mean().add_suffix("_mean"),
        by_setting[metrics].std().add_suffix("_sd"),   # pandas std = R's sd() (n - 1)
    ], axis=1)
    return summary.reset_index().sort_values("validation_roc_auc_mean", ascending=False)


def save_cross_validation(histories, fold_results, predictions, hyperparameters, run_dir):
    """Write the cv_ files from everything finished so far; returns the per-setting summary."""
    summary = summarise_settings(fold_results, hyperparameters)
    pd.DataFrame(fold_results).to_csv(run_dir / "cv_folds.csv", index=False)
    summary.to_csv(run_dir / "cv_results.csv", index=False)
    pd.concat(histories).to_csv(run_dir / "cv_history.csv", index=False)
    # Millions of rows: parquet is smaller and faster than CSV, and keeps the
    # column types (in R: arrow::read_parquet())
    pd.concat(predictions).to_parquet(run_dir / "cv_predictions.parquet", index=False)
    return summary


def cross_validate(pool, experiment, data, device, run_dir):
    """Train every hyperparameter setting on every fold, saving the results after each fold.

    Returns the per-setting summary (as in cv_results.csv), best mean validation ROC AUC first.
    """
    settings = grid_settings(experiment)
    hyperparameters = list(settings[0])   # the setting's names: dropout, hidden_size, learning_rate
    histories, fold_results, predictions = [], [], []

    for setting_number, setting in enumerate(settings, start=1):
        for fold in range(1, data["n_folds"] + 1):
            started = time.perf_counter()
            history, best_epoch, fold_predictions = train_one_fold(pool, fold, setting,
                                                                   experiment, data, device)
            minutes = (time.perf_counter() - started) / 60
            metrics = compute_metrics(fold_predictions["label"], fold_predictions["probability"])

            # Label every row with its setting and fold, so the runs can be told apart
            labels = {"setting": setting_number, **setting, "fold": fold}
            histories.append(history.assign(**labels)[[*labels, *history.columns]])
            predictions.append(fold_predictions.assign(setting=setting_number, fold=fold)
                               [["setting", "fold", "cell_id", "label", "probability"]])
            fold_results.append({**labels, "best_epoch": best_epoch, "epochs_run": len(history),
                                 "minutes": round(minutes, 2),
                                 **{f"validation_{name}": value for name, value in metrics.items()}})

            # Rewrite the files now, so a crash (or a laptop restart) mid-grid
            # loses only the fold in progress
            summary = save_cross_validation(histories, fold_results, predictions,
                                            hyperparameters, run_dir)
            # flush=True: show the line straight away, also when output goes to a log file
            print(f"setting {setting_number}/{len(settings)} {setting}, fold {fold}: "
                  f"best epoch {best_epoch} of {len(history)}, "
                  f"validation ROC AUC {metrics['roc_auc']:.3f}, {minutes:.1f} min", flush=True)
    return summary


def train_final_model(run_dir, device):
    """Step (c): retrain the best setting on the whole pool, then score the test set once.

    Everything comes from the run folder (config.yaml, splits.csv, the cv_
    files), so the result is the same straight after cross-validation or a
    day later with --final-only.

    Returns test_results: the setting, its epochs and minutes, and the test metrics.
    """
    with open(run_dir / "config.yaml") as file:
        saved_config = yaml.safe_load(file)
    experiment, data = saved_config["experiment"], saved_config["data"]

    # Cross-validation must be complete, or the "best" setting is only the best so far
    folds_done = len(pd.read_csv(run_dir / "cv_folds.csv"))
    folds_expected = len(grid_settings(experiment)) * data["n_folds"]
    if folds_done != folds_expected:
        raise RuntimeError(f"Cross-validation has {folds_done} of {folds_expected} folds; "
                           "finish it before the final model")

    # The winner: cv_results.csv is sorted best mean validation ROC AUC first.
    # Its values come back as decimals (256.0), hence int() and float()
    best_row = pd.read_csv(run_dir / "cv_results.csv").iloc[0]
    setting = {"hidden_size": int(best_row["hidden_size"]), "dropout": float(best_row["dropout"]),
               "learning_rate": float(best_row["learning_rate"])}
    # No pixels are left to stop on, so the number of epochs comes from
    # cross-validation: the median of the folds' best epochs (one odd fold
    # can't pull it; the mean is saved alongside, to compare)
    epochs = int(round(best_row["best_epoch_median"]))

    # Pool and test pixels exactly as in steps (a) and (b), matched by cell_id
    splits = pd.read_csv(run_dir / "splits.csv")
    historical_data = load_pixel_table(data).merge(splits, on="cell_id")   # like dplyr::inner_join()
    if len(historical_data) != len(splits):
        raise ValueError("The pixel table no longer matches splits.csv: the data changed since this run")
    pool = historical_data[historical_data["split"] != "test"]
    test = historical_data[historical_data["split"] == "test"]

    # The same recipe as one fold: the whole pool takes the place of the
    # training folds, the test set the place of the validation fold
    print(f"Final model: setting {int(best_row['setting'])} {setting}, {epochs} epochs "
          f"on all {len(pool):,} pool pixels (downsampled)", flush=True)
    scaler, training_loader, test_loader = prepare_loaders(pool, test, experiment, data)
    model, optimizer, loss_function = new_model(setting, experiment, data, device)

    # A fixed number of epochs and no early stopping: the test set must not
    # steer training in any way, or its score would flatter the model
    started = time.perf_counter()
    training_losses = []
    for epoch in range(epochs):
        training_losses.append(train_one_epoch(model, training_loader, loss_function, optimizer, device))
    minutes = (time.perf_counter() - started) / 60

    # What predict.py will load: the weights (a state_dict: every layer's
    # numbers, by name, like saveRDS() of the coefficients) and the scaler
    torch.save(model.state_dict(), run_dir / "model.pt")
    save_scaler(scaler, run_dir)

    # The test set, scored once
    test_predictions = predict_probabilities(model, test_loader, device)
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


def main(experiment_path, final_only=False):
    experiment, data = load_configs(experiment_path)
    if final_only:
        # Step (c) alone, on a run folder whose cross-validation has finished
        train_final_model(REPO_ROOT / "runs" / experiment["name"], choose_device(experiment["device"]))
        return

    target, seed = data["target"], data["random_seed"]
    # The data first, then the run folder: an unmounted network drive, a copy
    # that differs from its source, or a file read_pixel_table refuses stops
    # the run here, before an existing folder is replaced (with overwrite: true
    # the old order deleted the previous run first; NOTES 2026-12-16)
    historical_data = load_pixel_table(data)
    run_dir = prepare_run_folder(experiment, data)
    record_data_file(data, run_dir)
    pool, test = hold_out_test(historical_data, target, data["test_fraction"], seed)
    pool["fold"] = assign_folds(pool, target, data["n_folds"], seed)
    save_splits(pool, test, run_dir)

    print(f"Run folder: {run_dir}")
    print(f"Pixels: {len(historical_data):,}; test {len(test):,} (burned {test[target].mean():.3f}), "
          f"cross-validation pool {len(pool):,} (burned {pool[target].mean():.3f})")
    print(pool.groupby("fold")[target].agg(pixels="size", burned_share="mean").round(3))

    # Step (b): every hyperparameter setting on every fold
    device = choose_device(experiment["device"])
    print(f"Device: {device}", flush=True)
    summary = cross_validate(pool, experiment, data, device, run_dir)
    # The headline columns only; cv_results.csv has every metric
    print(summary[["setting", "hidden_size", "dropout", "learning_rate", "best_epoch_median",
                   "validation_roc_auc_mean", "validation_roc_auc_sd",
                   "validation_average_precision_mean"]].round(4).to_string(index=False))

    # Step (c): the best setting retrained on the whole pool, scored once on the test set
    train_final_model(run_dir, device)


if __name__ == "__main__":
    # Runs only when started as a command (python -m edf_dnn.train.run ...),
    # not when imported, e.g. by the tests
    parser = argparse.ArgumentParser(description="Train one experiment from its config file.")
    parser.add_argument("config", help="experiment YAML, e.g. configs/experiments/mlp_two_layer.yaml")
    # A switch: present = True, absent = False. argparse turns the dash into
    # an underscore, so --final-only arrives as arguments.final_only
    parser.add_argument("--final-only", action="store_true",
                        help="only step (c), on a run folder whose cross-validation has finished")
    arguments = parser.parse_args()
    main(arguments.config, arguments.final_only)
