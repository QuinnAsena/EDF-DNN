"""Finer early stopping and lower learning rates for the CNN: does it stop overfitting after one epoch?

Why: PatchCNN's chosen setting (12: learning rate 1e-4, weight decay 0.1,
dropout 0.3) does best on half 1 after its first epoch on 7 of 12 folds, and
on 22 of its 60 ensemble starts. After that its half-1 ROC AUC drifts down
while its training loss keeps falling (means over the folds: 0.761 at epoch
1, 0.723 at epoch 10). An epoch is about 1,000 weight updates for the CNN
(about 260,000 balanced pixels in batches of 256), and half 1 is checked only
at its end, so the best point may lie inside the first epoch, where early
stopping can't see it. And the grid chose its lowest learning rate, at the
grid's edge, so lower ones may do better. Two questions:
1. Checking half 1 five times per epoch (about every 200 updates) instead of
   once: does early stopping find a better point?
2. Learning rates of 3e-5 and 1e-5, below the grid's 1e-4: does the CNN learn
   more slowly but further before it overfits?

What it does: setting 12 with its learning rate set to 1e-4, 3e-5 or 1e-5,
from 3 seeds (1984-1986) on repeat 1's four folds: 36 trainings, on the same
training pixels as the runs (downsampling keeps data.yaml's seed). Each
training checks half 1 five times per epoch, and early stopping is replayed
for two rules on the way, each by fit()'s rule (keep a strictly better half-1
ROC AUC; stop after 10 epochs without one):
- "every epoch": the epoch-end checks only, as the runs do;
- "5 per epoch": every check (patience: 10 epochs = 50 checks).
The training ends when both rules have stopped. Each rule keeps the weights
of its best check; at the end those predict the whole fold, and half 2 scores
them: each start alone, and the 3 starts averaged pixel by pixel (the
ensemble, as in run.py's step d). Half 2 never chooses anything. The test
set is not touched.

The mid-epoch checks leave the training's path alone. A pass over pixels
draws one number from torch's random generator, even unshuffled
(cnn_random_starts.py), so the generator is put back as it was after each
mid-epoch check, and the model goes back to training mode (dropout on). The
epoch-end checks are the runs' own, so at 1e-4 "every epoch" is the runs'
training.

Check built in: at 1e-4, "every epoch" must repeat cnn_patch's ensemble
starts 1-3 on repeat 1 (ensemble_history.csv, ensemble_folds.csv): the same
training loss and half-1 ROC AUC epoch by epoch, up to the GPU's TF32
rounding (NOTES 2026-12-22), and the same best epochs. --tiny runs the same
code on made-up data on the CPU and compares it with run.train_model_on_fold,
which must match exactly.

Yardsticks, from the saved runs (nothing retrained): cnn_patch's and
mlp_two_layer's ensembles on repeat 1, starts 1-3 averaged, as here.

Run (one real-data job at a time: it loads the whole table, ~9 GB):
    pixi run -e cuda python manual_zone/scratch/cnn_finer_stopping.py > runs/scratch_cnn_finer_stopping.log 2>&1
On made-up data first (CPU, about a minute; writes to a temporary folder):
    pixi run python manual_zone/scratch/cnn_finer_stopping.py --tiny
Results: runs/scratch_cnn_finer_stopping/ (history.csv, chosen.csv,
scores.csv, finer_stopping.png). Resumable: each training saves its files in
trainings/ as it finishes; started again, the script skips the ones done.
"""

import argparse
import copy
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import edf_dnn.train.run as run
from edf_dnn.data.source import REPO_ROOT
from edf_dnn.data.splits import downsample
from edf_dnn.report.figures import INK_SECONDARY, TEST, TRAINING, VALIDATION, use_report_style
from edf_dnn.train.calibration import undo_downsampling
from edf_dnn.train.loop import predict_probabilities
from edf_dnn.train.metrics import compute_metrics

RULES = ("every epoch", "5 per epoch")
RUN_NAME = "cnn_patch"
YARDSTICKS = {"cnn_patch": "PatchCNN as run (1e-4, every epoch)", "mlp_two_layer": "FeedforwardTwo as run"}

# What the real run does, and the small version --tiny runs on made-up data
REAL_PLAN = {"learning_rates": [1e-4, 3e-5, 1e-5], "seeds": [1984, 1985, 1986], "repeat": 1,
             "folds": [1, 2, 3, 4], "checks_per_epoch": 5, "patience_epochs": 10, "max_epochs": 300}
TINY_PLAN = {"learning_rates": [1e-2, 3e-3], "seeds": [1984, 1985], "repeat": 1,
             "folds": [1, 2], "checks_per_epoch": 5, "patience_epochs": 3, "max_epochs": 30}


# ---------------------------------------------------------------------------
# Training with checks inside the epoch
# ---------------------------------------------------------------------------
def check_points(n_batches, checks_per_epoch):
    """After which batches of an epoch half 1 is checked: evenly spaced, the last at the epoch's end."""
    return sorted({max(1, round(k * n_batches / checks_per_epoch)) for k in range(1, checks_per_epoch + 1)})


def half1_check(model, stopping_loader, device, restore):
    """Half 1's predictions now; with restore=True, torch's random numbers and training mode are put back.

    A pass over a loader draws one number from torch's random generator (for
    the loader's workers, even unshuffled). Mid-epoch, that would change the
    next epoch's batch order and so the whole training; saving the
    generator's state and setting it back, like saving .Random.seed in R and
    restoring it, undoes the draw. The epoch-end check is the runs' own, so
    it keeps its draw.
    """
    if restore:
        cpu_state = torch.get_rng_state()
        gpu_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    predictions = predict_probabilities(model, stopping_loader, device)   # sets eval mode: dropout off
    if restore:
        torch.set_rng_state(cpu_state)
        if gpu_states is not None:
            torch.cuda.set_rng_state_all(gpu_states)
        model.train()   # back to training mode for the rest of the epoch
    return predictions


def train_with_checks(model, optimizer, loss_function, training_loader, stopping_loader, device, plan):
    """train_one_epoch's steps, checking half 1 several times per epoch; early stopping replayed for RULES.

    Returns
    -------
    history : one row per check: epoch, check, updates so far, training loss
              since the last check (and over the epoch, at its end), half-1
              ROC AUC, average precision and mean probability
    rules   : per rule, its best check (epoch, check, updates, half-1 ROC
              AUC) and a copy of the weights there
    """
    n_batches = len(training_loader)
    checks = check_points(n_batches, plan["checks_per_epoch"])
    patience_updates = plan["patience_epochs"] * n_batches   # 10 epochs, counted in weight updates
    rules = {rule: {"best": -1.0, "epoch": 0, "check": 0, "updates": 0, "weights": None, "stopped": False}
             for rule in RULES}
    rows, updates = [], 0
    for epoch in range(1, plan["max_epochs"] + 1):
        model.train()   # training mode: dropout on
        loss_sum, counted_sum, epoch_loss_sum, epoch_counted_sum, check = 0.0, 0, 0.0, 0, 0
        for batch_number, (features, labels, _) in enumerate(training_loader, start=1):
            # The steps of loop.train_one_epoch, unchanged
            features, labels = features.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(features).squeeze(1)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()
            counted = int((labels >= 0).sum())
            loss_sum += loss.item() * counted
            counted_sum += counted
            epoch_loss_sum += loss.item() * counted
            epoch_counted_sum += counted
            updates += 1
            if batch_number not in checks:
                continue

            check += 1
            end_of_epoch = batch_number == n_batches
            predictions = half1_check(model, stopping_loader, device, restore=not end_of_epoch)
            metrics = compute_metrics(predictions["label"], predictions["probability"])
            rows.append({"epoch": epoch, "check": check, "updates": updates, "batches_per_epoch": n_batches,
                         "end_of_epoch": end_of_epoch, "training_loss": loss_sum / counted_sum,
                         "epoch_training_loss": epoch_loss_sum / epoch_counted_sum if end_of_epoch else np.nan,
                         "half1_roc_auc": metrics["roc_auc"],
                         "half1_average_precision": metrics["average_precision"],
                         "half1_mean_probability": predictions["probability"].mean()})
            loss_sum, counted_sum = 0.0, 0

            # fit()'s rule for each: keep a strictly better score, stop after `patience` without one
            for rule, state in rules.items():
                if state["stopped"] or (rule == "every epoch" and not end_of_epoch):
                    continue
                if metrics["roc_auc"] > state["best"]:
                    # deepcopy freezes the weights; state_dict() alone keeps changing with training
                    state.update(best=metrics["roc_auc"], epoch=epoch, check=check, updates=updates,
                                 weights=copy.deepcopy(model.state_dict()))
                elif updates - state["updates"] >= patience_updates:
                    state["stopped"] = True
        if all(state["stopped"] for state in rules.values()):
            break
    return pd.DataFrame(rows), rules


def fold_inputs(pool, folds, repeat, fold, setting, experiment, data, grid_pixels, device):
    """One fold's loaders, as run.train_model_on_fold makes them, plus the whole fold's, for half 2 at the end.

    Returns (loaders, training, validation, training_burned_share); the share
    is before downsampling, for the prior correction (calibration.py)
    """
    training, validation = run.fold_split(pool, folds, repeat, fold, data)
    scaler, grid = run.prepare_inputs(training, experiment, data, grid_pixels, device)
    balanced = downsample(training, data["target"], data["random_seed"])
    stopping = validation[validation["half"] == run.STOPPING_HALF]
    loaders = {"training": run.make_loader(balanced, scaler, grid, setting, experiment, data, training=True),
               "stopping": run.make_loader(stopping, scaler, grid, setting, experiment, data),
               "whole fold": run.make_loader(validation, scaler, grid, setting, experiment, data)}
    return loaders, training, validation, training[data["target"]].mean()


def train_one(learning_rate, seed, loaders, validation, setting, experiment, data, device, plan):
    """One training from `seed`; afterwards each rule's best weights predict the whole fold.

    Returns (history, chosen, predictions): chosen has one row per rule;
    predictions has rule, cell_id, label, probability and half
    """
    model, optimizer, loss_function = run.new_model({**setting, "learning_rate": learning_rate},
                                                    experiment, data, device, seed)
    history, rules = train_with_checks(model, optimizer, loss_function, loaders["training"],
                                       loaders["stopping"], device, plan)
    chosen, predictions = [], []
    for rule, state in rules.items():
        model.load_state_dict(state["weights"])
        predicted = predict_probabilities(model, loaders["whole fold"], device)
        predictions.append(predicted.merge(validation[["cell_id", "half"]], on="cell_id").assign(rule=rule))
        chosen.append({"rule": rule, "epoch": state["epoch"], "check": state["check"], "updates": state["updates"],
                       "position": state["updates"] / len(loaders["training"]), "half1_roc_auc": state["best"],
                       "epochs_run": int(history["epoch"].max())})
    return history, pd.DataFrame(chosen), pd.concat(predictions, ignore_index=True)


# ---------------------------------------------------------------------------
# Scores on half 2
# ---------------------------------------------------------------------------
def half2_scores(predictions, training_burned_share):
    """Half 2's ROC AUC and average precision, and after the prior correction its mean probability and Brier skill."""
    scored = predictions[predictions["half"] == run.SCORING_HALF]
    metrics = compute_metrics(scored["label"], scored["probability"])
    corrected = undo_downsampling(scored["probability"].to_numpy(), training_burned_share)
    corrected_metrics = compute_metrics(scored["label"], corrected)
    return {"half2_roc_auc": metrics["roc_auc"], "half2_average_precision": metrics["average_precision"],
            "half2_mean_probability": corrected.mean(),
            "half2_brier_skill_score": corrected_metrics["brier_skill_score"]}


def score_starts(predictions_by_seed, training_burned_share, labels):
    """Each start alone, then the starts averaged pixel by pixel (the ensemble); one row each.

    predictions_by_seed: {seed: predictions with cell_id, label, half, probability}
    labels: the columns the rows carry, e.g. {"arm": ..., "fold": ...}
    """
    rows = [{**labels, "seed": str(seed), **half2_scores(predictions, training_burned_share)}
            for seed, predictions in predictions_by_seed.items()]
    stacked = pd.concat(predictions_by_seed.values(), ignore_index=True)
    # Average first, then correct, as run.py and the report do
    averaged = stacked.groupby(["cell_id", "label", "half"], as_index=False)["probability"].mean()
    rows.append({**labels, "seed": "average", **half2_scores(averaged, training_burned_share)})
    return rows


def arm_name(learning_rate, rule):
    """'1e-04, every epoch': a learning rate and a stopping rule."""
    return f"{learning_rate:.0e}, {rule}"


# ---------------------------------------------------------------------------
# Checks against the runs
# ---------------------------------------------------------------------------
def compare_with_saved_run(history, chosen, fold, seed, saved_history, saved_folds, repeat):
    """At 1e-4, 'every epoch' against cnn_patch's ensemble start of the same seed: print the differences."""
    start = seed - 1983   # step (d): start s has seed 1984 + s - 1
    saved = saved_history[(saved_history["repeat"] == repeat) & (saved_history["fold"] == fold)
                          & (saved_history["start"] == start)].set_index("epoch")
    mine = history[history["end_of_epoch"]].set_index("epoch")
    common = saved.index.intersection(mine.index)
    roc_difference = (mine.loc[common, "half1_roc_auc"] - saved.loc[common, "stopping_half_roc_auc"]).abs().max()
    loss_difference = (mine.loc[common, "epoch_training_loss"] - saved.loc[common, "training_loss"]).abs().max()
    saved_best = saved_folds[(saved_folds["repeat"] == repeat) & (saved_folds["fold"] == fold)
                             & (saved_folds["start"] == start)]["best_epoch"].iloc[0]
    my_best = chosen.loc[chosen["rule"] == "every epoch", "epoch"].iloc[0]
    print(f"   check against the run's start {start}: {len(common)} epochs, largest difference in half-1 "
          f"ROC AUC {roc_difference:.5f}, in training loss {loss_difference:.5f}; best epoch {my_best} "
          f"(run: {saved_best}) {'ok' if my_best == saved_best and roc_difference < 0.003 else 'DIFFERS'}",
          flush=True)


def compare_with_train_model_on_fold(history, chosen, training, validation, setting, experiment, data,
                                     device, grid_pixels, seed, plan):
    """--tiny: 'every epoch' must equal run.train_model_on_fold exactly (on the CPU nothing rounds differently)."""
    reference_experiment = {**experiment, "training": {**experiment["training"],
                                                       "patience": plan["patience_epochs"],
                                                       "max_epochs": plan["max_epochs"]}}
    _, _, _, reference, reference_best, _ = run.train_model_on_fold(training, validation, setting,
                                                                    reference_experiment, data, device,
                                                                    grid_pixels, seed)
    mine = history[history["end_of_epoch"]].set_index("epoch")
    reference = reference.set_index("epoch")
    common = reference.index.intersection(mine.index)
    roc_difference = (mine.loc[common, "half1_roc_auc"] - reference.loc[common, "stopping_half_roc_auc"]).abs().max()
    loss_difference = (mine.loc[common, "epoch_training_loss"] - reference.loc[common, "training_loss"]).abs().max()
    my_best = chosen.loc[chosen["rule"] == "every epoch", "epoch"].iloc[0]
    same = len(common) == len(reference) and roc_difference == 0 and loss_difference < 1e-12 \
        and my_best == reference_best
    print(f"   against run.train_model_on_fold: {len(common)} of {len(reference)} epochs, differences "
          f"{roc_difference:.2g} (half-1 ROC AUC) and {loss_difference:.2g} (training loss); best epoch "
          f"{my_best} (run.py: {reference_best}) {'ok' if same else 'DIFFERS'}", flush=True)
    return same


# ---------------------------------------------------------------------------
# The figure
# ---------------------------------------------------------------------------
def draw_figure(history, scores, plan, path):
    """Left: half-1 ROC AUC through training, per learning rate. Right: half 2's scores per learning rate and rule."""
    use_report_style()
    colours = dict(zip(plan["learning_rates"], [TRAINING, VALIDATION, TEST]))
    figure, (curve_axis, score_axis) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.2, 1]})

    # Left: the mean over every training of a learning rate, at the checks all of them reached
    for learning_rate, trainings in history.groupby("learning_rate"):
        n_trainings = trainings.groupby(["fold", "seed"]).ngroups
        by_check = trainings.groupby(["epoch", "check"]).agg(half1_roc_auc=("half1_roc_auc", "mean"),
                                                            trainings=("half1_roc_auc", "size")).reset_index()
        by_check = by_check[by_check["trainings"] == n_trainings]
        position = by_check["epoch"] - 1 + by_check["check"] / plan["checks_per_epoch"]
        curve_axis.plot(position, by_check["half1_roc_auc"], color=colours[learning_rate], linewidth=2,
                        label=f"learning rate {learning_rate:.0e}")
    curve_axis.set(xlabel="epochs (5 checks each)", ylabel="ROC AUC on half 1",
                   title="Half 1 through training (mean over folds and starts)")
    curve_axis.legend(loc="lower right")

    # Right: one row per learning rate and rule; open = a single start (mean), filled = 3 starts averaged
    arms = [(learning_rate, rule) for learning_rate in plan["learning_rates"] for rule in RULES]
    for row, (learning_rate, rule) in enumerate(arms):
        arm = scores[scores["arm"] == arm_name(learning_rate, rule)]
        single = arm.loc[arm["seed"] != "average", "half2_roc_auc"].mean()
        averaged = arm.loc[arm["seed"] == "average", "half2_roc_auc"].mean()
        score_axis.plot(single, row, "o", markerfacecolor="none", markeredgecolor=colours[learning_rate],
                        markersize=8, markeredgewidth=2)
        score_axis.plot(averaged, row, "o", color=colours[learning_rate], markersize=8)
    for name, label in YARDSTICKS.items():
        yardstick = scores[(scores["arm"] == label) & (scores["seed"] == "average")]
        if len(yardstick):
            value = yardstick["half2_roc_auc"].mean()
            score_axis.axvline(value, color=INK_SECONDARY, linestyle="--", linewidth=1)
            score_axis.annotate(label.replace(" as run", "\nas run"), (value, len(arms) - 0.4), fontsize=7,
                                color=INK_SECONDARY, ha="center", va="bottom", annotation_clip=False)
    score_axis.set_yticks(range(len(arms)), [arm_name(*arm) for arm in arms])
    score_axis.invert_yaxis()
    score_axis.set(xlabel="ROC AUC on half 2 (mean over folds)",
                   title="Open: one start   Filled: 3 starts averaged")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def made_up_inputs():
    """--tiny: 20 x 20 made-up pixels (as tests/test_run.py), a small CNN and its data settings."""
    generator = np.random.default_rng(1984)
    side = 20
    row, column = np.divmod(np.arange(side * side), side)
    pixels = pd.DataFrame({"cell_id": np.arange(1, side * side + 1),
                           "x": 500.0 + 1000 * column, "y": 500.0 + 1000 * (side - 1 - row),
                           "first": generator.random(side * side), "second": generator.random(side * side)})
    pixels["burned01"] = (pixels["first"] > 0.6).astype(float)
    data = {"target": "burned01", "variables": ["first", "second"], "random_seed": 1984, "test_fraction": 0.2,
            "n_folds": 3, "block_size_km": 2, "n_repeats": 1, "grid": {"n_rows": side, "n_columns": side}}
    experiment = {"model": {"architecture": "PatchCNN", "hidden_size": [8], "dropout": [0.3], "patch_size": [3]},
                  "training": {"learning_rate": [0.01], "weight_decay": [0.1], "batch_size": 16,
                               "max_epochs": 30, "patience": 3}}
    pool, _, folds = run.make_splits(pixels, data)
    setting = {"hidden_size": 8, "dropout": 0.3, "learning_rate": 0.01, "patch_size": 3, "weight_decay": 0.1}
    return experiment, data, setting, pool, folds, pixels[["cell_id", "first", "second"]]


def real_inputs():
    """cnn_patch's chosen setting, its saved split and the whole table's predictors (for the grid)."""
    experiment, data = run.load_configs(REPO_ROOT / "configs" / "experiments" / f"{RUN_NAME}.yaml")
    run_dir = REPO_ROOT / "runs" / RUN_NAME
    best_row = pd.read_csv(run_dir / "cv_results.csv").iloc[0]
    setting = {key: int(best_row[key]) if key in ("hidden_size", "patch_size") else float(best_row[key])
               for key in run.grid_settings(experiment)[0]}
    print(f"{RUN_NAME}: setting {int(best_row['setting'])} {setting}", flush=True)
    historical_data = run.load_pixel_table(data)
    pool, _ = run.read_saved_splits(historical_data, run_dir)   # the test pixels stay unused
    folds = pd.read_parquet(run_dir / "folds.parquet")
    grid_pixels = historical_data[["cell_id", *data["variables"]]]
    return experiment, data, setting, pool, folds, grid_pixels


def yardstick_rows(plan, shares, folds):
    """The saved ensembles' starts 1-3 on the same folds, scored as here (nothing retrained)."""
    rows = []
    halves = folds.loc[folds["repeat"] == plan["repeat"], ["cell_id", "half"]]
    n_starts = len(plan["seeds"])
    for name, label in YARDSTICKS.items():
        saved = pd.read_parquet(REPO_ROOT / "runs" / name / "ensemble_predictions.parquet",
                                filters=[("repeat", "==", plan["repeat"]), ("start", "<=", n_starts)])
        saved = saved.merge(halves, on="cell_id")
        for fold in plan["folds"]:
            one_fold = saved[saved["fold"] == fold]
            by_seed = {1983 + start: starts.drop(columns="start")
                       for start, starts in one_fold.groupby("start")}
            rows += score_starts(by_seed, shares[fold], {"arm": label, "learning_rate": np.nan, "rule": "",
                                                          "fold": fold})
    return rows


def main(tiny):
    plan = TINY_PLAN if tiny else REAL_PLAN
    output = Path(tempfile.mkdtemp(prefix="cnn_finer_stopping_")) if tiny \
        else REPO_ROOT / "runs" / "scratch_cnn_finer_stopping"
    trainings_dir = output / "trainings"
    trainings_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu") if tiny else run.choose_device("auto")
    print(f"device: {device}; results in {output}", flush=True)

    started = time.perf_counter()   # like Sys.time() in R
    experiment, data, setting, pool, folds, grid_pixels = made_up_inputs() if tiny else real_inputs()
    if not tiny:
        saved_history = pd.read_csv(REPO_ROOT / "runs" / RUN_NAME / "ensemble_history.csv")
        saved_folds = pd.read_csv(REPO_ROOT / "runs" / RUN_NAME / "ensemble_folds.csv")
    print(f"inputs ready in {(time.perf_counter() - started) / 60:.1f} min", flush=True)

    histories, choices, scores, shares, all_same = [], [], [], {}, True
    for fold in plan["folds"]:
        loaders, training, validation, shares[fold] = fold_inputs(pool, folds, plan["repeat"], fold, setting,
                                                                  experiment, data, grid_pixels, device)
        print(f"repeat {plan['repeat']}, fold {fold}: {len(loaders['training'])} weight updates per epoch, "
              f"checks after batches {check_points(len(loaders['training']), plan['checks_per_epoch'])}",
              flush=True)
        for learning_rate in plan["learning_rates"]:
            predictions_by_rule = {rule: {} for rule in RULES}
            for seed in plan["seeds"]:
                stem = trainings_dir / f"rate{learning_rate:.0e}_repeat{plan['repeat']}_fold{fold}_seed{seed}"
                files = {kind: stem.with_name(f"{stem.name}_{kind}") for kind in
                         ("history.csv", "predictions.parquet", "chosen.csv")}
                if files["chosen.csv"].exists():   # written last: the training finished before
                    history = pd.read_csv(files["history.csv"])
                    chosen = pd.read_csv(files["chosen.csv"])
                    predictions = pd.read_parquet(files["predictions.parquet"])
                    print(f"   {learning_rate:.0e}, seed {seed}: done before", flush=True)
                else:
                    training_started = time.perf_counter()
                    history, chosen, predictions = train_one(learning_rate, seed, loaders, validation, setting,
                                                             experiment, data, device, plan)
                    history.to_csv(files["history.csv"], index=False)
                    predictions.to_parquet(files["predictions.parquet"], index=False)
                    chosen.to_csv(files["chosen.csv"], index=False)
                    picks = ", ".join(f"{row.rule}: epoch {row.epoch} check {row.check} "
                                      f"(half 1 {row.half1_roc_auc:.3f})" for row in chosen.itertuples())
                    print(f"   {learning_rate:.0e}, seed {seed}: {chosen['epochs_run'].iloc[0]} epochs, {picks}; "
                          f"{(time.perf_counter() - training_started) / 60:.1f} min", flush=True)
                if tiny:
                    all_same &= compare_with_train_model_on_fold(
                        history, chosen, training, validation, {**setting, "learning_rate": learning_rate},
                        experiment, data, device, grid_pixels, seed, plan)
                elif learning_rate == 1e-4:
                    compare_with_saved_run(history, chosen, fold, seed, saved_history, saved_folds, plan["repeat"])
                histories.append(history.assign(learning_rate=learning_rate, fold=fold, seed=seed))
                choices.append(chosen.assign(learning_rate=learning_rate, fold=fold, seed=seed))
                for rule in RULES:
                    predictions_by_rule[rule][seed] = predictions[predictions["rule"] == rule].drop(columns="rule")
            for rule in RULES:
                scores += score_starts(predictions_by_rule[rule], shares[fold],
                                       {"arm": arm_name(learning_rate, rule), "learning_rate": learning_rate,
                                        "rule": rule, "fold": fold})
        del loaders   # a CNN's patch datasets each hold a padded copy of the grid (about 2 GB)

    if not tiny:
        scores += yardstick_rows(plan, shares, folds)
    history, chosen, scores = pd.concat(histories), pd.concat(choices), pd.DataFrame(scores)
    history.to_csv(output / "history.csv", index=False)
    chosen.to_csv(output / "chosen.csv", index=False)
    scores.to_csv(output / "scores.csv", index=False)

    # The summary: per learning rate and rule (and yardstick), means over the folds
    singles = scores[scores["seed"] != "average"]
    summary = pd.DataFrame({
        "chosen at (epochs, median)": chosen.assign(arm=[arm_name(r, s) for r, s in
                                                          zip(chosen["learning_rate"], chosen["rule"])])
                                            .groupby("arm")["position"].median(),
        "one start": singles.groupby("arm")["half2_roc_auc"].mean(),
        "spread between starts (sd)": singles.groupby(["arm", "fold"])["half2_roc_auc"].std()
                                             .groupby("arm").mean(),
        "3 starts averaged": scores[scores["seed"] == "average"].groupby("arm")["half2_roc_auc"].mean(),
        "average precision (averaged)": scores[scores["seed"] == "average"]
                                        .groupby("arm")["half2_average_precision"].mean(),
        "Brier skill (averaged, corrected)": scores[scores["seed"] == "average"]
                                             .groupby("arm")["half2_brier_skill_score"].mean(),
    })
    pd.set_option("display.width", 200)
    print("\nHalf 2, means over the folds:\n" + summary.round(3).to_string(), flush=True)
    by_fold = scores[scores["seed"] == "average"].pivot(index="fold", columns="arm", values="half2_roc_auc")
    print("\n3 starts averaged, ROC AUC on half 2 by fold:\n" + by_fold.round(3).to_string(), flush=True)
    draw_figure(history, scores, plan, output / "finer_stopping.png")
    if tiny:
        print(f"\nreplay against run.train_model_on_fold: {'all ok' if all_same else 'SOME DIFFER'}")
    print(f"\ndone in {(time.perf_counter() - started) / 60:.1f} min; figure {output / 'finer_stopping.png'}",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tiny", action="store_true", help="made-up data on the CPU, to check the code")
    main(parser.parse_args().tiny)
