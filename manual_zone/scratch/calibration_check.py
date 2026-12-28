"""Does the fixed correction calibrate the ensembles? And would a fitted one (Platt scaling) do better?

Validation predictions only: half 2 of every fold of every repeat, from
each run's ensemble (ensemble_predictions.parquet: every start's
probability for every validation pixel). The test set is never read.

For each model and fold, the 5 starts' probabilities are averaged (the
ensemble's cross-validation prediction), then scored on half 2 three ways:

- as trained: the probabilities as the model gives them;
- fixed correction ("route 1"): undo_downsampling with the burned share of
  that round's training folds; nothing fitted. Not for the U-Net, which
  trains on the real burned share;
- Platt scaling ("route 3", fitted): a logistic regression of the label on
  the logit of the probability, fitted on half 1 of the same fold and
  applied to half 2. In R: glm(label ~ qlogis(p), family = binomial) on
  half 1, then predict(type = "response") on half 2.

ROC AUC is the same for all three (both transforms keep the order of the
pixels), so the comparison is about the level of the probabilities: mean
probability against the burned share, Brier skill and log loss.

Writes runs/scratch_calibration/folds.csv (one row per model, fold and
method) and prints the means. Run: pixi run python manual_zone/scratch/calibration_check.py
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from edf_dnn.data.source import REPO_ROOT
from edf_dnn.train.calibration import undo_downsampling
from edf_dnn.train.metrics import compute_metrics

RUNS = REPO_ROOT / "runs"
OUTPUT = RUNS / "scratch_calibration"
# Run name -> whether it trained on downsampled (1:1) pixels; the U-Net trains on whole tiles
MODELS = {"mlp_single": True, "mlp_two_layer": True, "mlp_tapered": True, "cnn_patch": True, "unet": False}


def logit(probabilities):
    """log(p / (1 - p)), with p kept a hair inside (0, 1) so it stays finite."""
    clipped = np.clip(probabilities, 1e-7, 1 - 1e-7)
    return np.log(clipped / (1 - clipped))


rows, shares = [], []
for name, downsampled in MODELS.items():
    run_dir = RUNS / name
    predictions = pd.read_parquet(run_dir / "ensemble_predictions.parquet")
    # The ensemble's prediction: the mean of the 5 starts, pixel by pixel
    # (like dplyr::summarise(probability = mean(probability), .by = c(repeat, fold, cell_id)))
    averaged = predictions.groupby(["repeat", "fold", "cell_id"], as_index=False).agg(
        label=("label", "first"), probability=("probability", "mean"))
    halves = pd.read_parquet(run_dir / "folds.parquet", columns=["repeat", "cell_id", "half"])
    averaged = averaged.merge(halves, on=["repeat", "cell_id"])
    # Every pool pixel is validated once per repeat, so one repeat's validation
    # rows hold every pool pixel's label: the training folds of a round are the other three
    reference = pd.read_csv(run_dir / "ensemble_results.csv").set_index(["repeat", "fold"])

    for (repeat, fold), validation in averaged.groupby(["repeat", "fold"]):
        in_repeat = averaged[averaged["repeat"] == repeat]
        training_share = in_repeat.loc[in_repeat["fold"] != fold, "label"].mean()
        shares.append({"model": name, "repeat": repeat, "fold": fold, "training_burned_share": training_share})
        stopping_half = validation[validation["half"] == 1]
        scoring_half = validation[validation["half"] == 2]
        labels, probabilities = scoring_half["label"].to_numpy(), scoring_half["probability"].to_numpy()

        methods = {"as trained": probabilities}
        if downsampled:
            methods["fixed correction"] = undo_downsampling(probabilities, training_share)
        # Platt scaling: two numbers (slope and intercept on the logit scale), fitted
        # on half 1; C=inf turns the default penalty off, so it is a plain logistic regression, like glm()
        platt = LogisticRegression(C=np.inf).fit(logit(stopping_half["probability"].to_numpy())[:, None],
                                                     stopping_half["label"])
        methods["Platt (fitted on half 1)"] = platt.predict_proba(logit(probabilities)[:, None])[:, 1]

        for method, scored in methods.items():
            metrics = compute_metrics(labels, scored)
            # A check that this is the run's own ensemble score (ROC AUC doesn't depend on the
            # method; Platt's logit and back can round two nearly equal probabilities into a tie, 1e-9 apart)
            difference = metrics["roc_auc"] - reference.loc[(repeat, fold), "validation_roc_auc"]
            assert abs(difference) < 1e-6, (name, repeat, fold, method, difference)
            rows.append({"model": name, "repeat": repeat, "fold": fold, "method": method,
                         "burned_share": labels.mean(), "mean_probability": scored.mean(),
                         "roc_auc": metrics["roc_auc"], "brier_skill_score": metrics["brier_skill_score"],
                         "log_loss": metrics["log_loss"]})

folds = pd.DataFrame(rows)
OUTPUT.mkdir(exist_ok=True)
folds.to_csv(OUTPUT / "folds.csv", index=False)

print("Half 2, mean over the 12 folds (the ensembles' cross-validation predictions)\n")
summary = (folds.groupby(["model", "method"], sort=False)
           [["burned_share", "mean_probability", "roc_auc", "brier_skill_score", "log_loss"]].mean())
print(summary.round(3).to_string())

# Fixed correction against Platt, fold by fold, for the downsampled models
wide = folds.pivot_table(index=["model", "repeat", "fold"], columns="method", values="brier_skill_score")
paired = (wide["Platt (fitted on half 1)"] - wide["fixed correction"]).dropna()
print("\nBrier skill, Platt minus fixed correction (half 2):")
for name, differences in paired.groupby(level="model", sort=False):
    print(f"  {name}: mean {differences.mean():+.4f}, Platt higher on {(differences > 0).sum()} of "
          f"{len(differences)} folds, range {differences.min():+.3f} to {differences.max():+.3f}")

shares = pd.DataFrame(shares)
print(f"\nTraining folds' burned share over the 12 rounds: {shares['training_burned_share'].min():.4f} to "
      f"{shares['training_burned_share'].max():.4f} (mean {shares['training_burned_share'].mean():.4f})")
