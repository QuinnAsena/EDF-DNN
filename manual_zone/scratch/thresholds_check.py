"""From a probability map to answers: thresholds, and the expected number of burned cells.

Validation predictions only: half 2 of every fold of every repeat, from each
run's ensemble (ensemble_predictions.parquet). The test set is never read.
For each model, the 5 starts' probabilities are averaged per fold and
calibrated as in the report (MLP and CNN: undo_downsampling with the burned
share of that round's training folds; the U-Net trains on the real share and
is left as it is).

Two questions, the two ways to use a probability map:

1. How many cells burn? The sum of the calibrated probabilities is the
   number of burned cells the model expects; compared here with the number
   that burned. No threshold is needed for this, and a yes/no map would
   change the answer (it counts every flagged cell as burned).
2. Which cells to flag, if a yes/no map is wanted? Four rules for the
   threshold, each chosen on half 1 (all folds pooled) and scored on half 2,
   so the choice never sees the pixels that score it:
   - 0.5: flag a cell if a burn is more likely than not;
   - flag as many cells as burned (prevalence): the threshold is the
     quantile of the probabilities that flags the burned share of half 1;
   - maximum TSS (true skill statistic, recall + specificity - 1), searched
     on a grid of thresholds;
   - a cost ratio: if a missed burn costs c times a false alarm, flag when
     p > 1 / (1 + c) (Elkan 2001); here c = 4, so p > 0.2.
     The threshold needs calibrated probabilities to mean this.

Writes runs/scratch_thresholds/thresholds.csv and prints it.
Run: pixi run python manual_zone/scratch/thresholds_check.py
"""

import numpy as np
import pandas as pd

from edf_dnn.data.source import REPO_ROOT
from edf_dnn.report.runs import training_burned_shares
from edf_dnn.train.calibration import undo_downsampling

RUNS = REPO_ROOT / "runs"
OUTPUT = RUNS / "scratch_thresholds"
# Run name -> whether it trained on downsampled (1:1) pixels, so needs the correction
MODELS = {"mlp_two_layer": True, "cnn_patch": True, "unet": False}
COST_RATIO = 4


def scores_at(labels, probabilities, threshold):
    """Share flagged and the confusion-matrix scores when cells at or above the threshold are flagged."""
    flagged = probabilities >= threshold
    burned = labels == 1
    recall = (flagged & burned).sum() / burned.sum()
    specificity = (~flagged & ~burned).sum() / (~burned).sum()
    return {
        "flagged_share": flagged.mean(),
        "recall": recall,
        "precision": (flagged & burned).sum() / max(flagged.sum(), 1),
        "specificity": specificity,
        "tss": recall + specificity - 1,
    }


def calibrated_validation(name, downsampled):
    """One row per (repeat, fold, cell): label, half, and the ensemble's calibrated probability."""
    run_dir = RUNS / name
    predictions = pd.read_parquet(run_dir / "ensemble_predictions.parquet")
    # The 5 starts of a fold predict the same pixels: their mean is the fold's ensemble prediction
    averaged = predictions.groupby(["repeat", "fold", "cell_id"], as_index=False).agg(
        label=("label", "first"), probability=("probability", "mean")
    )
    halves = pd.read_parquet(run_dir / "folds.parquet", columns=["repeat", "cell_id", "half"])
    averaged = averaged.merge(halves, on=["repeat", "cell_id"]).merge(
        training_burned_shares(run_dir), on=["repeat", "fold"]
    )
    probabilities = averaged["probability"].to_numpy()
    averaged["calibrated"] = (
        undo_downsampling(probabilities, averaged["training_burned_share"].to_numpy())
        if downsampled
        else probabilities
    )
    return averaged


rows = []
for name, downsampled in MODELS.items():
    pixels = calibrated_validation(name, downsampled)
    choose, score = pixels[pixels["half"] == 1], pixels[pixels["half"] == 2]
    labels_1, probabilities_1 = choose["label"].to_numpy(), choose["calibrated"].to_numpy()
    labels_2, probabilities_2 = score["label"].to_numpy(), score["calibrated"].to_numpy()

    # 1. Expected against actual number of burned cells (half 2; 12 folds, so each pixel 3 times)
    print(
        f"\n{name}: half 2, {len(score):,} predictions, {labels_2.sum():,.0f} burned, "
        f"{probabilities_2.sum():,.0f} expected (sum of probabilities): "
        f"{probabilities_2.sum() / labels_2.sum():.2f} times the burned count"
    )

    # 2. Thresholds, chosen on half 1
    grid = np.round(np.arange(0.02, 0.9, 0.005), 3)
    tss_on_half_1 = np.array([scores_at(labels_1, probabilities_1, t)["tss"] for t in grid])
    rules = {
        "0.5": 0.5,
        "as many as burned": np.quantile(probabilities_1, 1 - labels_1.mean()),
        "maximum TSS": grid[tss_on_half_1.argmax()],
        f"cost ratio {COST_RATIO}": 1 / (1 + COST_RATIO),
    }
    for rule, threshold in rules.items():
        rows.append({"model": name, "rule": rule, "threshold": threshold, "burned_share": labels_2.mean(),
                     **scores_at(labels_2, probabilities_2, threshold)})

results = pd.DataFrame(rows)
OUTPUT.mkdir(exist_ok=True)
results.to_csv(OUTPUT / "thresholds.csv", index=False)
print()
print(results.round(3).to_string(index=False))
