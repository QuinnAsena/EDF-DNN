"""From a probability map to answers: the expected number of burned cells, and thresholds.

Validation predictions only (the test set is never read): every run's
ensemble, the 5 starts averaged per fold and calibrated as in the report.
Both steps use the package's functions, so this script and the report can't
disagree: out_of_fold_predictions (src/edf_dnn/report/runs.py) and
threshold_rules (src/edf_dnn/train/thresholds.py).

Two questions, the two ways to use a probability map:

1. How many cells burn? The sum of the calibrated probabilities is the
   number of burned cells the model expects; compared here with the number
   that burned, on half 2. No threshold is needed for this, and a yes/no map
   would change the answer (it counts every flagged cell as burned).
2. Which cells to flag, if a yes/no map is wanted? The four rules of
   train/thresholds.py (0.5, as many as burned, maximum TSS, a cost ratio of
   4), each chosen on half 1 (all folds pooled) and scored on half 2, so the
   choice never sees the pixels that score it.

Writes runs/scratch_thresholds/thresholds.csv and prints it.
Run: pixi run python manual_zone/scratch/thresholds_check.py
"""

import pandas as pd

from edf_dnn.data.source import REPO_ROOT
from edf_dnn.report.runs import out_of_fold_predictions
from edf_dnn.train.thresholds import threshold_rules

OUTPUT = REPO_ROOT / "runs" / "scratch_thresholds"
MODELS = ["mlp_two_layer", "cnn_patch", "unet"]
COST_RATIO = 4

tables = []
for name in MODELS:
    pixels = out_of_fold_predictions(name)
    choose, score = pixels[pixels["half"] == 1], pixels[pixels["half"] == 2]

    # 1. Expected against actual number of burned cells (half 2; each pixel once per repeat)
    expected, burned = score["calibrated"].sum(), score["label"].sum()
    print(f"{name}: half 2, {len(score):,} predictions, {burned:,.0f} burned, {expected:,.0f} expected "
          f"(sum of probabilities): {expected / burned:.2f} times the burned count")

    # 2. Thresholds, chosen on half 1 and scored on half 2
    table = threshold_rules(choose["label"], choose["calibrated"], score["label"], score["calibrated"], COST_RATIO)
    tables.append(table.assign(model=name))

results = pd.concat(tables)[["model", "rule", "threshold", "burned_share", "flagged_share", "recall", "precision",
                             "specificity", "true_skill_statistic"]]
OUTPUT.mkdir(exist_ok=True)
results.to_csv(OUTPUT / "thresholds.csv", index=False)
print()
print(results.round(3).to_string(index=False))
