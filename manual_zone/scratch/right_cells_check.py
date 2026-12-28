"""Do the models find the right burned cells? By the size of the burned patch, and at coarser scales.

Validation predictions only (the test set is never read): each repeat's
out-of-fold predictions (out_of_fold_predictions in src/edf_dnn/report/
runs.py), where every pool pixel is predicted once, by the round that didn't
train on it, so the four rounds make one complete map. Ensembles, calibrated.

For each model and repeat:
- caught at the matched area: flag the riskiest cells until as many are
  flagged as burned; the share of burned cells among them (flagging at
  random catches the burned share, about 16%);
- by patch size: burned patches are groups of touching burned cells
  (8 neighbours) over 2010-2024, so a large patch can be several fires; the
  share of each size class's burned cells that was flagged;
- by scale: the correlation between the mean predicted probability and the
  burned share in squares of 1 to 50 cells (1.2 to 60 km), keeping squares
  with pixels in at least a quarter of their cells.
Prints the mean over the 3 repeats. Run: pixi run python manual_zone/scratch/right_cells_check.py
"""

import numpy as np
import pandas as pd
from scipy import ndimage

from edf_dnn.data.grid import grid_array
from edf_dnn.data.source import load_data_config
from edf_dnn.report.runs import out_of_fold_predictions

MODELS = ["mlp_two_layer", "cnn_patch", "unet"]
GRID = load_data_config()["grid"]
PATCH_CLASSES = [1, 10, 100, 1000, np.inf]     # cells: 1-9, 10-99, 100-999, 1000+
SQUARE_SIZES = [1, 5, 10, 25, 50]              # cells: 1.2, 6, 12, 30, 60 km

rows = []
for name in MODELS:
    all_repeats = out_of_fold_predictions(name)
    for repeat, pixels in all_repeats.groupby("repeat"):
        burned = pixels["label"].to_numpy() == 1
        flagged = np.zeros(len(pixels), dtype=bool)
        flagged[np.argsort(-pixels["calibrated"].to_numpy())[: burned.sum()]] = True
        row = {"model": name, "repeat": repeat, "caught at the matched area": (flagged & burned).sum() / burned.sum()}

        # Burned patches on the grid; each burned pixel gets the size of its patch
        burned_map = grid_array(pixels["cell_id"][burned], np.ones(burned.sum()), GRID, fill=0) == 1
        patch_ids, _ = ndimage.label(burned_map, structure=np.ones((3, 3)))
        positions = pixels["cell_id"].to_numpy()[burned] - 1
        size_of_pixel = np.bincount(patch_ids.ravel())[patch_ids.ravel()[positions]]
        for low, high in zip(PATCH_CLASSES[:-1], PATCH_CLASSES[1:]):
            in_class = (size_of_pixel >= low) & (size_of_pixel < high)
            label = f"{low}-{int(high) - 1}" if np.isfinite(high) else f"{low}+"
            row[f"share of burned cells in patches of {label}"] = in_class.mean()
            row[f"caught in patches of {label}"] = flagged[burned][in_class].mean()

        # Squares: mean predicted probability against the burned share
        cell_rows = (pixels["cell_id"] - 1) // GRID["n_columns"]
        cell_columns = (pixels["cell_id"] - 1) % GRID["n_columns"]
        for size in SQUARE_SIZES:
            square = (cell_rows // size) * (GRID["n_columns"] // size + 1) + cell_columns // size
            squares = pixels.groupby(square).agg(n=("label", "size"), expected=("calibrated", "mean"),
                                                 burned=("label", "mean"))
            squares = squares[squares["n"] >= max(1, size * size / 4)]
            row[f"r in {size * 1.2:g} km squares"] = np.corrcoef(squares["expected"], squares["burned"])[0, 1]
        rows.append(row)

results = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(results.drop(columns="repeat").groupby("model", sort=False).mean().T.round(3).to_string())
