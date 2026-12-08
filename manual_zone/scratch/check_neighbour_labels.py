"""How much does a validation pixel's neighbourhood give away on random folds?

compare_cnn_batch_size.py scored ROC AUC 0.979 for the CNN on random fold 1,
far above the MLP's 0.913 on the same fold. This is the check behind the explanation in
NOTES (2026-12-04, "Patch CNN: first runs on the real data"): on random
folds almost every validation pixel sits next to training pixels with the
same label, and the CNN's window shows it their predictors.

For each validation pixel of random fold 1, it counts the training pixels
(the downsampled 50/50 set the networks train on) inside the 3 x 3 window
around it (its 8 neighbours) and inside the CNN's 15 x 15 window, and how
many of those carry the validation pixel's label.

Run it line by line with Shift+Enter (console starts in the repo root), or all
at once (about a minute) with:
    pixi run python manual_zone/scratch/check_neighbour_labels.py
"""

import numpy as np
import rioxarray
import torch
import yaml

from edf_dnn.data.grid import crop_to_grid, open_stack, to_pixel_table
from edf_dnn.data.splits import assign_folds, downsample, hold_out_test

# ---------------------------------------------------------------------------
# 0. Settings
# ---------------------------------------------------------------------------
config = yaml.safe_load(open("configs/data_dev.yaml"))   # the development data
target, variables, seed = config["target"], config["variables"], config["random_seed"]

# ---------------------------------------------------------------------------
# 1. Load, as always
# ---------------------------------------------------------------------------
stack = open_stack(f"{config['data_dir']}/{config['historical_raster']}", [target] + variables)
template = rioxarray.open_rasterio(f"{config['data_dir']}/{config['future_raster']}")
historical_data = to_pixel_table(crop_to_grid(stack, template))
n_rows, n_columns = template.rio.height, template.rio.width

# ---------------------------------------------------------------------------
# 2. Random split, fold 1 validates, training pixels downsampled to 50/50
#    (as in walkthrough_cnn.py and compare_cnn_batch_size.py)
# ---------------------------------------------------------------------------
pool, test = hold_out_test(historical_data, target, config["test_fraction"], seed)
pool["fold"] = assign_folds(pool, target, config["n_folds"], seed)
training, validation = pool[pool["fold"] != 1], pool[pool["fold"] == 1]
balanced = downsample(training, target, seed)

# ---------------------------------------------------------------------------
# 3. Two maps of the training pixels: 1 where a burned (or an unburned)
#    training pixel is, 0 everywhere else
# ---------------------------------------------------------------------------
def training_map(pixels):
    """A 0/1 grid with a 1 in each of these pixels' cells, shaped (1, 1, rows, columns) for pooling."""
    cells = np.zeros(n_rows * n_columns, dtype=np.float32)
    cells[pixels["cell_id"].to_numpy() - 1] = 1     # cell_id counts from 1, row by row (as table_to_grid)
    return torch.from_numpy(cells.reshape(1, 1, n_rows, n_columns))


burned_training = training_map(balanced[balanced[target] == 1])
unburned_training = training_map(balanced[balanced[target] == 0])

# ---------------------------------------------------------------------------
# 4. Count the training pixels in the window around each validation pixel
# ---------------------------------------------------------------------------
# A moving-window sum, like terra::focal(x, w = matrix(1, 15, 15), fun = sum):
# average pooling with stride 1 is a moving-window mean (padded cells count
# as 0), and the mean times the number of cells in the window is the sum.
# The centre cell is the validation pixel itself, 0 on both training maps.
validation_cells = validation["cell_id"].to_numpy() - 1
validation_label = validation[target].to_numpy()


def window_counts(grid, window):
    """Number of 1s in the window x window square around every validation pixel."""
    window_mean = torch.nn.functional.avg_pool2d(grid, window, stride=1, padding=window // 2)
    return (window_mean * window**2).numpy().ravel()[validation_cells]


for window in [3, 15]:
    burned_nearby = window_counts(burned_training, window)
    unburned_nearby = window_counts(unburned_training, window)
    training_nearby = burned_nearby + unburned_nearby
    # Of those, how many have the same label as the validation pixel in the middle
    same_label_nearby = np.where(validation_label == 1, burned_nearby, unburned_nearby)
    same_label_share = same_label_nearby / np.maximum(training_nearby, 1)   # 0/0 counts as 0
    for label_value, label_name in [(1, "burned"), (0, "unburned")]:
        chosen = validation_label == label_value
        print(f"{window} x {window} window, {label_name} validation pixels: "
              f"touch a same-label training pixel {np.mean(same_label_nearby[chosen] >= 1):.3f} | "
              f"training pixels in the window {np.mean(training_nearby[chosen]):.1f} | "
              f"share of them with the same label {np.mean(same_label_share[chosen]):.3f}")

# For contrast: the training pixels are half burned, so if labels were
# scattered at random, about half the training pixels in a window would share
# the validation pixel's label
print("burned share of the training pixels:", round(balanced[target].mean(), 3))

# ---------------------------------------------------------------------------
# 5. Neighbouring windows, by hand
# ---------------------------------------------------------------------------
# Two 15 x 15 windows one cell apart share 15 rows x 14 columns
print(15 * 14, "of", 15 * 15, "cells shared")

# Tidy up before exit, which avoids rioxarray's harmless shutdown message
del stack, template
import gc
gc.collect()
