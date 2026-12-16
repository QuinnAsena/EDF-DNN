"""Interactive walkthrough of spatial block folds on the real data, with the
package's own functions (edf_dnn.data.blocks; design: docs/NOTES.md,
"Spatial folds: design", 2026-12-02).

This began as the prototype of data/blocks.py, with its own copies of the
functions; it now imports them, so what gets checked is what run.py will
use. Its results in NOTES (2026-12-02) came from the development data at
50 km; this gives the real data's, at data.yaml's block size (200 km, the
colleague's), with 50 and 100 km beside it, and the test set at a test
fraction of 0.1 and 0.2 (section 7).

Run it line by line with Shift+Enter (console starts in the repo root), or all
at once (about 2 minutes) with:  pixi run python manual_zone/scratch/verify_blocks.py
(as a whole script the maps are skipped unless you add plt.show()).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import KDTree

from edf_dnn.data.blocks import assign_block_folds, assign_blocks, distance_to_training_km, hold_out_test_blocks
from edf_dnn.data.source import load_data_config
from edf_dnn.data.splits import assign_folds, hold_out_test
from edf_dnn.train.run import load_pixel_table

# ---------------------------------------------------------------------------
# 1. The pixel table, as run.py reads it
# ---------------------------------------------------------------------------
config = load_data_config()   # configs/data.yaml: the real data
target, seed = config["target"], config["random_seed"]
grid = config["grid"]
block_size_km = config["block_size_km"]   # 200: the colleague's size (NOTES 2026-12-16)

# The copy in data/ is checked against the source on the network drive first
historical_data = load_pixel_table(config)
print(len(historical_data), round(historical_data[target].mean(), 3))  # 1,311,645 pixels, 0.166 burned

# x and y are pixel centres in metres (ESRI:102001, Canada Albers), 1.2 km apart
print(historical_data[["x", "y"]].describe().round(0))
print(np.diff(np.sort(historical_data["x"].unique())).min())   # 1200.0, the cell size (larger steps: columns with no forest cell)

# ---------------------------------------------------------------------------
# 2. Blocks: which 200 x 200 km square each pixel falls in
# ---------------------------------------------------------------------------
# assign_blocks: floor division gives each pixel its block's column and row,
# like the cells of terra::aggregate() laid over the grid (but in km, not in
# whole cells: 200 km is 166.7 cells of 1.2 km, so a block edge can cut
# through a cell row), then one number per (column, row) pair
historical_data["block_id"] = assign_blocks(historical_data, block_size_km)

pixels_per_block = historical_data["block_id"].value_counts()
print(len(pixels_per_block))                       # 103 blocks hold data
print(pixels_per_block.describe().round(0))        # a full block holds up to 27,889 cells (167 x 167); edge blocks and those with water, non-forest or gaps fewer

# ---------------------------------------------------------------------------
# 3. Test blocks, then folds: whole blocks only
# ---------------------------------------------------------------------------
# hold_out_test_blocks: StratifiedGroupKFold keeps each group (block) whole
# and spreads the burned and unburned pixels evenly over round(1 /
# test_fraction) splits; the first split becomes the test set
pool, test = hold_out_test_blocks(historical_data, target, config["test_fraction"], seed)
pool = pool.copy()                                 # a table of its own, so a new column doesn't touch historical_data

print(len(pool), len(test), round(len(test) / len(historical_data), 3))   # roughly test_fraction of the pixels, not exactly: whole blocks
print(test["block_id"].nunique())                  # how many blocks make up the test set
print(round(pool[target].mean(), 3), round(test[target].mean(), 3))      # burned share in the pool and the test set
print(set(pool["block_id"]).isdisjoint(test["block_id"]))                # True: no block in both

# assign_block_folds: five folds of the pool, the same way
pool["fold"] = assign_block_folds(pool, target, config["n_folds"], seed)

print(pool.groupby("fold").agg(pixels=(target, "size"), blocks=("block_id", "nunique"),
                               burned_share=(target, "mean")).round(3))
print(pool.groupby("block_id")["fold"].nunique().max())  # 1: every block sits in a single fold

# ---------------------------------------------------------------------------
# 4. Maps: where the test blocks and the folds are
# ---------------------------------------------------------------------------
# As in verify_splits.py: each pixel's code back on the grid by its cell_id
# (row by row from the top left, so a reshape puts it in its row and column)
split_code = np.full(grid["n_rows"] * grid["n_columns"], np.nan)
split_code[test["cell_id"] - 1] = 0                        # 0 = test
split_code[pool["cell_id"] - 1] = pool["fold"]             # 1-5 = fold
# The cell centres' coordinates, from the grid in data.yaml (y falls row by row)
x_centres = grid["x_first_column"] + np.arange(grid["n_columns"]) * grid["cell_size_m"]
y_centres = grid["y_top_row"] - np.arange(grid["n_rows"]) * grid["cell_size_m"]
split_map = xr.DataArray(split_code.reshape(grid["n_rows"], grid["n_columns"]),
                         dims=("y", "x"), coords={"y": y_centres, "x": x_centres})
map_style = {"levels": np.arange(-0.5, 6), "cmap": "tab10",
             "cbar_kwargs": {"ticks": range(6), "label": "0 = test, 1-5 = fold"}}
plt.figure()
# imshow draws the 5 million cells as one image (plot() would draw each as a polygon)
split_map.plot.imshow(**map_style)       # a patchwork of 200 km squares
# A 400 x 400 cell window (480 km) around the middle of the data: a few whole squares
middle_row = int(np.median((pool["cell_id"] - 1) // grid["n_columns"]))
middle_column = int(np.median((pool["cell_id"] - 1) % grid["n_columns"]))
plt.figure()
split_map.isel(y=slice(middle_row - 200, middle_row + 200),
               x=slice(middle_column - 200, middle_column + 200)).plot.imshow(**map_style)

# ---------------------------------------------------------------------------
# 5. Distance from each validation pixel to the nearest training pixel
# ---------------------------------------------------------------------------
# Fold 1 validates, the other four train, as in run.py.
# distance_to_training_km: a KDTree indexes the training pixels' locations
# so that "nearest training pixel" is a fast lookup instead of every
# validation-training pair of distances, like FNN::get.knnx() in R
training, validation = pool[pool["fold"] != 1], pool[pool["fold"] == 1]
validation_distance_km = distance_to_training_km(training, validation)
print(validation_distance_km.describe().round(1))   # 1.2 km at block edges, up to about half a block (100 km) at block centres

# The same lookup with random folds (run.py's current split): nearly every
# validation pixel has a training pixel right next to it
random_pool, _ = hold_out_test(historical_data, target, config["test_fraction"], seed)
random_folds = assign_folds(random_pool, target, config["n_folds"], seed)
random_tree = KDTree(random_pool.loc[random_folds != 1, ["x", "y"]].to_numpy())
random_distance_m, _ = random_tree.query(random_pool.loc[random_folds == 1, ["x", "y"]].to_numpy())
print(round(np.mean(random_distance_m == grid["cell_size_m"]), 3))  # share with a training pixel one cell (1.2 km) away: a direct neighbour

# Every fold's validation pixels, and the test pixels against the whole pool
distance_km = pd.concat([distance_to_training_km(pool[pool["fold"] != fold], pool[pool["fold"] == fold])
                         for fold in range(1, config["n_folds"] + 1)])
test_distance_km = distance_to_training_km(pool, test)

# The buffer on the validation side: score only pixels at least d km from
# training. How many pixels (and burned pixels) would be left to score?
for d in [0, 2, 5, 10, 20]:
    kept, kept_test = distance_km >= d, test_distance_km >= d
    print(d, round(kept.mean(), 2), int(pool.loc[kept, target].sum()),
          round(kept_test.mean(), 2), int(test.loc[kept_test, target].sum()))
# columns: d, share of validation pixels kept, burned kept, the same for test

# Distance bins for "validation AUC by distance", widened for 200 km blocks
# (the development data's bins stopped at 25 km): an AUC needs both
# classes, so each bin needs enough burned pixels
distance_bin = pd.cut(distance_km, [0, 1.5, 3, 5, 10, 25, 50, 100, np.inf])
print(pool.groupby(distance_bin, observed=True)[target].agg(["size", "sum", "mean"]).round(3))
# columns: pixels, burned pixels, burned share; the first bin (0, 1.5] holds the direct neighbours


# ---------------------------------------------------------------------------
# 6. Three block sizes side by side
# ---------------------------------------------------------------------------
def block_split(table, size_km, test_fraction, offset_km=0):
    """Sections 2 and 3 in one go, with the package's functions: blocks, test blocks, folds of the pool.

    offset_km shifts the block grid (section 7)."""
    table = table.assign(block_id=assign_blocks(table, size_km, offset_km))
    size_pool, size_test = hold_out_test_blocks(table, target, test_fraction, seed)
    size_pool = size_pool.assign(fold=assign_block_folds(size_pool, target, config["n_folds"], seed))
    return size_pool, size_test


summary_rows = []
for size_km in [50, 100, 200]:
    size_pool, size_test = block_split(historical_data.drop(columns="block_id"), size_km,
                                       config["test_fraction"])
    size_distance = pd.concat([distance_to_training_km(size_pool[size_pool["fold"] != fold],
                                                       size_pool[size_pool["fold"] == fold])
                               for fold in range(1, config["n_folds"] + 1)])
    fold_pixels = size_pool["fold"].value_counts()
    fold_burned = size_pool.groupby("fold")[target].mean()
    summary_rows.append({
        "block_km": size_km,
        "blocks": size_pool["block_id"].nunique() + size_test["block_id"].nunique(),
        "test_blocks": size_test["block_id"].nunique(),
        "test_share": round(len(size_test) / len(historical_data), 3),
        "test_burned": round(size_test[target].mean(), 3),
        "fold_pixels_min": fold_pixels.min(), "fold_pixels_max": fold_pixels.max(),
        "fold_burned_min": round(fold_burned.min(), 3), "fold_burned_max": round(fold_burned.max(), 3),
        "median_km": round(size_distance.median(), 1),
        **{f"kept_d{d}": round((size_distance >= d).mean(), 2) for d in [2, 5, 10]},
    })
print(pd.DataFrame(summary_rows).to_string(index=False))
# The 200 km row matches sections 3 and 5: same functions, same seed

# ---------------------------------------------------------------------------
# 7. The test set at 200 km: a tenth or a fifth of the blocks?
# ---------------------------------------------------------------------------
# test_fraction is the held-out test set, scored once at the very end; the
# folds then split what is left (the pool). With about 100 blocks, a tenth
# is about 10 squares of 200 km, so which squares land in it could move the
# test score.
#
# The seed can't show how much the draw matters: StratifiedGroupKFold
# shuffles the blocks, then sorts them by their burned and unburned counts
# and deals them out greedily, so the shuffle only breaks ties between
# blocks with identical counts, which 200 km blocks never have. Every seed
# gives the same test set (NOTES 2026-12-16). Shifting the block grid
# (offset_km, as the repeats of repeated spatial cross-validation will)
# gives different blocks, so different test sets: five shifts of 40 km
test_rows = []
for test_fraction in [0.1, 0.2]:
    for offset_km in [0, 40, 80, 120, 160]:
        size_pool, size_test = block_split(historical_data.drop(columns="block_id"), 200,
                                           test_fraction, offset_km)
        test_rows.append({
            "test_fraction": test_fraction, "offset_km": offset_km,
            "test_blocks": size_test["block_id"].nunique(),
            "test_pixels": len(size_test),
            "test_share": round(len(size_test) / len(historical_data), 3),
            "test_burned": int(size_test[target].sum()),
            "test_burned_share": round(size_test[target].mean(), 3),
            "validation_pixels_per_fold": int(size_pool["fold"].value_counts().mean()),
        })
test_table = pd.DataFrame(test_rows)
print(test_table.to_string(index=False))
# Over the five shifts: how far the test set's size and burned share wander
print(test_table.groupby("test_fraction")[["test_share", "test_burned_share"]].agg(["min", "max"]))

# Maps of the test blocks at 0.1 and 0.2 (unshifted grid), side by side
figure, axes = plt.subplots(1, 2, figsize=(12, 6))
for axis, test_fraction in zip(axes, [0.1, 0.2]):
    _, size_test = block_split(historical_data.drop(columns="block_id"), 200, test_fraction)
    is_test = np.full(grid["n_rows"] * grid["n_columns"], np.nan)
    is_test[historical_data["cell_id"] - 1] = 0            # 0 = pool
    is_test[size_test["cell_id"] - 1] = 1                  # 1 = test
    axis.imshow(is_test.reshape(grid["n_rows"], grid["n_columns"]), cmap="coolwarm", interpolation="nearest")
    axis.set_title(f"test_fraction {test_fraction}: test blocks in red")
