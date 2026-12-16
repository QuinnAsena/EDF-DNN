"""Interactive walkthrough of spatial block folds on the real data, before any
of it goes into edf_dnn.data.blocks (design: docs/NOTES.md, "Spatial folds:
design", 2026-12-02).

Its results in NOTES (2026-12-02) came from the development data; a rerun
gives the real data's. Next step (with the user): import the functions from
edf_dnn.data.blocks instead of the copies here, and add 200 km (data.yaml's
block_size_km) to the sizes compared.

Run it line by line with Shift+Enter (console starts in the repo root), or all
at once with:  pixi run python manual_zone/scratch/verify_blocks.py
(as a whole script the maps are skipped unless you add plt.show()).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import KDTree
from sklearn.model_selection import StratifiedGroupKFold

from edf_dnn.data.source import load_data_config
from edf_dnn.data.splits import assign_folds, hold_out_test
from edf_dnn.train.run import load_pixel_table

# ---------------------------------------------------------------------------
# 1. The pixel table, as run.py reads it
# ---------------------------------------------------------------------------
config = load_data_config()   # configs/data.yaml: the real data
target, seed = config["target"], config["random_seed"]
n_test_splits = round(1 / config["test_fraction"])   # 10: one tenth of the blocks is the test set
grid = config["grid"]

# The copy in data/ is checked against the source on the network drive first
historical_data = load_pixel_table(config)
print(len(historical_data), round(historical_data[target].mean(), 3))  # 1,311,645 pixels, 0.166 burned

# x and y are pixel centres in metres (ESRI:102001, Canada Albers), 1.2 km apart
print(historical_data[["x", "y"]].describe().round(0))
print(np.diff(np.sort(historical_data["x"].unique())).min())   # 1200.0, the cell size (larger steps: columns with no forest cell)

# ---------------------------------------------------------------------------
# 2. Blocks: which 50 x 50 km square each pixel falls in
# ---------------------------------------------------------------------------
block_size_km = 50
block_size_m = block_size_km * 1000
# Floor division gives each pixel its block's column and row, like the cells
# of terra::aggregate() laid over the grid (but in km, not in whole cells:
# 50 km is 41.7 cells of 1.2 km, so a block edge can cut through a cell row)
block_column = historical_data["x"] // block_size_m
block_row = historical_data["y"] // block_size_m
# One number per (column, row) pair, like dplyr::group_indices() in R
historical_data["block_id"] = historical_data.groupby([block_column, block_row]).ngroup()

pixels_per_block = historical_data["block_id"].value_counts()
print(len(pixels_per_block))                       # number of blocks that hold data
print(pixels_per_block.describe().round(0))        # a full 50 km block holds up to 1,764 cells (42 x 42); edge blocks and those with non-forest or gaps fewer

# ---------------------------------------------------------------------------
# 3. Test blocks, then folds: whole blocks only
# ---------------------------------------------------------------------------
# StratifiedGroupKFold keeps each group (block) whole and spreads the burned
# and unburned pixels evenly over the splits. With 10 splits, each split
# holds about a tenth of the pixels: the first one becomes the test set.
# next() takes the first split only, like [[1]] on an R list.
test_splitter = StratifiedGroupKFold(n_splits=n_test_splits, shuffle=True, random_state=seed)
pool_positions, test_positions = next(test_splitter.split(
    historical_data, historical_data[target], groups=historical_data["block_id"]))
pool = historical_data.iloc[pool_positions].copy()
test = historical_data.iloc[test_positions].copy()

print(len(pool), len(test), round(len(test) / len(historical_data), 3))   # ~10% of pixels in test
print(round(pool[target].mean(), 3), round(test[target].mean(), 3))      # similar burned share
print(set(pool["block_id"]).isdisjoint(test["block_id"]))                # True: no block in both

# Five folds of the pool, the same way. split() hands out row positions; each
# position's fold is the round in which it validates
fold_splitter = StratifiedGroupKFold(n_splits=config["n_folds"], shuffle=True, random_state=seed)
fold_of_position = np.zeros(len(pool), dtype=int)
for fold, (_, validation_positions) in enumerate(
        fold_splitter.split(pool, pool[target], groups=pool["block_id"]), start=1):
    fold_of_position[validation_positions] = fold
pool["fold"] = fold_of_position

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
split_map.plot.imshow(**map_style)       # a patchwork of 50 km squares, not salt and pepper
# The same 40 x 40 cell window (48 km) as in verify_splits.py: whole squares now
middle_row = int(np.median((pool["cell_id"] - 1) // grid["n_columns"]))
middle_column = int(np.median((pool["cell_id"] - 1) % grid["n_columns"]))
plt.figure()
split_map.isel(y=slice(middle_row - 20, middle_row + 20),
               x=slice(middle_column - 20, middle_column + 20)).plot.imshow(**map_style)

# ---------------------------------------------------------------------------
# 5. Distance from each validation pixel to the nearest training pixel
# ---------------------------------------------------------------------------
# Fold 1 validates, the other four train, as in run.py
training, validation = pool[pool["fold"] != 1], pool[pool["fold"] == 1]
# A KDTree indexes the training pixels' locations so that "nearest training
# pixel" is a fast lookup instead of every validation-training pair of
# distances, like FNN::get.knnx() in R
tree = KDTree(training[["x", "y"]].to_numpy())
distance_m, _ = tree.query(validation[["x", "y"]].to_numpy())   # _ = which training pixel; not needed
validation_distance_km = pd.Series(distance_m / 1000, index=validation.index)
print(validation_distance_km.describe().round(1))   # 1.2 km at block edges, more towards block centres

# The same lookup with random folds (run.py's current split): nearly every
# validation pixel has a training pixel right next to it
random_pool, _ = hold_out_test(historical_data, target, config["test_fraction"], seed)
random_folds = assign_folds(random_pool, target, config["n_folds"], seed)
random_tree = KDTree(random_pool.loc[random_folds != 1, ["x", "y"]].to_numpy())
random_distance_m, _ = random_tree.query(random_pool.loc[random_folds == 1, ["x", "y"]].to_numpy())
print(round(np.mean(random_distance_m == grid["cell_size_m"]), 3))  # share with a training pixel one cell (1.2 km) away: a direct neighbour


def distance_to_training_km(training, evaluation):
    """Distance in km from each evaluation pixel to its nearest training pixel."""
    distance_m, _ = KDTree(training[["x", "y"]].to_numpy()).query(evaluation[["x", "y"]].to_numpy())
    return pd.Series(distance_m / 1000, index=evaluation.index)


# Every fold's validation pixels, and the test pixels against the whole pool
distance_km = pd.concat([distance_to_training_km(pool[pool["fold"] != fold], pool[pool["fold"] == fold])
                         for fold in range(1, config["n_folds"] + 1)])
test_distance_km = distance_to_training_km(pool, test)
print(distance_km.loc[validation.index].equals(validation_distance_km))   # True: same as the step-through

# The buffer on the validation side: score only pixels at least d km from
# training. How many pixels (and burned pixels) would be left to score?
for d in [0, 2, 5, 10]:
    kept, kept_test = distance_km >= d, test_distance_km >= d
    print(d, round(kept.mean(), 2), int(pool.loc[kept, target].sum()),
          round(kept_test.mean(), 2), int(test.loc[kept_test, target].sum()))
# columns: d, share of validation pixels kept, burned kept, the same for test

# The distance bins planned for "validation AUC by distance": an AUC needs
# both classes, so each bin needs enough burned pixels
distance_bin = pd.cut(distance_km, [0, 1.5, 3, 5, 10, 25, np.inf])
print(pool.groupby(distance_bin, observed=True)[target].agg(["size", "sum", "mean"]).round(3))
# columns: pixels, burned pixels, burned share; the first bin (0, 1.5] holds the direct neighbours


# ---------------------------------------------------------------------------
# 6. Three block sizes side by side
# ---------------------------------------------------------------------------
def block_split(table, block_size_km):
    """Sections 2 and 3 in one go: block ids, test blocks, then folds of the pool."""
    block_size_m = block_size_km * 1000
    table = table.assign(block_id=table.groupby(
        [table["x"] // block_size_m, table["y"] // block_size_m]).ngroup())
    splitter = StratifiedGroupKFold(n_splits=n_test_splits, shuffle=True, random_state=seed)
    pool_positions, test_positions = next(splitter.split(table, table[target], groups=table["block_id"]))
    pool, test = table.iloc[pool_positions].copy(), table.iloc[test_positions].copy()
    splitter = StratifiedGroupKFold(n_splits=config["n_folds"], shuffle=True, random_state=seed)
    fold_of_position = np.zeros(len(pool), dtype=int)
    for fold, (_, validation_positions) in enumerate(
            splitter.split(pool, pool[target], groups=pool["block_id"]), start=1):
        fold_of_position[validation_positions] = fold
    pool["fold"] = fold_of_position
    return pool, test


summary_rows = []
for size_km in [25, 50, 100]:
    size_pool, size_test = block_split(historical_data.drop(columns="block_id"), size_km)
    size_distance = pd.concat([distance_to_training_km(size_pool[size_pool["fold"] != fold],
                                                       size_pool[size_pool["fold"] == fold])
                               for fold in range(1, config["n_folds"] + 1)])
    fold_pixels = size_pool["fold"].value_counts()
    fold_burned = size_pool.groupby("fold")[target].mean()
    summary_rows.append({
        "block_km": size_km,
        "blocks": size_pool["block_id"].nunique() + size_test["block_id"].nunique(),
        "test_share": round(len(size_test) / len(historical_data), 3),
        "test_burned": round(size_test[target].mean(), 3),
        "fold_pixels_min": fold_pixels.min(), "fold_pixels_max": fold_pixels.max(),
        "fold_burned_min": round(fold_burned.min(), 3), "fold_burned_max": round(fold_burned.max(), 3),
        "median_km": size_distance.median(),
        **{f"kept_d{d}": round((size_distance >= d).mean(), 2) for d in [2, 5, 10]},
    })
print(pd.DataFrame(summary_rows).to_string(index=False))
# The 50 km row matches section 3 and 5: same function, same seed
