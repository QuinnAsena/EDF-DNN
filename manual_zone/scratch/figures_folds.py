"""Figures of the spatial cross-validation: where each pixel goes, and the folds on the map.

What test_fraction and n_folds do to the pixels is simple arithmetic, but
easy to lose track of: the test set comes off first, the folds split what
is left (the pool), and balancing then drops most unburned training pixels.
Three figures, from the package's own split functions on the real data,
with data.yaml's 200 km blocks:

1. split_shares.png: one round of cross-validation (fold 1 validating), as
   shares of all pixels, for test_fraction 0.1 or 0.2 and 5 or 4 folds
2. fold_rounds_test0.1_folds5.png and fold_rounds_test0.2_folds4.png: one
   map per round (each fold validates once), with the 200 km block grid
3. shifted_grid.png: the idea behind repeated spatial cross-validation:
   round 1 on the block grid as it is, and shifted by 100 km. The test set
   stays put; only the folds are redrawn

Run it line by line with Shift+Enter, or all at once (about a minute) with:
    pixi run python manual_zone/scratch/figures_folds.py
The figures go to runs/scratch_fold_figures/.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from edf_dnn.data.blocks import assign_block_folds, assign_blocks, hold_out_test_blocks
from edf_dnn.data.grid import cell_ids_from_xy
from edf_dnn.data.source import historical_table_path, load_data_config
from edf_dnn.data.splits import downsample

# ---------------------------------------------------------------------------
# 1. Settings and the pixels
# ---------------------------------------------------------------------------
data = load_data_config()                         # configs/data.yaml
target, seed, grid = data["target"], data["random_seed"], data["grid"]
block_size_km = data["block_size_km"]             # 200
cell_size_m = grid["cell_size_m"]
# The options compared, as (test_fraction, n_folds), written out because
# data.yaml's own setting is one of them (0.2 with 4 folds since 2026-12-16,
# the colleague's split; 0.1 with 5 folds before)
current = (data["test_fraction"], data["n_folds"])     # (0.2, 4)
options = [(0.1, 5), (0.2, 5), (0.2, 4)]
map_options = [(0.1, 5), (0.2, 4)]

output_dir = Path("runs/scratch_fold_figures")
output_dir.mkdir(parents=True, exist_ok=True)

# Only the columns a split needs: x/y (blocks, cell_id) and the label, from
# the copy in data/ once checked against the source. Sorted by cell_id, as
# read_pixel_table sorts them, so balancing draws the same pixels as run.py
pixels = pd.read_csv(historical_table_path(data), usecols=["x", "y", target], engine="pyarrow")
pixels["cell_id"] = cell_ids_from_xy(pixels["x"], pixels["y"], grid)
pixels = pixels.sort_values("cell_id").reset_index(drop=True)
n_pixels = len(pixels)
print(n_pixels)                                   # 1,311,645


# ---------------------------------------------------------------------------
# 2. One split, as run.py (a) will make it
# ---------------------------------------------------------------------------
def split(test_fraction, n_folds, fold_offset_km=0):
    """Test blocks on the block grid as it is, then folds of the pool.

    fold_offset_km shifts the grid the folds are drawn on, as repeated
    spatial cross-validation will (TODO, run.py (b)); the test set stays put.
    """
    table = pixels.assign(block_id=assign_blocks(pixels, block_size_km))
    pool, test = hold_out_test_blocks(table, target, test_fraction, seed)
    # The pool's blocks again, on the (possibly shifted) grid, then its folds
    pool = pool.assign(block_id=assign_blocks(pool, block_size_km, fold_offset_km))
    pool = pool.assign(fold=assign_block_folds(pool, target, n_folds, seed))
    return pool, test


# ---------------------------------------------------------------------------
# 3. Where the pixels go in one round (fold 1 validating), per option
# ---------------------------------------------------------------------------
rows = []
for test_fraction, n_folds in options:
    pool, test = split(test_fraction, n_folds)
    training, validation = pool[pool["fold"] != 1], pool[pool["fold"] == 1]
    # Balancing keeps every burned training pixel and as many unburned ones
    balanced = downsample(training, target, seed)
    rows.append({"option": f"test {test_fraction}, {n_folds} folds",
                 "test": len(test), "validation": len(validation),
                 "training_kept": len(balanced), "training_dropped": len(training) - len(balanced)})
counts = pd.DataFrame(rows).set_index("option")
print(counts)                                     # pixels
print((counts / n_pixels).round(3))               # shares of all pixels: each row sums to 1

# The palette (dark mode, as figures_models.py): three role colours that
# pass the colour-vision checks on the dark surface, and a darker step of
# the training blue for the pixels balancing drops
SURFACE, INK, INK_SECONDARY, FRAME_LINE = "#191919", "#efefef", "#9c9c9c", "#5a5a5a"
TRAINING, VALIDATION, TEST, DROPPED = "#338ced", "#e76624", "#00a888", "#1757ac"
segments = [("test", TEST, "test (held out)"),
            ("validation", VALIDATION, "validation (fold 1)"),
            ("training_kept", TRAINING, "training, kept by balancing"),
            ("training_dropped", DROPPED, "training, dropped by balancing")]

figure, axis = plt.subplots(figsize=(10, 3.6), facecolor=SURFACE)
axis.set_facecolor(SURFACE)
for row_number, (option, row) in enumerate(counts.iterrows()):
    left = 0.0
    for column, colour, _ in segments:
        share = row[column] / n_pixels
        # A thin surface-coloured edge separates the segments
        axis.barh(row_number, share, left=left, height=0.6, color=colour, edgecolor=SURFACE, linewidth=2)
        axis.text(left + share / 2, row_number, f"{share:.0%}", ha="center", va="center",
                  color="#ffffff", fontsize=10)
        left += share
axis.set_yticks(range(len(counts)), counts.index, color=INK_SECONDARY)
axis.invert_yaxis()                               # data.yaml's option on top
axis.set_xlim(0, 1)
axis.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
axis.tick_params(colors=INK_SECONDARY)
for side in ["top", "right", "left"]:
    axis.spines[side].set_visible(False)
axis.spines["bottom"].set_color(FRAME_LINE)
axis.legend(handles=[Patch(color=colour, label=label) for _, colour, label in segments],
            loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False,
            labelcolor=INK, fontsize=9)
figure.suptitle("One round of cross-validation (fold 1 validates): where the pixels go",
                color=INK, x=0.02, ha="left", y=1.06)
figure.text(0.02, -0.06, f"Shares of all {n_pixels:,} pixels. Whole 200 km blocks, so the shares are "
            "close to, not exactly, the fractions; folds differ a little in size.",
            color=INK_SECONDARY, fontsize=9)
figure.savefig(output_dir / "split_shares.png", dpi=130, facecolor=SURFACE, bbox_inches="tight")

# ---------------------------------------------------------------------------
# 4. Maps: each round, which pixels train, validate and wait as the test set
# ---------------------------------------------------------------------------
# 0 = no pixel (the surface), 1 = training, 2 = validation, 3 = test
role_colours = ListedColormap([SURFACE, TRAINING, VALIDATION, TEST])
role_legend = [Patch(color=TRAINING, label="training"), Patch(color=VALIDATION, label="validation"),
               Patch(color=TEST, label="test (held out)")]


def role_map(pool, test, validating_fold):
    """Each cell's role in one round, on the grid (cell_id - 1 = position, row by row)."""
    codes = np.zeros(grid["n_rows"] * grid["n_columns"], dtype=np.int8)
    codes[pool["cell_id"] - 1] = np.where(pool["fold"] == validating_fold, 2, 1)
    codes[test["cell_id"] - 1] = 3
    return codes.reshape(grid["n_rows"], grid["n_columns"])


def draw_block_grid(axis, offset_km=0):
    """The block edges as thin lines: x and y multiples of the block size, plus the offset."""
    size_m, offset_m = block_size_km * 1000, offset_km * 1000
    # In the image, cell (row r, column c) is drawn at (c, r), so an x or y
    # in metres sits at (x - x_first_column) / cell size, (y_top_row - y) / cell size
    x_low = grid["x_first_column"] - cell_size_m / 2
    x_high = x_low + grid["n_columns"] * cell_size_m
    y_high = grid["y_top_row"] + cell_size_m / 2
    y_low = y_high - grid["n_rows"] * cell_size_m
    for edge in np.arange((x_low - offset_m) // size_m, (x_high - offset_m) // size_m + 1) * size_m + offset_m:
        axis.axvline((edge - grid["x_first_column"]) / cell_size_m, color=FRAME_LINE, linewidth=0.4)
    for edge in np.arange((y_low - offset_m) // size_m, (y_high - offset_m) // size_m + 1) * size_m + offset_m:
        axis.axhline((grid["y_top_row"] - edge) / cell_size_m, color=FRAME_LINE, linewidth=0.4)


def draw_round(axis, pool, test, validating_fold, offset_km=0, title=None):
    axis.imshow(role_map(pool, test, validating_fold), cmap=role_colours, vmin=0, vmax=3,
                interpolation="nearest")
    draw_block_grid(axis, offset_km)
    axis.set_xlim(-0.5, grid["n_columns"] - 0.5)
    axis.set_ylim(grid["n_rows"] - 0.5, -0.5)     # row 0 at the top, like plot() of a SpatRaster
    axis.set_axis_off()
    validation = pool[pool["fold"] == validating_fold]
    axis.set_title(title or f"Round {validating_fold}: fold {validating_fold} validates",
                   color=INK, fontsize=10)
    axis.text(0.5, -0.03, f"{len(validation):,} validation pixels, {validation['block_id'].nunique()} blocks",
              transform=axis.transAxes, ha="center", va="top", color=INK_SECONDARY, fontsize=8)


for test_fraction, n_folds in map_options:
    pool, test = split(test_fraction, n_folds)
    figure, axes = plt.subplots(1, n_folds, figsize=(3.2 * n_folds, 4.0), facecolor=SURFACE)
    for validating_fold, axis in enumerate(axes, start=1):
        draw_round(axis, pool, test, validating_fold)
    figure.legend(handles=role_legend, loc="lower center", ncol=3, frameon=False, labelcolor=INK,
                  bbox_to_anchor=(0.5, -0.04))
    figure.suptitle(f"Spatial cross-validation, {block_size_km} km blocks: test_fraction {test_fraction}, "
                    f"{n_folds} folds ({len(test):,} test pixels, {test['block_id'].nunique()} blocks)",
                    color=INK, x=0.01, ha="left")
    figure.savefig(output_dir / f"fold_rounds_test{test_fraction}_folds{n_folds}.png", dpi=130,
                   facecolor=SURFACE, bbox_inches="tight")

# ---------------------------------------------------------------------------
# 5. Repeats: the same rule on a shifted block grid gives other folds
# ---------------------------------------------------------------------------
figure, axes = plt.subplots(1, 2, figsize=(8, 4.4), facecolor=SURFACE)
for axis, offset_km in zip(axes, [0, 100]):
    pool, test = split(*current, fold_offset_km=offset_km)
    draw_round(axis, pool, test, 1, offset_km, title=f"Round 1, block grid shifted {offset_km} km")
figure.legend(handles=role_legend, loc="lower center", ncol=3, frameon=False, labelcolor=INK,
              bbox_to_anchor=(0.5, -0.04))
figure.suptitle(f"Repeated spatial cross-validation: the folds redrawn on a shifted grid "
                f"(test_fraction {current[0]}, {current[1]} folds; the test set stays put)",
                color=INK, x=0.01, ha="left", fontsize=10)
figure.savefig(output_dir / "shifted_grid.png", dpi=130, facecolor=SURFACE, bbox_inches="tight")
print(sorted(path.name for path in output_dir.glob("*.png")))
