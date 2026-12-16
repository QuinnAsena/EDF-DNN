"""Reprex: from a point's x/y to its cell_id, on a made-up grid of 3 x 4 cells, then on the real grid.

Made-up numbers, so everything can be checked by hand. Run it line by line
with Shift+Enter, or all at once (a few seconds) with:
    pixi run python manual_zone/scratch/reprex_cell_ids.py
The figure goes to runs/scratch_read_pixel_table/cell_ids_made_up_grid.png.

The colleague's file has one row per point, with the x/y of a cell centre.
The CNN needs each point's place on the grid, and future files must give
the same cell the same number. So every cell gets a number, its cell_id,
worked out from x/y and the grid fixed in data.yaml. This is
read_pixel_table's job (cell_ids_from_xy in data/grid.py).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

from edf_dnn.data.grid import cell_ids_from_xy

# ---------------------------------------------------------------------------
# 1. A made-up grid: 3 rows x 4 columns of 1.2 km cells
# ---------------------------------------------------------------------------
# What data.yaml's `grid` says about the real one, here for a tiny one: the
# cell size, where the cell centres start, and how many rows and columns
grid = {"cell_size_m": 1200, "x_first_column": 600, "y_top_row": 3000, "n_rows": 3, "n_columns": 4}

# The cell centres: x grows to the east (column by column), y shrinks going
# south (row by row). Row 0 is the top row, as in terra and on any map
columns = np.arange(grid["n_columns"])                 # 0 1 2 3
rows = np.arange(grid["n_rows"])                       # 0 1 2
x_centres = grid["x_first_column"] + columns * grid["cell_size_m"]
y_centres = grid["y_top_row"] - rows * grid["cell_size_m"]
print(x_centres)                                       # [ 600 1800 3000 4200]
print(y_centres)                                       # [3000 1800  600]

# ---------------------------------------------------------------------------
# 2. Numbering the cells: row by row from the top left, like reading a page
# ---------------------------------------------------------------------------
# cell_id = row x n_columns + column + 1. A whole row of 4 cells comes
# before the next row starts, hence row x 4; + 1 so counting starts at 1,
# as terra's cell numbers do
cell_numbers = np.arange(1, grid["n_rows"] * grid["n_columns"] + 1).reshape(grid["n_rows"], grid["n_columns"])
print(cell_numbers)
# [[ 1  2  3  4]
#  [ 5  6  7  8]
#  [ 9 10 11 12]]
# This reshape is how table_to_grid unfolds the cells back into rows and
# columns for the CNN, so the numbering and the grid must agree

# ---------------------------------------------------------------------------
# 3. One point, by hand: x = 3000, y = 1800
# ---------------------------------------------------------------------------
x, y = 3000, 1800
column = (x - grid["x_first_column"]) / grid["cell_size_m"]   # (3000 - 600) / 1200 = 2.0
row = (grid["y_top_row"] - y) / grid["cell_size_m"]           # (3000 - 1800) / 1200 = 1.0
print(column, row)                                     # 2.0 1.0: whole numbers, so x/y is a cell centre
print(int(row) * grid["n_columns"] + int(column) + 1)  # 7
print(cell_ids_from_xy([x], [y], grid))                # [7]: the package gives the same
# Row is counted from the top, so (top row's y - y), not (y - top row's y):
# that way row 0 is the northernmost row

# Several points at once, in any order: each gets its own cell_id
print(cell_ids_from_xy([600, 4200, 600, 1800], [3000, 3000, 600, 1800], grid))   # [ 1  4  9  6]

# ---------------------------------------------------------------------------
# 4. The grid as a picture: cell_id and centre x/y in every cell
# ---------------------------------------------------------------------------
output_dir = Path("runs/scratch_read_pixel_table")
output_dir.mkdir(parents=True, exist_ok=True)
figure, axes = plt.subplots(figsize=(8, 6))
half = grid["cell_size_m"] / 2
for row_number, y_centre in enumerate(y_centres):
    for column_number, x_centre in enumerate(x_centres):
        # The cell's outline, then its number and its centre's x/y
        axes.add_patch(plt.Rectangle((x_centre - half, y_centre - half), grid["cell_size_m"],
                                     grid["cell_size_m"], fill=False))
        axes.text(x_centre, y_centre + 150, str(cell_numbers[row_number, column_number]),
                  ha="center", va="center", fontsize=18)
        axes.text(x_centre, y_centre - 250, f"row {row_number}, column {column_number}\n"
                  f"x {x_centre}, y {y_centre}", ha="center", va="center", fontsize=8)
        axes.plot(x_centre, y_centre, "k.")            # the point: the cell centre
axes.set_xlim(0, 4800)
axes.set_ylim(0, 3600)
axes.set_aspect("equal")
axes.set_xlabel("x (m): east")
axes.set_ylabel("y (m): north")
axes.set_title("cell_id = row x 4 + column + 1, from the top left")
figure.savefig(output_dir / "cell_ids_made_up_grid.png", dpi=120, bbox_inches="tight")

# ---------------------------------------------------------------------------
# 5. What read_pixel_table refuses, and why
# ---------------------------------------------------------------------------
# A point between centres: column 2.08 is no cell. Rounding it would quietly
# put it on cell 7; more likely the grid in data.yaml is the wrong one
try:
    cell_ids_from_xy([3100], [1800], grid)
except ValueError as error:                            # like tryCatch() in R
    print(error)

# A point one column past the east edge: row 1, column 4. Without the check,
# 1 x 4 + 4 + 1 = 9, which is row 2, column 0: the far side of the map
try:
    cell_ids_from_xy([5400], [1800], grid)
except ValueError as error:
    print(error)

# Two points on one cell: on the CNN's grid one would overwrite the other
try:
    cell_ids_from_xy([3000, 3000], [1800, 1800], grid)
except ValueError as error:
    print(error)

# ---------------------------------------------------------------------------
# 6. The real grid: the same rule, bigger numbers
# ---------------------------------------------------------------------------
real_grid = yaml.safe_load(open("configs/data.yaml"))["grid"]
print(real_grid)                                       # 1200 m cells, 2306 rows x 2281 columns
# The first pixel of the real table (verify_read_pixel_table.py, section 1):
# x = -2403707.8015, y = 4329512.7257
x, y = -2403707.8015, 4329512.7257
column = (x - real_grid["x_first_column"]) / real_grid["cell_size_m"]
row = (real_grid["y_top_row"] - y) / real_grid["cell_size_m"]
print(column, row)                                     # 555.0 2.0: the third row, 555 columns in
print(int(row) * real_grid["n_columns"] + int(column) + 1)   # 5118
print(cell_ids_from_xy([x], [y], real_grid))           # [5118]
# The first 5,117 cells have no point (outside the domain, or under 20%
# forest), so the first pixel in cell order is cell 5118. cell_id counts
# every cell of the rectangle, with data or not, so a cell keeps its number
# whatever is removed around it
