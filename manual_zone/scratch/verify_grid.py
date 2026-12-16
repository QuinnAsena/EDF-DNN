"""Interactive walkthrough of edf_dnn.data.grid (cell_ids_from_xy, aspect_components, read_pixel_table) on the real data.

Steps through the inside of each function, then calls the function itself
and compares. The checks of read_pixel_table's result on the whole file (one
pixel per row, the x/y round trip, values matched by PointID, the map) are in
verify_read_pixel_table.py.

Run it line by line with Shift+Enter (console starts in the repo root), or all
at once with:  pixi run python manual_zone/scratch/verify_grid.py
"""

import numpy as np
import pandas as pd

from edf_dnn.data.grid import FLAT_ASPECT, aspect_components, cell_ids_from_xy, read_pixel_table
from edf_dnn.data.source import historical_table_path, load_data_config

# ---------------------------------------------------------------------------
# 1. The functions' arguments, from data.yaml
# ---------------------------------------------------------------------------
data = load_data_config()                    # configs/data.yaml, as a dictionary
grid = data["grid"]
print(grid)                                  # cell size, first cell centre, rows and columns
table_path = historical_table_path(data)     # the copy in data/, checked against the source first
points = pd.read_csv(table_path, engine="pyarrow", usecols=["PointID", "x", "y", "Aspect", "Slope"])
print(points.head())                         # one row per point, at a cell centre

# ---------------------------------------------------------------------------
# 2. Step through the inside of cell_ids_from_xy, one line at a time
# ---------------------------------------------------------------------------
x, y = points["x"].to_numpy(), points["y"].to_numpy()
cell_size = grid["cell_size_m"]
# How many cells right of the first column and below the top row
# (rows count downwards, so the top row's y minus the point's y)
column = (x - grid["x_first_column"]) / cell_size
row = (grid["y_top_row"] - y) / cell_size
print(column[:5], row[:5])                   # whole numbers, up to rounding error

# On a cell centre, each is a whole number of cells: the largest distance
# from one should be tiny (rounding error, far below the 1e-6 tolerance)
print(np.abs(column - np.round(column)).max(), np.abs(row - np.round(row)).max())
column, row = np.round(column).astype(np.int64), np.round(row).astype(np.int64)

# Inside the grid: rows 0 to n_rows - 1, columns 0 to n_columns - 1
print(row.min(), row.max(), grid["n_rows"])
print(column.min(), column.max(), grid["n_columns"])

# cell_id counted row by row from 1 at the top left, like terra::cellFromRowCol()
cell_ids = row * grid["n_columns"] + column + 1
print(cell_ids[:5])
print(len(np.unique(cell_ids)) == len(cell_ids))   # True: one point per cell

# Now call the real function and compare
print(np.array_equal(cell_ids_from_xy(x, y, grid), cell_ids))   # True

# Control: points shifted by half a cell sit between centres, and are refused
try:
    cell_ids_from_xy(x + cell_size / 2, y, grid)
except ValueError as error:                  # like tryCatch() in R
    print("refused:", error)

# ---------------------------------------------------------------------------
# 3. Step through the inside of aspect_components
# ---------------------------------------------------------------------------
aspect_degrees = points["Aspect"].to_numpy(dtype=float)
slope = points["Slope"].to_numpy(dtype=float)
radians = np.deg2rad(aspect_degrees)         # numpy's sin and cos work in radians, like R's
flat = (aspect_degrees == FLAT_ASPECT) & (slope == 0)   # terra's code for "faces no direction"
print(flat.sum())                            # flat cells: both components will be 0
east = np.where(flat, 0.0, np.sin(radians))  # np.where(test, yes, no), like ifelse() in R
north = np.where(flat, 0.0, np.cos(radians))

# One sloping cell per main direction, and one flat cell: north (0, 1),
# east (1, 0), south (0, -1), west (-1, 0), flat (0, 0); 1e-16 is 0
examples = pd.DataFrame({"Aspect": aspect_degrees, "Slope": slope, "east": east, "north": north})
sloping = examples[examples["Slope"] > 0].drop_duplicates("Aspect").set_index("Aspect")
print(sloping.loc[[0, 90, 180, 270]].round(3))
print(examples[flat].head(1).round(3))

# Now call the real function and compare
function_east, function_north = aspect_components(points["Aspect"], points["Slope"])
print(np.array_equal(function_east, east), np.array_equal(function_north, north))   # True True

# ---------------------------------------------------------------------------
# 4. Step through the inside of read_pixel_table, with a few variables
# ---------------------------------------------------------------------------
# A short list keeps it quick; run.py's load_pixel_table passes all of data.yaml's
target, carry_along = data["target"], data["carry_along"]
variables = ["tcc_mean", "fwi_summer_mean", "aspect_east", "aspect_north", "Slope"]

# Every name once: a name listed twice would be refused
listed = ["x", "y", *carry_along, target, *variables]
print(sorted({name for name in listed if listed.count(name) > 1}))   # []: none twice

# The columns to read: Aspect's components are made from Aspect and Slope
from_file = [name for name in listed if name not in ["aspect_east", "aspect_north"]]
from_file += [name for name in ["Aspect", "Slope"] if name not in from_file]
print(from_file)                             # Slope read once, Aspect added

# All there? nrows=0 reads the header line only
in_file = pd.read_csv(table_path, nrows=0).columns
print([name for name in from_file if name not in in_file])   # []: nothing missing

# Read only those columns, predictors and target as float32
as_float32 = {name: "float32" for name in [target, *variables] if name in from_file}
table = pd.read_csv(table_path, engine="pyarrow", usecols=from_file, dtype=as_float32)
print(table.isna().sum().sum())              # 0: no missing values (they would be refused)

# The new columns: cell_id from x/y, Aspect's components
east, north = aspect_components(table["Aspect"], table["Slope"])
new_columns = {"cell_id": cell_ids_from_xy(table["x"], table["y"], grid),
               "aspect_east": east.astype("float32"), "aspect_north": north.astype("float32")}
table = pd.concat([table, pd.DataFrame(new_columns, index=table.index)], axis=1)   # like cbind()

# Listed columns only (Aspect goes), in cell order, row labels 0, 1, 2...
by_hand = table[["cell_id", *listed]].sort_values("cell_id").reset_index(drop=True)
print(by_hand.head())

# Now call the real function and compare
historical_data = read_pixel_table(table_path, grid, target, variables, carry_along)
print(historical_data.equals(by_hand))       # True
print(historical_data.dtypes)                # float32: target and predictors; float64: x, y
