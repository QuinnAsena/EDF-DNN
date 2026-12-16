"""Does read_pixel_table put the real data's points on the right cells? Checks on data/model_ds_2010_2024.csv.

1. Read it as run.py does
2. One pixel per row of the file, each on its own cell of the grid
3. x/y round trip: each cell_id's centre is its point's own x/y
4. Values stayed with their cell: the file's own rows, matched by PointID
5. Aspect: flat cells at the middle of the circle, the rest on it
6. On the grid: table_to_grid's valid channel, as a map

Run it line by line with Shift+Enter (console starts in the repo root), or all
at once (about 30 seconds; up to 9 GB of memory, for the extra reads of the file) with:
    pixi run python manual_zone/scratch/verify_read_pixel_table.py
The map goes to runs/scratch_read_pixel_table/valid_cells.png.
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from edf_dnn.data.batching import table_to_grid
from edf_dnn.data.source import historical_table_path, load_data_config
from edf_dnn.train.run import load_pixel_table

data = load_data_config()                          # configs/data.yaml, the real data
grid = data["grid"]
table_path = historical_table_path(data)            # the copy in data/, once checked against the source

# ---------------------------------------------------------------------------
# 1. Read it as run.py does
# ---------------------------------------------------------------------------
started = time.perf_counter()
historical_data = load_pixel_table(data)             # the function run.py calls, with data.yaml
print(f"{time.perf_counter() - started:.0f} s")       # about 20 s
print(historical_data.shape)                          # (1311645, 97): cell_id, x, y, 3 carried along, target, 90 variables
print(historical_data.iloc[:3, :9])                   # the first pixels, in cell order
print(historical_data.dtypes.value_counts())          # float32: target and predictors; float64: x, y, prop_burned
print(f"{historical_data.memory_usage(deep=True).sum() / 1e9:.2f} GB")   # about 0.6 GB

# ---------------------------------------------------------------------------
# 2. One pixel per row of the file, each on its own cell
# ---------------------------------------------------------------------------
# Rows in the file: read one small column only, to count them
file_rows = len(pd.read_csv(table_path, engine="pyarrow", usecols=["PointID"]))
print(file_rows, len(historical_data))                # 1311645 1311645: no row lost or added
print(historical_data["cell_id"].is_unique)           # True (read_pixel_table refuses otherwise)
print(historical_data["cell_id"].is_monotonic_increasing)   # True: in cell order
# Every cell_id fits the grid: 1 to rows x columns
print(historical_data["cell_id"].min(), historical_data["cell_id"].max(), grid["n_rows"] * grid["n_columns"])
print(f"{len(historical_data) / (grid['n_rows'] * grid['n_columns']):.3f}")   # 0.249: the grid's share with data

# ---------------------------------------------------------------------------
# 3. x/y round trip: from cell_id back to the cell centre
# ---------------------------------------------------------------------------
# The other direction from read_pixel_table, like terra::xyFromCell():
# // is whole-number division and % the remainder (%/% and %% in R)
position = historical_data["cell_id"] - 1             # counted from 0
row, column = position // grid["n_columns"], position % grid["n_columns"]
x_centre = grid["x_first_column"] + column * grid["cell_size_m"]
y_centre = grid["y_top_row"] - row * grid["cell_size_m"]
print((x_centre - historical_data["x"]).abs().max(), (y_centre - historical_data["y"]).abs().max())   # 0.0 0.0 (or ~1e-9)

# ---------------------------------------------------------------------------
# 4. Values stayed with their cell
# ---------------------------------------------------------------------------
# The rows were reordered by cell_id; if values had come apart from their
# x/y, these would disagree. PointID is the colleague's own number per point
raw = pd.read_csv(table_path, engine="pyarrow", usecols=["PointID", "x", "y", "Elevation", "burned01", "NA_L3NAME"])
matched = historical_data.merge(raw, on="PointID", suffixes=("", "_file"))   # like dplyr::inner_join()
print(len(matched) == len(historical_data))           # True: every PointID found once
for name in ["x", "y", "Elevation", "burned01", "NA_L3NAME"]:
    # float32 in the table, as read from the file in the file; equal once both are float32
    ours, theirs = matched[name], matched[f"{name}_file"]
    if name in ["Elevation", "burned01"]:
        theirs = theirs.astype("float32")
    print(name, (ours == theirs).all())               # True for each

# ---------------------------------------------------------------------------
# 5. Aspect: flat cells at the middle of the circle, the rest on it
# ---------------------------------------------------------------------------
aspect = pd.read_csv(table_path, engine="pyarrow", usecols=["PointID", "Aspect", "Slope"])
with_aspect = historical_data[["PointID", "aspect_east", "aspect_north"]].merge(aspect, on="PointID")
flat = (with_aspect["Aspect"] == 90) & (with_aspect["Slope"] == 0)
print(flat.sum())                                     # 13101: terra's flat code
print(((with_aspect.loc[flat, "aspect_east"] == 0) & (with_aspect.loc[flat, "aspect_north"] == 0)).all())   # True
# Every other cell is on the circle: east^2 + north^2 = 1 (sin^2 + cos^2)
radius = np.sqrt(with_aspect["aspect_east"] ** 2 + with_aspect["aspect_north"] ** 2)
print(radius[~flat].min(), radius[~flat].max())      # both 1, to float32 precision (~1e-7)
# One sloping cell per main direction: north (0, 1), east (1, 0), south (0, -1),
# west (-1, 0); 1e-16 is floating-point for 0
sloping = with_aspect[with_aspect["Slope"] > 0].drop_duplicates("Aspect").set_index("Aspect")
print(sloping.loc[[0, 90, 180, 270], ["Slope", "aspect_east", "aspect_north"]])
# Slope 0 at another aspect keeps its direction (590,000 cells: slopes under half a degree)
print(with_aspect[(with_aspect["Slope"] == 0) & (with_aspect["Aspect"] == 180)].head(2))

# ---------------------------------------------------------------------------
# 6. On the grid: where table_to_grid puts the pixels
# ---------------------------------------------------------------------------
# One variable is enough to place the valid channel (all 90 would take 1.9 GB)
scaler = MinMaxScaler().fit(historical_data[["Elevation"]])
on_grid = table_to_grid(historical_data, ["Elevation"], scaler, (grid["n_rows"], grid["n_columns"]))
valid = on_grid[-1].numpy()
print(valid.shape, int(valid.sum()))                  # (2306, 2281) 1311645

# As a map: should look like the ABoVE domain the right way up, Alaska at the
# top left. Upside down or mirrored would mean the row or column rule is wrong
output_dir = Path("runs/scratch_read_pixel_table")
output_dir.mkdir(parents=True, exist_ok=True)
figure, axes = plt.subplots(figsize=(8, 8))
axes.imshow(valid, cmap="Greys", interpolation="nearest")   # row 0 at the top, like plot() of a SpatRaster
axes.set_title(f"Cells with data: {int(valid.sum()):,} of {valid.size:,}")
figure.savefig(output_dir / "valid_cells.png", dpi=150, bbox_inches="tight")
