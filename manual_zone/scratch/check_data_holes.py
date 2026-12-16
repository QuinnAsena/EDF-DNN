"""The real data's straight-edged holes, up close, next to a lake for comparison.

The map of cells with data (verify_read_pixel_table.py, section 6) shows
lakes and other non-forest areas as gaps with ragged edges, following the
shore. Some gaps have straight edges instead. Shown here on elevation, the
landscape runs straight through them, so they are not a landscape feature:
a tile or scene missing in one of the colleague's source layers, and the
rows with missing values then dropped. In the update of 2026-12-10 the
square is filled; two tilted rectangles remain (no tcc data there, the
colleague says), and a straight-edged notch at the domain's north-east
edge, open to the outside (TODO, "Real data").

Run it line by line with Shift+Enter, or all at once (about 15 seconds) with:
    pixi run python manual_zone/scratch/check_data_holes.py
The figure goes to runs/scratch_read_pixel_table/holes.png.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from edf_dnn.data.grid import read_pixel_table
from edf_dnn.data.source import historical_table_path, load_data_config

data = load_data_config()                     # configs/data.yaml
grid = data["grid"]
n_rows, n_columns = grid["n_rows"], grid["n_columns"]

# ---------------------------------------------------------------------------
# 1. Elevation on the grid, NaN where there is no point
# ---------------------------------------------------------------------------
# Only the columns needed: x/y (for cell_id), the target and Elevation
# historical_table_path: the copy in data/, once checked against the source
historical_data = read_pixel_table(historical_table_path(data), grid, data["target"], ["Elevation"])
# cell_id - 1 is each pixel's position in the grid flattened row by row, so
# writing the values there and reshaping puts them on the map (the same as
# table_to_grid, without the scaling)
elevation = np.full(n_rows * n_columns, np.nan, dtype=np.float32)
elevation[historical_data["cell_id"] - 1] = historical_data["Elevation"]
elevation = elevation.reshape(n_rows, n_columns)
has_data = ~np.isnan(elevation)

# ---------------------------------------------------------------------------
# 2. Each hole: its connected patch of empty cells
# ---------------------------------------------------------------------------
# ndimage.label numbers every connected patch of empty cells, like
# terra::patches(): the sea outside the domain is one huge patch, each lake
# its own. A hole is the patch that holds a cell from its middle
empty_patches, _ = ndimage.label(~has_data)
inside_each_hole = {"upper tilted": (1110, 1270), "lower tilted": (1470, 1570)}
for name, (row, column) in inside_each_hole.items():
    hole = empty_patches == empty_patches[row, column]
    hole_rows, hole_columns = np.nonzero(hole)
    print(f"{name}: {hole.sum():,} cells ({hole.sum() * 1.44:,.0f} km2), rows {hole_rows.min()}-"
          f"{hole_rows.max()}, columns {hole_columns.min()}-{hole_columns.max()}")
# upper tilted: 61,553 cells; lower tilted: 54,159. Each count includes
# the empty cells that touch the hole's edge: the file keeps only cells
# with forest >= 20%, so the non-forest cells around a hole are empty too
# and join its patch (the upper one runs into the lakes and open ground
# east of it). So the counts are well above the rectangles themselves.
# (The square's middle, row 570 and column 1000, now has data: filled)

# ---------------------------------------------------------------------------
# 3. Up close: the two holes, the filled square and a lake, on elevation
# ---------------------------------------------------------------------------
# Windows of rows and columns around each, and Great Slave Lake for its
# ragged shoreline. White = no point in the file
windows = {
    "square (rows 494-643, columns 925-1074): filled": (slice(430, 710), slice(860, 1140)),
    "upper tilted rectangle": (slice(960, 1280), slice(1140, 1420)),
    "lower tilted rectangle": (slice(1310, 1640), slice(1440, 1700)),
    "for comparison: lakes, ragged edges": (slice(1380, 1660), slice(1700, 1980)),
}
output_dir = Path("runs/scratch_read_pixel_table")
output_dir.mkdir(parents=True, exist_ok=True)
figure, axes_grid = plt.subplots(2, 2, figsize=(11, 11))
for axes, (title, (rows, columns)) in zip(axes_grid.ravel(), windows.items()):
    # extent labels the axes with the grid's row and column numbers
    axes.imshow(elevation[rows, columns], cmap="terrain", interpolation="nearest",
                extent=(columns.start, columns.stop, rows.stop, rows.start))
    axes.set_title(title)
    axes.set_xlabel("column")
    axes.set_ylabel("row")
figure.suptitle("Elevation; white = no point in the file")
figure.savefig(output_dir / "holes.png", dpi=110, bbox_inches="tight")
