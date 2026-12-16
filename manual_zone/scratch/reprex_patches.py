"""Reprex: cutting a CNN patch around a pixel, by hand.

A made-up 5 x 6 grid with one variable, built so every cell can be checked by
eye: elevation = 10 x cell_id. Run it line by line with Shift+Enter, or all
at once with:  pixi run python manual_zone/scratch/reprex_patches.py

How this differs from the geocomp course (EuroSAT, SAT-6): there the image
chips came ready-cut, one label per chip. Here we cut the chips ourselves,
one window around every labelled pixel, and the label belongs to the centre
pixel only. Each pixel is still one sample, as for the MLP; the patch just
adds its surroundings.

The same idea in R: terra::focalValues(r, w = 3) gives every cell's 3 x 3
window as a row of a matrix.
"""

import numpy as np
import pandas as pd
import torch

# ---------------------------------------------------------------------------
# 1. A pixel table, as read_pixel_table would give it
# ---------------------------------------------------------------------------
# The grid, in terra's cell order (row by row from the top-left, from 1):
#    1  2  3  4  5  6
#    7  8  9 10 11 12
#   13 14 15 16 17 18
#   19 20 21 22 23 24
#   25 26 27 28 29 30
# Cells 6 and 12 are sea (no data), cell 15 is a lake: they are not in the table
n_rows, n_columns = 5, 6
missing_cells = [6, 12, 15]
table = pd.DataFrame({"cell_id": [cell for cell in range(1, 31) if cell not in missing_cells]})
table["elevation"] = table["cell_id"] * 10.0
table["burned01"] = (table["cell_id"] % 3 == 0).astype(float)
print(table.head())
print(len(table))                        # 27 labelled pixels

# ---------------------------------------------------------------------------
# 2. Back onto the grid by cell_id
# ---------------------------------------------------------------------------
# cell_id - 1 is the position in the flattened grid, like r[cells] <- values
# in terra. Cells not in the table stay NaN. (In the real pipeline the
# variables are scaled to 0-1 first; here they stay raw so you can read them.)
elevation_grid = np.full(n_rows * n_columns, np.nan)
elevation_grid[table["cell_id"] - 1] = table["elevation"]
elevation_grid = elevation_grid.reshape(n_rows, n_columns)
print(elevation_grid)                    # NaN at cells 6, 12 (top right) and 15 (middle)

# ---------------------------------------------------------------------------
# 3. Missing cells: fill with 0, and say where data exist in a second channel
# ---------------------------------------------------------------------------
# A network can't take NaN. After 0-1 scaling, 0 also means "this variable's
# lowest value", so a 0 alone can't tell "lowest elevation" from "sea". The
# valid channel (1 = data, 0 = none) tells the network which is which.
valid_grid = (~np.isnan(elevation_grid)).astype(float)
filled_grid = np.nan_to_num(elevation_grid, nan=0.0)
# Channels first, then rows, then columns: (channels, height, width), the
# layout PyTorch's convolutions expect, like the course's (C, H, W) images
stack = np.stack([filled_grid, valid_grid])
print(stack.shape)                       # (2, 5, 6): 2 channels on the 5 x 6 grid

# ---------------------------------------------------------------------------
# 4. Pad the grid, so pixels on the edge get a full window too
# ---------------------------------------------------------------------------
# A 3 x 3 patch reaches 1 cell beyond its centre on each side ("half" = 1).
# Add that many rows and columns of 0 (and valid = 0) around the grid, like
# terra::extend(r, 1, fill = 0). The patch size must be odd so the pixel
# sits exactly in the middle.
# (This pads the GRID before cutting. Convolution layers have their own
# "padding" setting; that comes with the CNN itself.)
patch_size = 3
half = patch_size // 2                   # // is integer division, like %/% in R
padded_stack = np.pad(stack, ((0, 0), (half, half), (half, half)))   # no padding on the channel axis
print(padded_stack.shape)                # (2, 7, 8): one extra row/column on every side
print(padded_stack[0])                   # elevation, with a frame of zeros

# ---------------------------------------------------------------------------
# 5. Cut the patch for an interior pixel: cell 22
# ---------------------------------------------------------------------------
# Its row and column on the original grid, both counted from 0:
# divmod gives (cell_id - 1) %/% n_columns and (cell_id - 1) %% n_columns at once
row, column = divmod(22 - 1, n_columns)
print(row, column)                       # (3, 3): 4th row, 4th column
# Padding shifted everything down and right by `half`, so the centre sits at
# (row + half, column + half), and the window from (row + half) - half = row
# to row + patch_size - 1. In Python, row:row + patch_size stops one short of
# the end, so it covers exactly patch_size rows.
patch = padded_stack[:, row:row + patch_size, column:column + patch_size]
print(patch[0])                          # elevation: cells 15-17, 21-23, 27-29; the lake (15) is 0
print(patch[1])                          # valid: 0 for the lake, 1 elsewhere
print(patch[0, half, half])              # 220.0: the centre is cell 22 itself

# ---------------------------------------------------------------------------
# 6. Pixels on the edge and on the coast
# ---------------------------------------------------------------------------
def cut_patch(padded_stack, cell_id, n_columns, patch_size):
    """The (channels, patch_size, patch_size) window centred on one cell."""
    row, column = divmod(cell_id - 1, n_columns)
    return padded_stack[:, row:row + patch_size, column:column + patch_size]


print(cut_patch(padded_stack, 1, n_columns, patch_size)[0])   # corner: top row and left column are padding
print(cut_patch(padded_stack, 5, n_columns, patch_size)[1])   # coast: the sea cells 6 and 12 are not valid

# Every labelled pixel: the centre of its patch is its own value
centres = [cut_patch(padded_stack, cell, n_columns, patch_size)[0, half, half]
           for cell in table["cell_id"]]
print(np.array_equal(centres, table["elevation"]))            # True

# ---------------------------------------------------------------------------
# 7. A mini-batch of patches: the shape the CNN will get
# ---------------------------------------------------------------------------
batch_cells = [1, 9, 22]                 # a corner, a burned pixel, the interior pixel
batch = torch.from_numpy(np.stack([cut_patch(padded_stack, cell, n_columns, patch_size)
                                   for cell in batch_cells]))
print(batch.shape)    # torch.Size([3, 2, 3, 3]): (batch, channels, height, width)
# The labels go with the centre pixels, as for the MLP
print(table.set_index("cell_id").loc[batch_cells, "burned01"].tolist())   # [0.0, 1.0, 0.0]

# ---------------------------------------------------------------------------
# 8. Neighbouring patches overlap
# ---------------------------------------------------------------------------
# Cell 23's window is cell 22's shifted one column right: they share 6 of 9
# cells. For a 15 x 15 patch, side-by-side neighbours share 14 of 15 columns
# (93%), which is why random folds flatter a CNN even more than an MLP.
patch_22 = cut_patch(padded_stack, 22, n_columns, patch_size)[0]
patch_23 = cut_patch(padded_stack, 23, n_columns, patch_size)[0]
print(np.array_equal(patch_22[:, 1:], patch_23[:, :-1]))      # True: the shared 3 x 2 block
for size in [3, 15]:
    print(size, round((size - 1) / size, 2))                  # share of the window two neighbours have in common
