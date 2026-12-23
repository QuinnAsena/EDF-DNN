"""Reprex: tiles for a U-Net, by hand: cutting them, the loss mask, and stitching predictions back.

A made-up 12 x 16 grid with one variable, two blocks side by side: the left
block (columns 0-7) trains, the right one (columns 8-15) validates. Tiles of
8 x 8 cells, cut every 4 cells (half a tile). Run it line by line with
Shift+Enter, or all at once with:
    pixi run python manual_zone/scratch/reprex_unet_tiles.py

What changes from the CNN's patches (reprex_patches.py): a patch is cut
around one pixel and carries one label, its centre's. A tile carries a label
for every cell, and the U-Net predicts every cell at once. Two questions are
new: which cells' labels may count in the loss (the mask, section 4), and
which tile each cell's prediction is taken from (stitching, section 6).

In R: terra::makeTiles() cuts a raster into tiles; terra::mosaic() puts
them back together.

U-Net plan: NOTES 2026-12-22, decisions D3 (folds and the loss mask) and D5
(prediction and stitching).
"""

import numpy as np
import pandas as pd
import torch
from torch.nn import functional

np.set_printoptions(linewidth=150)

# ---------------------------------------------------------------------------
# 1. A made-up grid: one variable, labels, two blocks
# ---------------------------------------------------------------------------
# Rows and columns from 0 here (numpy's way); cell_id = row x 16 + column + 1,
# as in data.yaml (terra's cell order)
n_rows, n_columns = 12, 16
cell_id = np.arange(n_rows * n_columns).reshape(n_rows, n_columns) + 1
elevation = cell_id * 10.0                     # every cell readable by eye
has_data = np.ones((n_rows, n_columns), bool)
has_data[5:7, 3:5] = False                     # a lake in the training block
has_data[0:3, 13:16] = False                   # sea in the top right corner
burned = np.zeros((n_rows, n_columns))
burned[2:5, 1:4] = 1                           # a fire in the training block
burned[8:11, 9:13] = 1                         # a fire in the validation block
burned[~has_data] = 0
# The block of every cell: training (left) or validation (right)
validating = np.zeros((n_rows, n_columns), bool)
validating[:, 8:] = True
print(has_data.astype(int))                    # 0 = no data: the lake and the sea
print(burned.astype(int))                      # the two fires

# The training pixels (cells with data in the training block) and the validation pixels
training_cells = has_data & ~validating
validation_cells = has_data & validating
print(training_cells.sum(), validation_cells.sum())   # 92 and 87

# ---------------------------------------------------------------------------
# 2. The input grid: the variable (0 where no data) and the valid channel
# ---------------------------------------------------------------------------
# As table_to_grid makes it for the CNN: channels first, no-data cells 0, and
# a second channel saying where data are. Every cell's predictors are on it,
# validation cells' too: predictors are known everywhere (also in the future).
# Labels are not: they never go into the input
scaled = np.where(has_data, (elevation - elevation[has_data].min())
                  / (elevation[has_data].max() - elevation[has_data].min()), 0)
grid = torch.tensor(np.stack([scaled, has_data.astype(float)]), dtype=torch.float32)
print(grid.shape)                              # (2 channels, 12 rows, 16 columns)

# ---------------------------------------------------------------------------
# 3. Tile positions: every 4 cells, on a grid padded by a quarter tile
# ---------------------------------------------------------------------------
# Tiles of 8 cells, one every 4 (half a tile), so neighbouring tiles overlap
# by half. Each tile's central 4 x 4 is the part used at prediction
# (section 6): there every cell sees at least 2 cells on every side. For the
# central parts to cover the grid's edges too, the grid is padded with empty
# cells (0 in every channel, so valid = 0: "no data") by a quarter tile on
# the top and left, and as much as needed on the bottom and right
tile, step = 8, 4
pad = tile // 4                                                    # 2 cells
n_tile_rows, n_tile_columns = -(-n_rows // step), -(-n_columns // step)   # ceiling division: 3 x 4
padded_rows, padded_columns = (n_tile_rows - 1) * step + tile, (n_tile_columns - 1) * step + tile
# F.pad's order: (left, right, top, bottom); like terra::extend() in R
padding = (pad, padded_columns - pad - n_columns, pad, padded_rows - pad - n_rows)
padded_grid = functional.pad(grid, padding)
print(padded_grid.shape)                       # (2, 16, 20)
positions = [(row * step, column * step) for row in range(n_tile_rows) for column in range(n_tile_columns)]
print(len(positions), positions[:5])           # 12 tiles; top-left corners in the padded grid


def cut(raster, top, left):
    """One tile: every channel of the raster, tile x tile cells from (top, left)."""
    return raster[..., top:top + tile, left:left + tile]


# The tile at padded (4, 4) covers the original rows 2-9 and columns 2-9
print(cut(padded_grid, 4, 4)[1].int())         # its valid channel: the lake shows as 0s

# ---------------------------------------------------------------------------
# 4. The labels and the loss mask of a tile
# ---------------------------------------------------------------------------
# Every cell of a tile has a label, but only the training pixels' may count
# in the loss: not the validation pixels' (that would be training on them),
# not cells without data (no label). The mask is 1 where a label counts.
# Labels never enter the network as input, so the loss is the only way a
# validation label could reach the weights: the mask closes it
labels = functional.pad(torch.tensor(burned, dtype=torch.float32), padding)
loss_mask = functional.pad(torch.tensor(training_cells, dtype=torch.float32), padding)
# A tile across the block edge: padded columns 8-15 = original columns 6-13
straddling = (4, 8)
print(cut(labels, *straddling).int())          # labels on both sides of the edge
print(cut(loss_mask, *straddling).int())       # only the 2 training columns count
# Which tiles hold any training pixel (the ones worth training on)
training_tiles = [position for position in positions if cut(loss_mask, *position).sum() > 0]
print(len(training_tiles), "of", len(positions))   # 9 of 12: the 3 right-most tiles hold no training pixel

# ---------------------------------------------------------------------------
# 5. The masked loss, on made-up logits
# ---------------------------------------------------------------------------
# The loss of every cell (reduction="none" keeps one per cell), times the
# mask, averaged over the cells that count. Like weighted.mean(loss, mask) in R
torch.manual_seed(1984)
logits = torch.randn(tile, tile)               # a made-up network output for the straddling tile
tile_labels, tile_mask = cut(labels, *straddling), cut(loss_mask, *straddling)


def masked_loss(logits, labels, mask):
    per_cell = functional.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    return (per_cell * mask).sum() / mask.sum()


print(masked_loss(logits, tile_labels, tile_mask))
# The same as the ordinary loss over the counted cells only
counted = tile_mask.bool()
print(functional.binary_cross_entropy_with_logits(logits[counted], tile_labels[counted]))
# A validation cell's label changes nothing: flip all of them
flipped = torch.where(counted, tile_labels, 1 - tile_labels)
print(masked_loss(logits, flipped, tile_mask) == masked_loss(logits, tile_labels, tile_mask))   # True

# ---------------------------------------------------------------------------
# 6. Stitching: every cell from the tile where it sits most centrally
# ---------------------------------------------------------------------------
# At prediction every tile goes through the network, and each cell keeps the
# prediction from the tile whose central 4 x 4 it falls in. Cells at a tile's
# edge see less of their surroundings (one side is beyond the tile), so their
# predictions are left to the neighbouring tile. A stand-in "network" that
# answers with the tile's number shows which tile each cell came from
stitched = torch.full((n_tile_rows * step, n_tile_columns * step), float("nan"))
for number, (top, left) in enumerate(positions):
    prediction = torch.full((tile, tile), float(number))           # the stand-in's answer for the whole tile
    # The tile's central part, padded rows top + pad ... = original rows top ...
    stitched[top:top + step, left:left + step] = prediction[pad:pad + step, pad:pad + step]
stitched = stitched[:n_rows, :n_columns]       # drop the padding's part
print(stitched.int())                          # 12 squares of 4 x 4: each cell taken from one tile
print(torch.isnan(stitched).any())             # False: every cell covered exactly once

# A stand-in that answers with the input variable itself: stitching must give
# back the variable's grid exactly (the round trip)
stitched = torch.full((n_tile_rows * step, n_tile_columns * step), float("nan"))
for top, left in positions:
    prediction = cut(padded_grid, top, left)[0]
    stitched[top:top + step, left:left + step] = prediction[pad:pad + step, pad:pad + step]
print(torch.equal(stitched[:n_rows, :n_columns], grid[0]))   # True

# ---------------------------------------------------------------------------
# 7. Back to one row per pixel: scored like every other model
# ---------------------------------------------------------------------------
# Pick the validation pixels out of the stitched map by cell_id: the same
# table (cell_id, label, probability) predict_probabilities gives for the
# MLP and the CNN, so the metrics, the halves and early stopping don't change
predictions = pd.DataFrame({"cell_id": cell_id[validation_cells], "label": burned[validation_cells],
                            "probability": stitched[:n_rows, :n_columns].numpy()[validation_cells]})
print(predictions.head())
print(len(predictions))                        # 87: every validation pixel once
