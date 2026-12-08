"""Patches on the real data: table_to_grid and PatchDataset, checked and timed.

The real-data companion of reprex_patches.py. Run it line by line with
Shift+Enter (console starts in the repo root), or all at once with:
    pixi run python manual_zone/scratch/verify_batching.py
(as a whole script the plots are skipped unless you add plt.show()).

No model here: this checks that the right numbers reach the CNN, and how long
it takes to cut one epoch of patches.
"""

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rioxarray
import torch
import yaml
from matplotlib.patches import Rectangle
from sklearn.preprocessing import MinMaxScaler

from edf_dnn.data.batching import PatchDataset, batch_loader, table_to_grid, table_to_tensors
from edf_dnn.data.grid import crop_to_grid, open_stack, to_pixel_table
from edf_dnn.data.splits import assign_folds, downsample, hold_out_test

# ---------------------------------------------------------------------------
# 1. Load and split, as in walkthrough_mlp.py: fold 1 validates
# ---------------------------------------------------------------------------
config = yaml.safe_load(open("configs/data_dev.yaml"))   # the development data
target, variables, seed = config["target"], config["variables"], config["random_seed"]
stack = open_stack(f"{config['data_dir']}/{config['historical_raster']}", [target] + variables)
template = rioxarray.open_rasterio(f"{config['data_dir']}/{config['future_raster']}")
historical_data = to_pixel_table(crop_to_grid(stack, template))

pool, test = hold_out_test(historical_data, target, config["test_fraction"], seed)
pool["fold"] = assign_folds(pool, target, config["n_folds"], seed)
training, validation = pool[pool["fold"] != 1], pool[pool["fold"] == 1]
scaler = MinMaxScaler().fit(training[variables])          # training pixels only, as for the MLP
balanced = downsample(training, target, seed)
print(len(historical_data), len(training), len(balanced), len(validation))

# The grid the cell_ids count on: the future grid, like dim(r)[1:2] in terra
grid_shape = (template.rio.height, template.rio.width)
print(grid_shape)

# ---------------------------------------------------------------------------
# 2. The predictor grid: every pixel's scaled values, back in its cell
# ---------------------------------------------------------------------------
# From the WHOLE table (training, validation and test pixels): a training
# pixel's window may show a test pixel's predictors, never its label
grid = table_to_grid(historical_data, variables, scaler, grid_shape)
print(grid.shape)                                         # 25 variables + valid, on the grid
print(round(grid.element_size() * grid.nelement() / 1e6))  # MB in memory

# The valid channel counts the pixels: one 1 per row of the table
valid = grid[-1]
print(int(valid.sum()) == len(historical_data))           # True
print(round(valid.mean().item(), 3))                      # share of the grid with data

# Round trip: read every pixel back out of the grid by cell_id and compare
# with the scaler applied to the table directly (what the MLP gets)
cells = historical_data["cell_id"].to_numpy()
read_back = grid[:-1].reshape(len(variables), -1)[:, cells - 1].T   # (pixels, variables)
expected = torch.tensor(scaler.transform(historical_data[variables]), dtype=torch.float32)
print(torch.equal(read_back, expected))                   # True

# Pixels outside the training range scale outside 0-1, as for the MLP
print(round(read_back.min().item(), 3), round(read_back.max().item(), 3))

# ---------------------------------------------------------------------------
# 3. How many windows reach beyond the study area?
# ---------------------------------------------------------------------------
# The share of valid cells in every 15 x 15 window is the focal mean of the
# valid channel, like terra::focal(valid, w = 15, fun = "mean"), off-grid
# cells counted as 0. Average pooling with stride 1 computes exactly that:
# the same operation a CNN's pooling layer does, here on a single channel.
patch_size = 15
half = patch_size // 2
valid_share = torch.nn.functional.avg_pool2d(valid[None, None], kernel_size=patch_size,
                                             stride=1, padding=half)[0, 0]
print(valid_share.shape)                                  # one value per cell of the grid
window_share = pd.Series(valid_share.numpy().ravel()[cells - 1], index=historical_data.index)
print(round((window_share < 1).mean(), 3))                # share of pixels whose window has a gap
print(window_share.describe().round(3))

# ---------------------------------------------------------------------------
# 4. Three validation pixels and their windows, on the map
# ---------------------------------------------------------------------------
# A burned and an unburned pixel with a full window, and a pixel on the edge
# of the study area with about half its window empty. Empty cells here are
# outside the study area (the reprex's sea and lake were made up). The edge
# pixel is taken at least half a patch from the grid's border, so its empty
# cells are the study area's edge, not the grid padding.
validation_share = window_share.loc[validation.index]
validation_rows, validation_columns = np.divmod(validation["cell_id"].to_numpy() - 1, grid_shape[1])
inside_grid = ((validation_rows >= half) & (validation_rows < grid_shape[0] - half)
               & (validation_columns >= half) & (validation_columns < grid_shape[1] - half))
full = validation[validation_share >= 0.999]
picked = pd.concat([
    full[full[target] == 1].sample(1, random_state=seed),
    full[full[target] == 0].sample(1, random_state=seed),
    validation.loc[[(validation_share[inside_grid] - 0.5).abs().idxmin()]],
])
print(picked[["cell_id", target]].assign(window_share=validation_share.loc[picked.index].round(2)))

# Their grid rows and columns, as in the reprex
picked_rows, picked_columns = np.divmod(picked["cell_id"].to_numpy() - 1, grid_shape[1])

# The map: elevation where there are data, blank elsewhere, with each
# pixel's window drawn as a square
elevation_channel = variables.index("elevation_1km")
plt.figure(figsize=(8, 7))
plt.imshow(np.where(valid.numpy() == 1, grid[elevation_channel].numpy(), np.nan), cmap="terrain")
plt.colorbar(label="elevation_1km (scaled 0-1)")
for row, column, colour in zip(picked_rows, picked_columns, ["red", "blue", "black"]):
    plt.gca().add_patch(Rectangle((column - half - 0.5, row - half - 0.5), patch_size, patch_size,
                                  fill=False, edgecolor=colour, linewidth=2))
plt.title("Validation pixels: burned (red), unburned (blue), study-area edge (black)")

# The windows themselves, cut by PatchDataset: three channels per pixel.
# Missing cells are 0 in every variable; the valid channel says which ones.
dataset = PatchDataset(grid, picked, patch_size, target)
patches, labels, cell_ids = dataset[[0, 1, 2]]
print(patches.shape)                                      # (3 pixels, 26 channels, 15, 15)
shown = {"elevation_1km": elevation_channel,
         "fwi_summer_mean": variables.index("fwi_summer_mean"),
         "valid": len(variables)}
fig, axes = plt.subplots(3, 3, figsize=(9, 9))
for pixel in range(3):
    for panel, (name, channel) in enumerate(shown.items()):
        axes[pixel, panel].imshow(patches[pixel, channel], vmin=0, vmax=1)
        axes[pixel, panel].plot(half, half, "r+")             # the centre: the pixel itself
        axes[pixel, panel].set_title(f"cell {cell_ids[pixel].item()}, burned {int(labels[pixel])}\n{name}",
                                     fontsize=8)
        axes[pixel, panel].axis("off")
plt.tight_layout()

# Each centre is the pixel's own scaled values
print(torch.equal(patches[:, :-1, half, half],
                  torch.tensor(scaler.transform(picked[variables]), dtype=torch.float32)))   # True

# ---------------------------------------------------------------------------
# 5. Every validation pixel: patch centres = the MLP's features
# ---------------------------------------------------------------------------
# In order (no shuffling), so batch after batch lines up with the table
features, mlp_labels, mlp_cell_ids = table_to_tensors(validation, variables, scaler, target).tensors
validation_patches = PatchDataset(grid, validation, patch_size, target)
centres, patch_labels, patch_cell_ids = [], [], []
for patches, labels, cell_ids in batch_loader(validation_patches, batch_size=4096, shuffle=False):
    centres.append(patches[:, :, half, half])               # every channel at the centre
    patch_labels.append(labels)
    patch_cell_ids.append(cell_ids)
centres = torch.cat(centres)                               # like do.call(rbind, ...)
print(len(validation_patches) == len(validation))                 # True: one patch per pixel
print(torch.equal(centres[:, :-1], features))                     # True: same numbers as the MLP
print(bool((centres[:, -1] == 1).all()))                          # True: every centre is valid
print(torch.equal(torch.cat(patch_labels), mlp_labels),
      torch.equal(torch.cat(patch_cell_ids), mlp_cell_ids))       # True True

# ---------------------------------------------------------------------------
# 6. Time one epoch of training batches, no model
# ---------------------------------------------------------------------------
# The cost of cutting patches alone. The CNN's own work comes on top, and
# will be timed in the one-fold walkthrough.
torch.manual_seed(seed)
batch_size = 256

start = time.perf_counter()
for features, labels, cell_ids in batch_loader(table_to_tensors(balanced, variables, scaler, target),
                                               batch_size, shuffle=True):
    pass
print("MLP pixels", round(time.perf_counter() - start, 1), "s")

for size in [9, 15, 25]:
    training_patches = PatchDataset(grid, balanced, size, target)
    start = time.perf_counter()
    for patches, labels, cell_ids in batch_loader(training_patches, batch_size, shuffle=True):
        pass
    print("patch", size, tuple(patches.shape[1:]), round(time.perf_counter() - start, 1), "s")
