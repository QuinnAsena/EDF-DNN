"""Batch size for the patch CNN: 256 or 4096 pixels per batch? Learning curves on the real data.

The MLPs use 4096: on the CPU, small batches made an MLP epoch much slower,
because handing out a batch cost more than the tiny network's arithmetic.
The CNN does about 100 times more arithmetic per pixel, so that overhead
hardly matters: an epoch takes about the same time at 256 as at 4096
(timed before writing this). What differs is the number of weight
updates: 434 per epoch at 256, 28 at 4096. More, smaller steps usually
learn faster per epoch; this script checks it on fold 1.

Both runs start from the same weights (same seed) and use the same
learning rate, so the batch size is the only difference.

Run it line by line with Shift+Enter (console starts in the repo root), or all
at once (about an hour: 30 epochs per batch size) with:
    pixi run python manual_zone/scratch/compare_cnn_batch_size.py
(as a whole script the plot is skipped unless you add plt.show()).
"""

import time

import matplotlib.pyplot as plt
import pandas as pd
import rioxarray
import torch
import yaml
from sklearn.preprocessing import MinMaxScaler

from edf_dnn.data.batching import PatchDataset, batch_loader, table_to_grid
from edf_dnn.data.grid import crop_to_grid, open_stack, to_pixel_table
from edf_dnn.data.splits import assign_folds, downsample, hold_out_test
from edf_dnn.models.cnn import PatchCNN
from edf_dnn.train.loop import choose_device, fit

# ---------------------------------------------------------------------------
# 0. Fold 1, its grid and patches, as in walkthrough_cnn.py
# ---------------------------------------------------------------------------
config = yaml.safe_load(open("configs/data_dev.yaml"))   # the development data
target, variables, seed = config["target"], config["variables"], config["random_seed"]
patch_size, hidden_size, dropout, learning_rate = 15, 128, 0.1, 1e-3
epochs = 30          # no early stopping: patience = epochs, so every curve runs to the end
device = choose_device("auto")

stack = open_stack(f"{config['data_dir']}/{config['historical_raster']}", [target] + variables)
template = rioxarray.open_rasterio(f"{config['data_dir']}/{config['future_raster']}")
historical_data = to_pixel_table(crop_to_grid(stack, template))
grid_shape = (template.rio.height, template.rio.width)

pool, test = hold_out_test(historical_data, target, config["test_fraction"], seed)
pool["fold"] = assign_folds(pool, target, config["n_folds"], seed)
training, validation = pool[pool["fold"] != 1], pool[pool["fold"] == 1]
scaler = MinMaxScaler().fit(training[variables])
balanced = downsample(training, target, seed)

grid = table_to_grid(historical_data, variables, scaler, grid_shape)
training_patches = PatchDataset(grid, balanced, patch_size, target)
validation_patches = PatchDataset(grid, validation, patch_size, target)
# The validation batch size only changes how many patches are predicted at
# once, not the result, so both runs share one validation loader
validation_loader = batch_loader(validation_patches, 4096, shuffle=False)

# ---------------------------------------------------------------------------
# 1. The same training, once per batch size
# ---------------------------------------------------------------------------
histories = []
for batch_size in [256, 4096]:
    torch.manual_seed(seed)                            # same starting weights and dropout for both
    model = PatchCNN(len(variables) + 1, patch_size, hidden_size, dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    training_loader = batch_loader(training_patches, batch_size, shuffle=True)

    start = time.perf_counter()
    history, best_epoch = fit(model, training_loader, validation_loader,
                              torch.nn.BCEWithLogitsLoss(), optimizer, device,
                              max_epochs=epochs, patience=epochs)
    seconds_per_epoch = (time.perf_counter() - start) / len(history)

    history["batch_size"] = batch_size
    history["weight_updates"] = history["epoch"] * len(training_loader)
    history["minutes"] = history["epoch"] * seconds_per_epoch / 60
    histories.append(history)
    print(batch_size, len(training_loader), "updates per epoch,", round(seconds_per_epoch), "s per epoch,",
          "best epoch", best_epoch, "ROC AUC", round(history["validation_roc_auc"].max(), 3))

histories = pd.concat(histories, ignore_index=True)    # like do.call(rbind, ...)

# ---------------------------------------------------------------------------
# 2. The two curves side by side, epoch by epoch
# ---------------------------------------------------------------------------
# One row per epoch, one column per batch size, like tidyr::pivot_wider()
columns = ["training_loss", "validation_log_loss", "validation_roc_auc", "validation_average_precision"]
side_by_side = histories.pivot(index="epoch", columns="batch_size", values=columns)
print(side_by_side.round(3).to_string())

# ---------------------------------------------------------------------------
# 3. Look at it: by epoch (= by minute, as epochs take the same time) and
#    by weight update
# ---------------------------------------------------------------------------
figure, axes = plt.subplots(1, 3, figsize=(15, 4))
for batch_size, history in histories.groupby("batch_size"):
    axes[0].plot(history["epoch"], history["validation_roc_auc"], label=f"batch {batch_size}")
    axes[1].plot(history["epoch"], history["training_loss"], label=f"batch {batch_size}, training")
    axes[1].plot(history["epoch"], history["validation_log_loss"], linestyle="--",
                 label=f"batch {batch_size}, validation")
    axes[2].plot(history["weight_updates"], history["validation_roc_auc"], label=f"batch {batch_size}")
axes[0].set(xlabel="epoch", ylabel="validation ROC AUC")
axes[1].set(xlabel="epoch", ylabel="loss")
axes[2].set(xlabel="weight updates", ylabel="validation ROC AUC", xscale="log")
for axis in axes:
    axis.legend()
plt.tight_layout()

# Tidy up before exit, which avoids rioxarray's harmless shutdown message
del stack, template
import gc
gc.collect()
