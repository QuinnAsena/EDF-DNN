"""The whole patch-CNN pipeline by hand, top to bottom: one fold, a few epochs, timed.

The CNN twin of walkthrough_mlp.py: sections 0-3 and 6-8 are the same lines;
section 4 cuts patches instead of handing out pixel rows, and section 5
builds a PatchCNN instead of an MLP. run.py will wrap these lines in its
loops once the CNN is wired in (TODO phase 4, last step).

Run it line by line with Shift+Enter (console starts in the repo root), or all
at once (about 5 minutes) with:  pixi run python manual_zone/scratch/walkthrough_cnn.py
(as a whole script the plots are skipped unless you add plt.show()).

Only 5 epochs: enough to see every step work and to time an epoch, far too
few for real results. Section 9 turns the timing into what a full grid
search would cost on the laptop.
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
from edf_dnn.train.loop import choose_device, fit, predict_probabilities
from edf_dnn.train.metrics import compute_metrics

# ---------------------------------------------------------------------------
# 0. Settings: in run.py these will come from configs/data.yaml and cnn_patch.yaml
#    (here the development data's copy, configs/data_dev.yaml)
# ---------------------------------------------------------------------------
config = yaml.safe_load(open("configs/data_dev.yaml"))   # the development data
target, variables, seed = config["target"], config["variables"], config["random_seed"]
patch_size = 15                                        # 15 x 15 km window around each pixel
hidden_size, dropout, learning_rate = 128, 0.1, 1e-3   # the dense head of NOTES 2026-12-03
batch_size, max_epochs, patience = 256, 5, 30          # 5 epochs: a quick look only
device = choose_device("auto")
print(device)                                          # cpu on the laptop

# ---------------------------------------------------------------------------
# 1. Load: raster -> crop to the future grid -> one row per pixel (as for the MLP)
# ---------------------------------------------------------------------------
stack = open_stack(f"{config['data_dir']}/{config['historical_raster']}", [target] + variables)
template = rioxarray.open_rasterio(f"{config['data_dir']}/{config['future_raster']}")
historical_data = to_pixel_table(crop_to_grid(stack, template))
print(historical_data.shape)                           # (563475, 29)

# The grid the cell_ids count on: the future grid, like dim(r)[1:2] in terra
grid_shape = (template.rio.height, template.rio.width)
print(grid_shape)                                      # (1081, 1329)

# ---------------------------------------------------------------------------
# 2. Split: the same test set and folds as the MLP, fold 1 validates
# ---------------------------------------------------------------------------
pool, test = hold_out_test(historical_data, target, config["test_fraction"], seed)
pool["fold"] = assign_folds(pool, target, config["n_folds"], seed)
training, validation = pool[pool["fold"] != 1], pool[pool["fold"] == 1]
print(len(training), len(validation), len(test))       # 405,701 / 101,426 / 56,348 (test unused here)

# ---------------------------------------------------------------------------
# 3. Scale (fitted on the training pixels only), then downsample them to 50/50
# ---------------------------------------------------------------------------
scaler = MinMaxScaler().fit(training[variables])
balanced = downsample(training, target, seed)
print(len(balanced), balanced[target].mean())          # 110,866 pixels, 0.5 burned

# ---------------------------------------------------------------------------
# 4. Patches instead of pixel rows: the one real change from the MLP
# ---------------------------------------------------------------------------
# The grid comes from the WHOLE table, so a training pixel's window can show
# its neighbours' predictors, whichever split they are in. Labels never go
# on the grid: each patch carries only its own centre pixel's label.
grid = table_to_grid(historical_data, variables, scaler, grid_shape)
print(grid.shape)                                      # (26, 1081, 1329): 25 variables + valid

# One dataset per split, all cutting from the same grid. Only the table
# differs: it says which pixels (centres) the dataset hands out.
training_patches = PatchDataset(grid, balanced, patch_size, target)
validation_patches = PatchDataset(grid, validation, patch_size, target)
training_loader = batch_loader(training_patches, batch_size, shuffle=True)
validation_loader = batch_loader(validation_patches, batch_size, shuffle=False)
print(len(training_loader))                            # 434 batches = weight updates per epoch

patches, labels, cell_ids = next(iter(training_loader))   # peek at the first batch
print(patches.shape, labels.shape, cell_ids[:5])       # (256, 26, 15, 15), (256,), five cell_ids

# ---------------------------------------------------------------------------
# 5. Model, optimizer and loss function: only the model line differs from the MLP
# ---------------------------------------------------------------------------
torch.manual_seed(seed)                                # same starting weights, shuffles and dropout every run
input_channels = len(variables) + 1                    # the 25 variables + the valid channel
model = PatchCNN(input_channels, patch_size, hidden_size, dropout).to(device)
print(model)                                           # the blocks and their layers
print(sum(parameter.numel() for parameter in model.parameters()))   # 231,265 weights
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
loss_function = torch.nn.BCEWithLogitsLoss()

# ---------------------------------------------------------------------------
# 6. Train with the MLP's own fit(), timed
# ---------------------------------------------------------------------------
# Nothing in fit() knows it is training a CNN: it gets batches of
# (features, labels, cell_ids) and calls model(features), as before.
start = time.perf_counter()
history, best_epoch = fit(model, training_loader, validation_loader, loss_function,
                          optimizer, device, max_epochs, patience)
seconds_per_epoch = (time.perf_counter() - start) / len(history)
print(history[["epoch", "training_loss", "validation_roc_auc",
               "validation_average_precision"]].round(3).to_string(index=False))
print(best_epoch)
print(round(seconds_per_epoch), "s per epoch")         # training + predicting the validation pixels

# ---------------------------------------------------------------------------
# 7. Predict the validation pixels and score them
# ---------------------------------------------------------------------------
predictions = predict_probabilities(model, validation_loader, device)
print(predictions.head())                              # cell_id, label, probability
metrics = compute_metrics(predictions["label"], predictions["probability"])
print(pd.Series(metrics).round(3))
# For scale (same fold, same pixels): walkthrough_mlp.py reaches ROC AUC
# 0.781 after 20 epochs of 4096-pixel batches (560 weight updates); the
# fully trained two-layer MLP averaged 0.918 over the five folds.

# Predictions carry cell_id, so x/y join back by cell_id, as for the MLP
mapped = predictions.merge(validation[["cell_id", "x", "y"]], on="cell_id")
print(mapped.head())

# ---------------------------------------------------------------------------
# 8. Look at it
# ---------------------------------------------------------------------------
figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
left.plot(history["epoch"], history["training_loss"], marker="o", label="training loss")
left.plot(history["epoch"], history["validation_roc_auc"], marker="o", label="validation ROC AUC")
left.set_xlabel("epoch")
left.legend()
for label, name in [(0, "unburned"), (1, "burned")]:
    right.hist(predictions.loc[predictions["label"] == label, "probability"],
               bins=50, alpha=0.5, density=True, label=name)
right.set_xlabel("predicted burn probability")
right.legend()

# ---------------------------------------------------------------------------
# 9. What a grid search would cost on the laptop
# ---------------------------------------------------------------------------
# Every setting is trained once per fold (5), then once more on all the
# training pixels (run.py step c). The epochs needed are unknown until a
# longer run shows where validation ROC AUC levels off.
n_settings, n_trainings_per_setting = 8, 5 + 1
for epochs in [20, 50, 100]:
    hours = seconds_per_epoch * epochs * n_settings * n_trainings_per_setting / 3600
    print(f"{n_settings} settings x {n_trainings_per_setting} trainings x {epochs:3d} epochs: {hours:5.0f} hours")

# Tidy up before exit, which avoids rioxarray's harmless shutdown message
del stack, template
import gc
gc.collect()
