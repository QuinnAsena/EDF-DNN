"""One blocked fold: do the MLP and the CNN keep their scores when neighbours can't leak?

On random folds, fold 1 scored ROC AUC 0.913 for the MLP and 0.979 for the
CNN (NOTES 2026-12-04). Almost every validation pixel there has training
neighbours with the same label, and the CNN's overlapping windows can
recognise the place. Here fold 1 is made of whole 50 km blocks instead, so
most validation pixels are kilometres from the nearest training pixel.

A check only: development data, and the placeholder 50 km blocks (block
size, buffer and repeats wait for the real data, NOTES 2026-12-02). run.py
is not changed.

Run it line by line with Shift+Enter (console starts in the repo root), or all
at once (about 20 minutes) with:
    pixi run python manual_zone/scratch/compare_mlp_cnn_blocked.py
(as a whole script the plots are skipped unless you add plt.show()).
"""

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rioxarray
import torch
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import MinMaxScaler

from edf_dnn.data.batching import PatchDataset, batch_loader, table_to_grid, table_to_tensors
from edf_dnn.data.blocks import (assign_block_folds, assign_blocks, distance_to_training_km,
                                 hold_out_test_blocks)
from edf_dnn.data.grid import crop_to_grid, open_stack, to_pixel_table
from edf_dnn.data.splits import downsample
from edf_dnn.models.cnn import PatchCNN
from edf_dnn.models.mlp import FeedforwardTwo
from edf_dnn.train.loop import choose_device, fit, predict_probabilities
from edf_dnn.train.metrics import compute_metrics

# ---------------------------------------------------------------------------
# 0. Settings
# ---------------------------------------------------------------------------
config = yaml.safe_load(open("configs/data_dev.yaml"))   # the development data
target, variables, seed = config["target"], config["variables"], config["random_seed"]
device = choose_device("auto")

# MLP: the best two-layer setting of the random-fold grid, with run.py's limits
# (configs/experiments/mlp_two_layer.yaml)
mlp_hidden_size, mlp_dropout, mlp_learning_rate, mlp_batch_size = 256, 0.1, 1e-3, 4096
mlp_max_epochs, mlp_patience = 1000, 30

# CNN: as in walkthrough_cnn.py, with batch 256 (compare_cnn_batch_size.py).
# Patience 10, not 30: a CNN epoch is 434 weight updates, so 10 epochs are
# 4,340 updates, already more than the MLP's 30 epochs x 28 = 840. At
# about 50 s per epoch, 30 would add 25 minutes of waiting to every training.
patch_size, cnn_hidden_size, cnn_dropout, cnn_learning_rate, cnn_batch_size = 15, 128, 0.1, 1e-3, 256
cnn_max_epochs, cnn_patience = 50, 10

# ---------------------------------------------------------------------------
# 1. Load, as always
# ---------------------------------------------------------------------------
stack = open_stack(f"{config['data_dir']}/{config['historical_raster']}", [target] + variables)
template = rioxarray.open_rasterio(f"{config['data_dir']}/{config['future_raster']}")
historical_data = to_pixel_table(crop_to_grid(stack, template))
grid_shape = (template.rio.height, template.rio.width)

# ---------------------------------------------------------------------------
# 2. Blocked split: test blocks, then five folds of whole blocks; fold 1 validates
# ---------------------------------------------------------------------------
# The only change from the random split: whole 50 km squares go to the
# test set and to each fold (data/blocks.py, as in verify_blocks.py)
historical_data["block_id"] = assign_blocks(historical_data, config["block_size_km"])
pool, test = hold_out_test_blocks(historical_data, target, config["test_fraction"], seed)
pool["fold"] = assign_block_folds(pool, target, config["n_folds"], seed)
training, validation = pool[pool["fold"] != 1], pool[pool["fold"] == 1]
print(len(training), len(validation), len(test))
print(round(training[target].mean(), 3), round(validation[target].mean(), 3))   # similar burned shares

# How far each validation pixel is from the nearest training pixel: 1 km at
# a block's edge (a direct neighbour), 25 km in the middle of a lone block,
# up to 50 km where validation blocks sit side by side (the maximum here).
# On random folds almost every validation pixel had a training neighbour 1 km away.
distance_km = distance_to_training_km(training, validation)
print(distance_km.describe().round(1))

# ---------------------------------------------------------------------------
# 3. Scale (training pixels only), then downsample them to 50/50, as always
# ---------------------------------------------------------------------------
scaler = MinMaxScaler().fit(training[variables])
balanced = downsample(training, target, seed)
print(len(balanced), balanced[target].mean())

# ---------------------------------------------------------------------------
# 4. The MLP: pixel rows, as in walkthrough_mlp.py
# ---------------------------------------------------------------------------
torch.manual_seed(seed)
mlp_training_loader = batch_loader(table_to_tensors(balanced, variables, scaler, target),
                                   mlp_batch_size, shuffle=True)
mlp_validation_loader = batch_loader(table_to_tensors(validation, variables, scaler, target),
                                     mlp_batch_size, shuffle=False)
mlp = FeedforwardTwo(len(variables), mlp_hidden_size, mlp_dropout).to(device)
start = time.perf_counter()
mlp_history, mlp_best_epoch = fit(mlp, mlp_training_loader, mlp_validation_loader,
                                  torch.nn.BCEWithLogitsLoss(),
                                  torch.optim.Adam(mlp.parameters(), lr=mlp_learning_rate),
                                  device, mlp_max_epochs, mlp_patience)
mlp_minutes = (time.perf_counter() - start) / 60
mlp_predictions = predict_probabilities(mlp, mlp_validation_loader, device)
print("MLP: best epoch", mlp_best_epoch, "of", len(mlp_history), "in", round(mlp_minutes), "minutes")
curve_columns = ["epoch", "training_loss", "validation_log_loss", "validation_roc_auc"]
print(mlp_history[curve_columns].iloc[::10].round(3).to_string(index=False))   # every 10th epoch

# ---------------------------------------------------------------------------
# 5. The CNN: patches, as in walkthrough_cnn.py
# ---------------------------------------------------------------------------
# The grid comes from the whole table, as before: a training patch at a
# block's edge can show the validation block's predictors, never its labels
torch.manual_seed(seed)
grid = table_to_grid(historical_data, variables, scaler, grid_shape)
cnn_training_loader = batch_loader(PatchDataset(grid, balanced, patch_size, target),
                                   cnn_batch_size, shuffle=True)
cnn_validation_loader = batch_loader(PatchDataset(grid, validation, patch_size, target),
                                     4096, shuffle=False)   # prediction only: batch size doesn't change the result
cnn = PatchCNN(len(variables) + 1, patch_size, cnn_hidden_size, cnn_dropout).to(device)
start = time.perf_counter()
cnn_history, cnn_best_epoch = fit(cnn, cnn_training_loader, cnn_validation_loader,
                                  torch.nn.BCEWithLogitsLoss(),
                                  torch.optim.Adam(cnn.parameters(), lr=cnn_learning_rate),
                                  device, cnn_max_epochs, cnn_patience)
cnn_minutes = (time.perf_counter() - start) / 60
cnn_predictions = predict_probabilities(cnn, cnn_validation_loader, device)
print("CNN: best epoch", cnn_best_epoch, "of", len(cnn_history), "in", round(cnn_minutes), "minutes")
print(cnn_history[curve_columns].round(3).to_string(index=False))                # every epoch

# ---------------------------------------------------------------------------
# 6. Scores side by side, and against the random fold
# ---------------------------------------------------------------------------
mlp_metrics = compute_metrics(mlp_predictions["label"], mlp_predictions["probability"])
cnn_metrics = compute_metrics(cnn_predictions["label"], cnn_predictions["probability"])
print(pd.DataFrame({"MLP": mlp_metrics, "CNN": cnn_metrics}).round(3))

# Random fold 1 (NOTES 2026-12-04; the CNN's after 30 epochs, without early
# stopping). Different validation pixels, so compare the drops, not the
# exact numbers: the bigger a model's drop, the more it relied on neighbours.
roc_auc = pd.DataFrame({"random fold 1": {"MLP": 0.913, "CNN": 0.979},
                        "blocked fold 1": {"MLP": mlp_metrics["roc_auc"], "CNN": cnn_metrics["roc_auc"]}})
roc_auc["drop"] = roc_auc["random fold 1"] - roc_auc["blocked fold 1"]
print(roc_auc.round(3))

# ---------------------------------------------------------------------------
# 7. ROC AUC by distance to the nearest training pixel
# ---------------------------------------------------------------------------
# Pixels at a block's edge still have training neighbours 1 km away; pixels
# deep inside a block have none for kilometres. If a model leans on its
# neighbours, its score falls with distance. Both models' predictions,
# joined by cell_id, with each pixel's distance
predictions = (mlp_predictions.rename(columns={"probability": "mlp"})
               .merge(cnn_predictions[["cell_id", "probability"]].rename(columns={"probability": "cnn"}),
                      on="cell_id")
               .merge(validation[["cell_id"]].join(distance_km), on="cell_id"))
# The distance bins of verify_blocks.py, like cut() in R
predictions["distance_bin"] = pd.cut(predictions["distance_km"], [0, 1.5, 3, 5, 10, 25, np.inf])

rows = []
for distance_bin, pixels in predictions.groupby("distance_bin", observed=True):
    both_labels = pixels["label"].nunique() == 2      # an AUC needs burned and unburned pixels
    rows.append({"distance_km": str(distance_bin), "pixels": len(pixels),
                 "burned_share": pixels["label"].mean(),
                 "mlp_roc_auc": roc_auc_score(pixels["label"], pixels["mlp"]) if both_labels else np.nan,
                 "cnn_roc_auc": roc_auc_score(pixels["label"], pixels["cnn"]) if both_labels else np.nan})
by_distance = pd.DataFrame(rows)
print(by_distance.round(3).to_string(index=False))

# ---------------------------------------------------------------------------
# 8. Look at it
# ---------------------------------------------------------------------------
figure, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(mlp_history["epoch"], mlp_history["validation_roc_auc"])
axes[0].set(title="MLP", xlabel="epoch", ylabel="validation ROC AUC")
axes[1].plot(cnn_history["epoch"], cnn_history["validation_roc_auc"], marker="o")
axes[1].set(title="CNN", xlabel="epoch", ylabel="validation ROC AUC")
axes[2].plot(by_distance["distance_km"], by_distance["mlp_roc_auc"], marker="o", label="MLP")
axes[2].plot(by_distance["distance_km"], by_distance["cnn_roc_auc"], marker="o", label="CNN")
axes[2].set(title="By distance to training", xlabel="km to the nearest training pixel",
            ylabel="validation ROC AUC")
axes[2].legend()
plt.tight_layout()

# Tidy up before exit, which avoids rioxarray's harmless shutdown message
del stack, template
import gc
gc.collect()
