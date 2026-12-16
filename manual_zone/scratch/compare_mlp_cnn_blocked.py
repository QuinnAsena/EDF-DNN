"""One blocked fold: do the MLP and the CNN keep their scores when neighbours can't leak?

On random folds, fold 1 scored far higher for the CNN than for the MLP
(NOTES "Patch CNN: first runs on the development data (2026-12-04)").
Almost every validation pixel there has training neighbours with the same
label, and the CNN's overlapping windows can recognise the place. Here fold
1 is made of whole blocks instead (data.yaml's block_size_km), so most
validation pixels are kilometres from the nearest training pixel.

A check only; run.py is not changed. Its results in NOTES "One blocked
fold: logistic regression, MLP and CNN (2026-12-04)" came from the
development data and 50 km blocks; a rerun gives the real data's.

Run it line by line with Shift+Enter (console starts in the repo root), or all
at once (an hour or more on the laptop's CPU) with:
    pixi run python manual_zone/scratch/compare_mlp_cnn_blocked.py
(as a whole script the plots are skipped unless you add plt.show()).
"""

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import MinMaxScaler

from edf_dnn.data.batching import PatchDataset, batch_loader, table_to_grid, table_to_tensors
from edf_dnn.data.blocks import (assign_block_folds, assign_blocks, distance_to_training_km,
                                 hold_out_test_blocks)
from edf_dnn.data.source import load_data_config
from edf_dnn.data.splits import downsample
from edf_dnn.models.cnn import PatchCNN
from edf_dnn.models.mlp import FeedforwardTwo
from edf_dnn.train.loop import choose_device, fit, predict_probabilities
from edf_dnn.train.metrics import compute_metrics
from edf_dnn.train.run import load_pixel_table

# ---------------------------------------------------------------------------
# 0. Settings
# ---------------------------------------------------------------------------
config = load_data_config()   # configs/data.yaml: the real data
target, variables, seed = config["target"], config["variables"], config["random_seed"]
device = choose_device("auto")

# MLP: the best two-layer setting of the random-fold grid on the development
# data (the real data's grid hasn't run yet), with run.py's limits
# (configs/experiments/mlp_two_layer.yaml)
mlp_hidden_size, mlp_dropout, mlp_learning_rate, mlp_batch_size = 256, 0.1, 1e-3, 4096
mlp_max_epochs, mlp_patience = 1000, 30

# CNN: as in walkthrough_cnn.py, with batch 256 (compare_cnn_batch_size.py).
# Patience 10, not 30: at batch 256 a CNN epoch makes 16 times as many
# weight updates as an MLP epoch at 4096, so 10 CNN epochs are already more
# updates than the MLP's 30. And CNN epochs take minutes on the CPU, so 30
# would add a lot of waiting to every training.
patch_size, cnn_hidden_size, cnn_dropout, cnn_learning_rate, cnn_batch_size = 15, 128, 0.1, 1e-3, 256
cnn_max_epochs, cnn_patience = 50, 10

# ---------------------------------------------------------------------------
# 1. Load, as run.py does (the copy in data/ is checked against the source first)
# ---------------------------------------------------------------------------
historical_data = load_pixel_table(config)
grid_shape = (config["grid"]["n_rows"], config["grid"]["n_columns"])

# ---------------------------------------------------------------------------
# 2. Blocked split: test blocks, then five folds of whole blocks; fold 1 validates
# ---------------------------------------------------------------------------
# The only change from the random split: whole square blocks go to the
# test set and to each fold (data/blocks.py, as in verify_blocks.py)
historical_data["block_id"] = assign_blocks(historical_data, config["block_size_km"])
pool, test = hold_out_test_blocks(historical_data, target, config["test_fraction"], seed)
pool["fold"] = assign_block_folds(pool, target, config["n_folds"], seed)
training, validation = pool[pool["fold"] != 1], pool[pool["fold"] == 1]
print(len(training), len(validation), len(test))
print(round(training[target].mean(), 3), round(validation[target].mean(), 3))   # similar burned shares

# How far each validation pixel is from the nearest training pixel: one
# cell (1.2 km) at a block's edge (a direct neighbour), half a block in the
# middle of a lone block, more where validation blocks sit side by side.
# On random folds almost every validation pixel had a training neighbour one cell away.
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

# Random fold 1, to fill in from runs on the real data: walkthrough_mlp.py
# (MLP) and compare_cnn_batch_size.py (CNN, batch 256, after 30 epochs
# without early stopping). Different validation pixels, so compare the
# drops, not the exact numbers: the bigger a model's drop, the more it
# relied on neighbours.
random_fold_roc_auc = {"MLP": np.nan, "CNN": np.nan}
roc_auc = pd.DataFrame({"random fold 1": random_fold_roc_auc,
                        "blocked fold 1": {"MLP": mlp_metrics["roc_auc"], "CNN": cnn_metrics["roc_auc"]}})
roc_auc["drop"] = roc_auc["random fold 1"] - roc_auc["blocked fold 1"]
print(roc_auc.round(3))

# ---------------------------------------------------------------------------
# 7. ROC AUC by distance to the nearest training pixel
# ---------------------------------------------------------------------------
# Pixels at a block's edge still have training neighbours one cell away;
# pixels deep inside a block have none for kilometres. If a model leans on its
# neighbours, its score falls with distance. Both models' predictions,
# joined by cell_id, with each pixel's distance
predictions = (mlp_predictions.rename(columns={"probability": "mlp"})
               .merge(cnn_predictions[["cell_id", "probability"]].rename(columns={"probability": "cnn"}),
                      on="cell_id")
               .merge(validation[["cell_id"]].join(distance_km), on="cell_id"))
# The distance bins of verify_blocks.py, like cut() in R. Chosen for 50 km
# blocks: with larger ones most pixels fall in the last bin, so revisit them
# after verify_blocks.py on the real data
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
