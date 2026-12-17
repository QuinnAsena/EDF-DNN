"""The whole MLP pipeline by hand, top to bottom: one fold, a few epochs, no bookkeeping.

This is the plain-script version of what run.py does. run.py (steps b and c)
wraps these same lines in loops, over hyperparameter settings, folds and
repeats, and saves the results to a run folder. The split here is repeat 1's
(the unshifted block grid), so the numbers equal runs/dev_quick's repeat 1,
fold 1.

Run it line by line with Shift+Enter (console starts in the repo root), or all
at once (about 2 minutes) with:  pixi run python manual_zone/scratch/walkthrough_mlp.py
(as a whole script the plots are skipped unless you add plt.show()).

Only 20 epochs: enough to see every step work, far too few for real results.
"""

import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

from edf_dnn.data.batching import batch_loader, table_to_tensors
from edf_dnn.data.blocks import assign_block_folds, assign_blocks, hold_out_test_blocks
from edf_dnn.data.source import load_data_config
from edf_dnn.data.splits import downsample
from edf_dnn.models.mlp import FeedforwardTwo
from edf_dnn.train.loop import choose_device, fit, predict_probabilities
from edf_dnn.train.metrics import compute_metrics
from edf_dnn.train.run import load_pixel_table

# ---------------------------------------------------------------------------
# 0. Settings: in run.py these come from configs/data.yaml and the experiment config
# ---------------------------------------------------------------------------
config = load_data_config()                            # configs/data.yaml, as a dictionary
target, variables, seed = config["target"], config["variables"], config["random_seed"]
hidden_size, dropout, learning_rate = 256, 0.2, 1e-3   # geocomp-2025's best two-layer setting
batch_size, max_epochs, patience = 4096, 20, 30        # 20 epochs: a quick look only
device = choose_device("auto")
print(device)                                          # cpu on the laptop

# ---------------------------------------------------------------------------
# 1. Load: the historical table -> one row per pixel, with its cell_id on the grid
# ---------------------------------------------------------------------------
# As run.py does it: the copy in data/ is first checked against the source
# on the network drive (data/source.py), then read with read_pixel_table
historical_data = load_pixel_table(config)
print(historical_data.shape)                           # (1311645, 96): cell_id, x, y, PointID, NA_L3NAME, prop_burned, burned01, 89 predictors

# ---------------------------------------------------------------------------
# 2. Split: whole blocks to the test set and the folds; fold 1 validates, in two halves
# ---------------------------------------------------------------------------
# run.py's make_splits, repeat 1, by hand: 200 km blocks, the test set
# (about a fifth of the blocks), the pool's blocks dealt into folds, then
# fold 1's blocks dealt into two halves the same way
historical_data["block_id"] = assign_blocks(historical_data, config["block_size_km"])
pool, test = hold_out_test_blocks(historical_data, target, config["test_fraction"], seed)
pool["fold"] = assign_block_folds(pool, target, config["n_folds"], seed)
training, validation = pool[pool["fold"] != 1], pool[pool["fold"] == 1].copy()
validation["half"] = assign_block_folds(validation, target, 2, seed)
print(len(training), len(validation), len(test))       # 793,432 / 255,962 / 262,251 (test unused here)
print(validation.groupby("half")[target].agg(["size", "mean"]))   # two halves of fold 1's 28 blocks
# Half 1 picks the epoch (early stopping); half 2, which has no say in it, gives the scores
stopping = validation[validation["half"] == 1]

# ---------------------------------------------------------------------------
# 3. Scale (fitted on the training pixels only), then downsample them to 50/50
# ---------------------------------------------------------------------------
scaler = MinMaxScaler().fit(training[variables])
balanced = downsample(training, target, seed)
print(len(balanced), balanced[target].mean())          # every burned training pixel + as many unburned; 0.5 burned

# ---------------------------------------------------------------------------
# 4. Tensors and mini-batches
# ---------------------------------------------------------------------------
training_loader = batch_loader(table_to_tensors(balanced, variables, scaler, target),
                               batch_size, shuffle=True)
stopping_loader = batch_loader(table_to_tensors(stopping, variables, scaler, target),
                               batch_size, shuffle=False)
features, labels, cell_ids = next(iter(training_loader))   # peek at the first batch
print(features.shape, labels.shape, cell_ids[:5])      # (4096, 89), (4096,), five cell_ids

# ---------------------------------------------------------------------------
# 5. Model, optimizer and loss function
# ---------------------------------------------------------------------------
torch.manual_seed(seed)                                # same starting weights and shuffles every run
model = FeedforwardTwo(len(variables), hidden_size, dropout).to(device)
print(model)                                           # the layers and their sizes
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)   # moves the weights
loss_function = torch.nn.BCEWithLogitsLoss()           # scores how wrong the predictions are

# ---------------------------------------------------------------------------
# 6. Train, checking half 1 after every epoch (early stopping)
# ---------------------------------------------------------------------------
# fit() calls its scores validation_...; here they are on half 1 (run.py
# renames them stopping_half_... in cv_history.csv)
history, best_epoch = fit(model, training_loader, stopping_loader, loss_function,
                          optimizer, device, max_epochs, patience)
print(history[["epoch", "training_loss", "validation_roc_auc",
               "validation_average_precision"]].round(3).to_string(index=False))
print(best_epoch)                                      # 11: the model now holds this epoch's weights

# ---------------------------------------------------------------------------
# 7. Predict the whole validation fold, score half 2
# ---------------------------------------------------------------------------
validation_loader = batch_loader(table_to_tensors(validation, variables, scaler, target),
                                 batch_size, shuffle=False)
predictions = predict_probabilities(model, validation_loader, device)
predictions = predictions.merge(validation[["cell_id", "half"]], on="cell_id")   # each pixel's half, by cell_id
print(predictions.head())                              # cell_id, label, probability, half
scored = predictions[predictions["half"] == 2]
metrics = compute_metrics(scored["label"], scored["probability"])
print(pd.Series(metrics).round(3))                     # ROC AUC 0.769 after only 20 epochs: a quick look, not a result
# Half 1's ROC AUC at the same epoch, for comparison (0.733): the halves
# differ by themselves too, so compare the gap with the logistic regression's
chose = predictions[predictions["half"] == 1]
print(round(compute_metrics(chose["label"], chose["probability"])["roc_auc"], 3))
# The Brier skill score comes out NEGATIVE: trained on 50/50
# data, the model predicts probabilities far above the real 16.6% burn rate,
# so as probabilities they score worse than always saying 16.6%. The ranking
# (ROC AUC, average precision) is fine; the probabilities need correcting for
# the sampling ratio before mapping absolute burn probability (TODO.md,
# "Calibration"). The same numbers as runs/dev_quick's repeat 1, fold 1:
# these lines are run.py's, by hand

# Predictions carry cell_id, so x/y (or anything else) joins back by cell_id
mapped = predictions.merge(validation[["cell_id", "x", "y"]], on="cell_id")
print(mapped.head())

# ---------------------------------------------------------------------------
# 8. Look at it
# ---------------------------------------------------------------------------
figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
# Learning curve: training loss falls, half 1's ROC AUC rises
left.plot(history["epoch"], history["training_loss"], label="training loss")
left.plot(history["epoch"], history["validation_roc_auc"], label="ROC AUC on half 1")
left.set_xlabel("epoch")
left.legend()
# Predicted probabilities for burned and unburned pixels of half 2: the
# better the model, the less the two histograms overlap. Both sit high,
# because a model trained on 50/50 data overestimates the real 16.6%.
for label, name in [(0, "unburned"), (1, "burned")]:
    right.hist(scored.loc[scored["label"] == label, "probability"],
               bins=50, alpha=0.5, density=True, label=name)
right.set_xlabel("predicted burn probability")
right.legend()
