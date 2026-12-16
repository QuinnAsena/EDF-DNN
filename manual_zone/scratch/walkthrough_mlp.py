"""The whole MLP pipeline by hand, top to bottom: one fold, a few epochs, no bookkeeping.

This is the plain-script version of what run.py does. run.py (steps b and c)
wraps these same lines in loops, over hyperparameter settings and folds, and
saves the results to a run folder.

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
from edf_dnn.data.source import load_data_config
from edf_dnn.data.splits import assign_folds, downsample, hold_out_test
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
print(historical_data.shape)                           # (1311645, 97): cell_id, x, y, PointID, NA_L3NAME, prop_burned, burned01, 90 predictors

# ---------------------------------------------------------------------------
# 2. Split: hold out the test set, give the rest folds, take fold 1 to validate
# ---------------------------------------------------------------------------
pool, test = hold_out_test(historical_data, target, config["test_fraction"], seed)
pool["fold"] = assign_folds(pool, target, config["n_folds"], seed)
training, validation = pool[pool["fold"] != 1], pool[pool["fold"] == 1]
print(len(training), len(validation), len(test))       # 944,384 / 236,096 / 131,165 (test unused here)

# ---------------------------------------------------------------------------
# 3. Scale (fitted on the training pixels only), then downsample them to 50/50
# ---------------------------------------------------------------------------
scaler = MinMaxScaler().fit(training[variables])
balanced = downsample(training, target, seed)
print(len(balanced), balanced[target].mean())          # 314,476 pixels (every burned one + as many unburned), 0.5 burned

# ---------------------------------------------------------------------------
# 4. Tensors and mini-batches
# ---------------------------------------------------------------------------
training_loader = batch_loader(table_to_tensors(balanced, variables, scaler, target),
                               batch_size, shuffle=True)
validation_loader = batch_loader(table_to_tensors(validation, variables, scaler, target),
                                 batch_size, shuffle=False)
features, labels, cell_ids = next(iter(training_loader))   # peek at the first batch
print(features.shape, labels.shape, cell_ids[:5])      # (4096, 90), (4096,), five cell_ids

# ---------------------------------------------------------------------------
# 5. Model, optimizer and loss function
# ---------------------------------------------------------------------------
torch.manual_seed(seed)                                # same starting weights and shuffles every run
model = FeedforwardTwo(len(variables), hidden_size, dropout).to(device)
print(model)                                           # the layers and their sizes
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)   # moves the weights
loss_function = torch.nn.BCEWithLogitsLoss()           # scores how wrong the predictions are

# ---------------------------------------------------------------------------
# 6. Train, checking the validation pixels after every epoch (early stopping)
# ---------------------------------------------------------------------------
history, best_epoch = fit(model, training_loader, validation_loader, loss_function,
                          optimizer, device, max_epochs, patience)
print(history[["epoch", "training_loss", "validation_roc_auc",
               "validation_average_precision"]].round(3).to_string(index=False))
print(best_epoch)                                      # the model now holds this epoch's weights

# ---------------------------------------------------------------------------
# 7. Predict the validation pixels and score them
# ---------------------------------------------------------------------------
predictions = predict_probabilities(model, validation_loader, device)
print(predictions.head())                              # cell_id, label, probability
metrics = compute_metrics(predictions["label"], predictions["probability"])
print(pd.Series(metrics).round(3))                     # ROC AUC 0.853 after only 20 epochs (random fold): a quick look, not a result
# The Brier skill score comes out NEGATIVE (-0.17): trained on 50/50
# data, the model predicts probabilities far above the real 16.6% burn rate,
# so as probabilities they score worse than always saying 16.6%. The ranking
# (ROC AUC, average precision) is fine; the probabilities need correcting for
# the sampling ratio before mapping absolute burn probability (TODO.md,
# "Calibration"). The same numbers as runs/dev_quick's fold 1: these lines
# are run.py's, by hand

# Predictions carry cell_id, so x/y (or anything else) joins back by cell_id
mapped = predictions.merge(validation[["cell_id", "x", "y"]], on="cell_id")
print(mapped.head())

# ---------------------------------------------------------------------------
# 8. Look at it
# ---------------------------------------------------------------------------
figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
# Learning curve: training loss falls, validation ROC AUC rises
left.plot(history["epoch"], history["training_loss"], label="training loss")
left.plot(history["epoch"], history["validation_roc_auc"], label="validation ROC AUC")
left.set_xlabel("epoch")
left.legend()
# Predicted probabilities for burned and unburned validation pixels: the
# better the model, the less the two histograms overlap. Both sit high,
# because a model trained on 50/50 data overestimates the real 16.6%.
for label, name in [(0, "unburned"), (1, "burned")]:
    right.hist(predictions.loc[predictions["label"] == label, "probability"],
               bins=50, alpha=0.5, density=True, label=name)
right.set_xlabel("predicted burn probability")
right.legend()
