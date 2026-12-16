"""Reprex: how a CNN learns its kernels, on a made-up landscape.

Companion of reprex_cnn_layers.py (what each layer does). This one shows
where the kernel weights come from. Run it line by line with Shift+Enter, or
all at once (about 15 seconds) with:
    pixi run python manual_zone/scratch/reprex_cnn_learning.py

THE BIG PICTURE
===============
The one thing to hold on to: the "image" is the predictors, not the burn
map. A colour photo is a 3-band raster (red, green, blue); our patch is a
26-band raster (tcc, elevation, fwi_summer_mean, ... and valid). The burn
map only ever gives the answer, never the input.

    Image recognition (EuroSAT)        Our fire CNN
    ---------------------------        ------------
    a 64 x 64 image chip               a 15 x 15 patch around one pixel
    channels R, G, B                   channels: 25 predictors + valid
    label "forest", given to the       label: did the CENTRE pixel burn
      chip by a person                   (0/1), given by fire perimeters
    one sample = one chip              one sample = one pixel, its patch
                                         being the evidence
    new photo -> class probabilities   future predictors' patch ->
                                         burn probability of the centre

One pixel, start to finish, in training (say pixel 22, burned01 = 1):
  1. Cut its patch: 26 predictor bands x 15 x 15 cells.
  2. 32 kernels slide over it -> 32 maps. Each map says, cell by cell, how
     strongly that kernel's pattern is present.
  3. 64 more kernels combine those 32 maps -> 64 maps: patterns of
     patterns, over a wider area.
  4. Pooling shrinks each map to 5 x 5; flatten lines them up into 1,600
     numbers ("pattern k in block j").
  5. The dense layer weighs the 1,600 numbers into one logit; the sigmoid
     turns it into a probability, say 0.3.
  6. Compare with the label (1): the loss says "too low".
  7. Gradients nudge EVERY weight, the kernels' included, so that pixel 22
     would come out a little higher next time.
  Over 110,000 pixels and many epochs, the kernels drift towards the
  neighbourhood patterns that best separate burned from unburned pixels.
  Nobody designs them: the labels shape them.

In the future: the weights are frozen. Each future pixel's patch, cut from
the future predictors, goes through steps 1-5 and out comes a probability.
No labels anywhere. One patch per future pixel gives the map.

What is a kernel, then? Its weights are coefficients, learned like the
MLP's weights or a regression's betas, arranged as a 3 x 3 window per input
channel. It is a learned neighbourhood-pattern detector: it might come to
mean "high conifer cover and high FWI in the same 3 x 3", or a boundary
between wetland and spruce (the fire version of edge detection). The dense
layer learns how much each pattern, in each 3 km block of the window,
raises or lowers the burn log-odds.

From logistic regression to the CNN, all three are logit(p) = f(inputs):
  - logistic regression: f linear in the pixel's 25 predictors
  - MLP: f non-linear in the pixel's 25 predictors
  - CNN: f non-linear in the 25 predictors at 225 positions (5,850 numbers).
    Kernels keep that manageable by reusing the same 26 x 9 + 1 = 235
    weights at every position ("weight sharing"): "steep and dry" means the
    same thing wherever it appears in the window.

WHAT THIS SCRIPT SHOWS
======================
A CNN with a single kernel on 3 x 3 patches, on a landscape where the burn
chance depends on the dryness of the whole 3 x 3 neighbourhood. Its kernel
starts random, learns step by step (one step done by hand), ends up as the
hidden rule, and turns out to be exactly a logistic regression.
"""

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import MinMaxScaler
from torch import nn
from torch.utils.data import TensorDataset

from edf_dnn.data.batching import PatchDataset, batch_loader, table_to_grid
from edf_dnn.models.cnn import PatchCNN
from edf_dnn.train.loop import train_one_epoch

# ---------------------------------------------------------------------------
# 1. A made-up landscape where burning depends on the neighbourhood
# ---------------------------------------------------------------------------
# A 60 x 60 grid with two predictors: dryness (0-1) and elevation (0-1000 m),
# drawn at random cell by cell
n_rows = n_columns = 60
generator = np.random.default_rng(1984)
dryness = generator.uniform(0, 1, (n_rows, n_columns))
elevation = generator.uniform(0, 1000, (n_rows, n_columns))

# The hidden rule, which the network never sees: the burn log-odds rise with
# the MEAN dryness of the 3 x 3 window around a cell (cells beyond the edge
# count as 0), like terra::focal(dryness, w = 3, fun = "mean", fillvalue = 0).
# Elevation plays no part.
window_mean = nn.functional.avg_pool2d(torch.tensor(dryness)[None, None], kernel_size=3,
                                       stride=1, padding=1)[0, 0].numpy()
true_log_odds = 30 * (window_mean - 0.5)    # 30 / 9 = 3.33 per cell of the window, intercept -15
# Each cell burns or not by a coin flip with that probability: rbinom(1, 1, plogis(log_odds))
burned = generator.uniform(0, 1, (n_rows, n_columns)) < 1 / (1 + np.exp(-true_log_odds))

# As a pixel table, as read_pixel_table would give it
table = pd.DataFrame({"cell_id": np.arange(1, n_rows * n_columns + 1),
                      "dryness": dryness.ravel(),
                      "elevation": elevation.ravel(),
                      "burned01": burned.ravel().astype(float)})
print(len(table), round(table["burned01"].mean(), 3))      # 3600 pixels, 0.465 burned

# A pixel's own dryness says little (ROC AUC 0.63); its window's mean says a
# lot (0.92). An MLP sees only the first; a CNN can learn the second.
print(round(roc_auc_score(table["burned01"], table["dryness"]), 2),
      round(roc_auc_score(table["burned01"], window_mean.ravel()), 2))

# ---------------------------------------------------------------------------
# 2. Patches, cut with the project's own functions
# ---------------------------------------------------------------------------
variables = ["dryness", "elevation"]
scaler = MinMaxScaler().fit(table[variables])
grid = table_to_grid(table, variables, scaler, (n_rows, n_columns))
patches, labels, cell_ids = PatchDataset(grid, table, patch_size=3)[list(range(len(table)))]
# Here the valid channel is left out: in this made-up square it is 1
# everywhere except beyond the edge, so it would only blur the intercept
patches = patches[:, :2]
print(patches.shape)                         # (3600 pixels, 2 channels, 3, 3)

# ---------------------------------------------------------------------------
# 3. A CNN with one kernel, and its random start
# ---------------------------------------------------------------------------
# One 3 x 3 kernel per input channel (2 x 9 = 18 weights) and a bias. On a
# 3 x 3 patch with no padding it gives a 1 x 1 map: a single number, which
# here IS the logit. So this tiny CNN is a logistic regression with 18
# predictors: the 9 dryness and 9 elevation values of the window.
torch.manual_seed(1984)
tiny_cnn = nn.Sequential(nn.Conv2d(in_channels=2, out_channels=1, kernel_size=3), nn.Flatten())
kernel = tiny_cnn[0]
print(kernel.weight.shape)                   # (1 kernel, 2 channels, 3, 3)

# THE RANDOM START. PyTorch draws every starting weight uniformly between
# -1/sqrt(inputs) and +1/sqrt(inputs): here +-1/sqrt(18) = +-0.24. Small, so
# the untrained network has no strong opinion (every probability near 0.5).
# Why random and not all 0? With many kernels (32 in the real CNN), kernels
# that started identical would get identical gradients and stay identical
# forever: 32 copies of one pattern. Random starts let each one drift
# towards a different pattern. torch.manual_seed(1984) makes the "random"
# draw the same every run, so results repeat exactly.
print(kernel.weight[0].detach().round(decimals=2))   # dryness window, then elevation window
print(round(1 / 18 ** 0.5, 2))                       # 0.24: the largest a starting weight can be
start_probabilities = torch.sigmoid(tiny_cnn(patches).squeeze(1))
print(start_probabilities.min().item(), start_probabilities.max().item())   # about 0.39 to 0.63: no strong opinion yet

# ---------------------------------------------------------------------------
# 4. One learning step, by hand
# ---------------------------------------------------------------------------
# Forward: predictions for every pixel, and how wrong they are on average
loss_function = nn.BCEWithLogitsLoss()
logits = tiny_cnn(patches).squeeze(1)
loss = loss_function(logits, labels)
print(loss.item())                           # about 0.70, near -log(0.5) = 0.69: no better than a coin
# Backward: for every weight, which way to move it to lower the loss
loss.backward()

# The gradient of one kernel weight = the average over pixels of
#   (p - y) x (the predictor value that weight multiplies).
# Read it like this: a burned pixel (y = 1) predicted at p = 0.5 has error
# -0.5. If its window is dry at that position, error x dryness is negative,
# so the step below raises that weight: dry windows get a higher burn
# probability next time. Unburned dry windows push the other way. This is
# the same gradient as a logistic regression's: the kernel IS regressed
# against the labels.
probabilities = torch.sigmoid(logits).detach()
errors = probabilities - labels                                   # p - y, one per pixel
gradient_by_hand = (errors[:, None, None, None] * patches).mean(dim=0)   # one per weight: (2, 3, 3)
print(torch.allclose(gradient_by_hand, kernel.weight.grad[0], atol=1e-6))   # True
print(torch.isclose(errors.mean(), kernel.bias.grad[0]).item())          # True: the bias gets mean(p - y)

# The step: every weight moves against its gradient, scaled by the learning
# rate: weight - learning_rate x gradient. That is plain gradient descent
# (SGD). Adam, used in the project, does the same but adapts the step size
# for each weight as training goes.
learning_rate = 0.5
expected_weights = kernel.weight.detach() - learning_rate * kernel.weight.grad
torch.optim.SGD(tiny_cnn.parameters(), lr=learning_rate).step()
print(torch.allclose(kernel.weight.detach(), expected_weights))     # True: the update, by hand
print(loss_function(tiny_cnn(patches).squeeze(1), labels).item())   # a little lower than before

# ---------------------------------------------------------------------------
# 5. Many steps: training with the project's own loop
# ---------------------------------------------------------------------------
# train_one_epoch does steps 4's forward, backward and update for every
# batch. Here one batch holds every pixel, so one epoch = one step.
def train_one_kernel(seed, epochs=1000):
    """A fresh one-kernel CNN from `seed`, trained; returns its starting and learned kernel."""
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Conv2d(2, 1, kernel_size=3), nn.Flatten())
    starting_kernel = model[0].weight[0].detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    loader = batch_loader(TensorDataset(patches, labels, cell_ids), batch_size=len(patches), shuffle=True)
    for _ in range(epochs):
        train_one_epoch(model, loader, loss_function, optimizer, "cpu")
    return starting_kernel, model


starting_kernel, trained = train_one_kernel(seed=1984)
learned_kernel = trained[0].weight[0].detach()
print(starting_kernel.round(decimals=2))     # random
print(learned_kernel.round(decimals=2))
# Dryness: about 3.3 in all nine cells: the kernel has become a focal mean
# of dryness, the hidden rule (30 / 9 = 3.33 per cell). Nobody told it.
# Elevation: all near 0 (within +-0.4 of noise): it learned to ignore it.
print(round(trained[0].bias.item(), 1))      # about -15: the rule's intercept

# ---------------------------------------------------------------------------
# 6. The same numbers as a logistic regression
# ---------------------------------------------------------------------------
# sklearn's logistic regression on the same 18 values per pixel (each window
# laid out as one row), with no penalty (C = infinity), like glm(family =
# binomial) in R. Its coefficients, put back in the 2 x 3 x 3 window shape,
# match the learned kernel.
flat_windows = patches.reshape(len(patches), -1).numpy()            # (3600, 18)
logistic = LogisticRegression(C=np.inf, max_iter=10_000).fit(flat_windows, labels.numpy())
coefficients = torch.tensor(logistic.coef_.reshape(2, 3, 3), dtype=torch.float32)
print(coefficients.round(decimals=2))
print((coefficients - learned_kernel).abs().max().item())          # about 0.002: the same
print(logistic.intercept_.round(1))                                 # the same intercept, about -15

# ---------------------------------------------------------------------------
# 7. Another random start, the same destination
# ---------------------------------------------------------------------------
other_start, other_trained = train_one_kernel(seed=2025)
print((other_start - starting_kernel).abs().max().item())                              # about 0.29: different starts
print((other_trained[0].weight[0].detach() - learned_kernel).abs().max().item())       # about 0.02: same end
# A logistic regression has one lowest point, so every start leads there. A
# real CNN, with many layers, can end in slightly different places from
# different starts: one reason the seed is fixed at 1984 in the project.

# ---------------------------------------------------------------------------
# 8. From this toy to the real CNN
# ---------------------------------------------------------------------------
real_cnn = PatchCNN(input_channels=26, patch_size=15, hidden_size=128, dropout=0.1)
print(real_cnn.block_1[0].weight.shape)   # (32, 26, 3, 3): 32 kernels, each 26 channels x 3 x 3
print(real_cnn.block_2[0].weight.shape)   # (64, 32, 3, 3): 64 kernels, each over block 1's 32 maps
# What stays the same: every kernel weight starts random (section 3) and
# moves by weight - step x gradient (section 4), batch after batch.
#
# What changes: here the kernel's output was the logit itself, so it was
# regressed against the labels directly. In the real CNN a kernel's map
# passes through more layers before the logit. backward() hands the error
# (p - y) back through those layers (the chain rule), so each kernel weight
# gets its share of the blame. A kernel has no target of its own: it is
# regressed against the labels, through everything that comes after it.
# Like the MLP's hidden neurons, which are weighted sums of predictors
# chosen to help the final prediction.
#
# Where k-fold fits: outside all of this. run.py repeats the whole training
# (fresh random start from seed 1984, then fit(): epochs of the steps above)
# once per fold and setting. The folds only decide which pixels are in the
# training table and which are kept aside to check the result. Learning is
# sections 3 to 5; k-fold is how we test what was learned.
#
# Random numbers in a training run: the starting weights, the batch order
# (shuffle) and which neurons dropout switches off, all fixed by
# torch.manual_seed(1984) in run.py's new_model; plus, on the data side, the
# folds and the downsampling, fixed by random_state=1984.
