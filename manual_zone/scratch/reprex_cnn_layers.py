"""Reprex: what a convolution layer and a pooling layer do to a patch.

Made-up numbers, so every output can be checked by hand. Run it line by line
with Shift+Enter, or all at once (a second) with:
    pixi run python manual_zone/scratch/reprex_cnn_layers.py

The building blocks of the patch CNN, one at a time, before they go into
models/cnn.py. Shapes are always (batch, channels, height, width), what
PatchDataset hands out. Where the kernel weights come from (random start,
then learning): reprex_cnn_learning.py.
"""

import torch
from torch import nn

torch.manual_seed(1984)   # the convolution's starting weights are random

# ---------------------------------------------------------------------------
# 1. One small patch: 2 channels on a 5 x 5 window, a batch of one
# ---------------------------------------------------------------------------
# Elevation = the cell's number (1 to 25, row by row), valid = 1 except the
# top-left cell (a lake, say), as PatchDataset would give it
elevation = torch.arange(1.0, 26.0).reshape(5, 5)
valid = torch.ones(5, 5)
valid[0, 0] = 0
elevation[0, 0] = 0                          # missing cells are 0
patch = torch.stack([elevation, valid])[None]   # [None] adds the batch dimension
print(patch.shape)                           # (1 patch, 2 channels, 5, 5)

# ---------------------------------------------------------------------------
# 2. A convolution layer: learned focal() windows, summed over the channels
# ---------------------------------------------------------------------------
# 4 filters, each a 3 x 3 window of weights per input channel. Each filter
# makes one new map (a feature map), so 2 channels in -> 4 channels out.
# padding=1 adds a ring of 0 around the layer's input, so the output keeps
# the input's size (this is the layer's own padding, not the grid padding).
convolution = nn.Conv2d(in_channels=2, out_channels=4, kernel_size=3, padding=1)
print(convolution.weight.shape)              # (4 filters, 2 channels, 3, 3)
print(convolution.bias.shape)                # (4,): one constant per filter
print(sum(parameter.numel() for parameter in convolution.parameters()))   # 4 x 2 x 9 + 4 = 76 weights

feature_maps = convolution(patch)
print(feature_maps.shape)                    # (1, 4 feature maps, 5, 5)

# By hand: feature map 0 at the centre cell (2, 2) is the filter's weights
# times the 3 x 3 window around that cell, summed over both channels, plus
# the bias. In R: sum(w_elev * window_elev) + sum(w_valid * window_valid) + b,
# i.e. terra::focal() on each layer with its own weights, added up.
window = patch[0, :, 1:4, 1:4]               # both channels, rows 1-3, columns 1-3
by_hand = (convolution.weight[0] * window).sum() + convolution.bias[0]
print(by_hand.item(), feature_maps[0, 0, 2, 2].item())   # the same number
print(torch.isclose(by_hand, feature_maps[0, 0, 2, 2]).item())             # True

# ---------------------------------------------------------------------------
# 3. Padding and stride change the output size: the formula
# ---------------------------------------------------------------------------
# output size = (input + 2 x padding - kernel) // stride + 1, on a 15 x 15 patch
patch_15 = torch.rand(1, 2, 15, 15)
for padding, stride in [(0, 1), (1, 1), (1, 2)]:
    layer = nn.Conv2d(2, 4, kernel_size=3, padding=padding, stride=stride)
    by_formula = (15 + 2 * padding - 3) // stride + 1
    print(padding, stride, layer(patch_15).shape[-1], by_formula)
# 0 1 -> 13: no padding, the map loses one cell on each side
# 1 1 -> 15: padding 1 keeps the size
# 1 2 -> 8 : stride 2 visits every other cell, halving the map

# ---------------------------------------------------------------------------
# 4. Pooling works on the feature maps, not on the predictors
# ---------------------------------------------------------------------------
# 26 input channels (our 25 variables + valid) -> 32 feature maps -> pooled.
# Pooling keeps the number of maps and shrinks each one, like
# terra::aggregate(fact = 2, fun = "max") on every layer of a stack.
real_sized = torch.rand(1, 26, 15, 15)
after_convolution = nn.Conv2d(26, 32, kernel_size=3, padding=1)(real_sized)
after_pooling = nn.MaxPool2d(kernel_size=2, stride=2)(after_convolution)
print(real_sized.shape, after_convolution.shape, after_pooling.shape)
# (1, 26, 15, 15) -> (1, 32, 15, 15) -> (1, 32, 7, 7)

# ---------------------------------------------------------------------------
# 5. Where does the centre pixel go when a 15 x 15 map is pooled?
# ---------------------------------------------------------------------------
# A map whose value is each cell's position (0 to 224, row by row), so the
# pooled values say which cells won. The centre pixel is at row 7, column 7:
# position 7 x 15 + 7 = 112.
positions = torch.arange(225.0).reshape(1, 1, 15, 15)

# 2 x 2 pooling, stride 2: (15 - 2) // 2 + 1 = 7. 7 x 2 = 14 rows are
# covered, so row 14 and column 14 are dropped.
pooled_2 = nn.MaxPool2d(kernel_size=2, stride=2)(positions)
print(pooled_2[0, 0])                        # each value: the bottom-right cell of its 2 x 2 block
print(any(position % 15 == 14 or position >= 210 for position in pooled_2.ravel().tolist()))   # False: last row and column never used
# The middle pooled cell (3, 3) covers rows 6-7 and columns 6-7: the centre
# pixel sits in that block's bottom-right corner, not its middle, and the map
# keeps 7 rows above the centre (0-6) but only 6 below (8-13)
print(f"pooled row 3 covers rows {3 * 2} to {3 * 2 + 1}")

# 3 x 3 pooling, stride 3: (15 - 3) // 3 + 1 = 5. 5 x 3 = 15: every cell used.
pooled_3 = nn.MaxPool2d(kernel_size=3, stride=3)(positions)
print(pooled_3[0, 0])
# The middle pooled cell (2, 2) covers rows 6-8 and columns 6-8: the 3 x 3
# block centred on the pixel, with 7 rows kept on each side
print(f"pooled row 2 covers rows {2 * 3} to {2 * 3 + 2}")

# ---------------------------------------------------------------------------
# 6. Max or average: the summary function, as in terra::aggregate(fun = )
# ---------------------------------------------------------------------------
# On the middle 3 x 3 block (positions 96-98, 111-113, 126-128):
print(pooled_3[0, 0, 2, 2].item())                                          # max: 128
print(nn.AvgPool2d(kernel_size=3, stride=3)(positions)[0, 0, 2, 2].item())  # mean: 112, the centre

# ---------------------------------------------------------------------------
# 7. What reaches the dense layer: four ways to end the convolutions
# ---------------------------------------------------------------------------
# After the convolutions there are, say, 64 feature maps of 15 x 15. Flatten
# turns them into one long vector per patch for a dense layer of 128
# neurons, as in your course's networks. Its weights: inputs x 128 + 128.
channels, hidden_size = 64, 128
endings = {
    "no pooling, flatten":           channels * 15 * 15,
    "2 x 2 max pooling, flatten":    channels * 7 * 7,
    "3 x 3 max pooling, flatten":    channels * 5 * 5,
    "global average pooling":        channels,          # each map -> its mean: position is lost
}
for ending, inputs in endings.items():
    print(f"{ending:30s} {inputs:6d} inputs  {inputs * hidden_size + hidden_size:9,d} dense weights")
