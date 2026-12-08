"""Reprex: the centre + context CNN (rung 2 of the CNN ladder), on made-up patches.

Made-up numbers, so the outputs can be checked by hand. Run it line by line
with Shift+Enter, or all at once (a few seconds) with:
    pixi run python manual_zone/scratch/reprex_centre_context.py

Rung 2 keeps PatchCNN's two convolution blocks and changes only the head
(NOTES 2026-12-08, "CNN architecture: an ablation ladder"):

    PatchCNN (rung 3)         every pooled map, cell by cell (flatten) -> dense layer
    centre + context (rung 2) each map -> its mean (global average pooling),
                              plus the centre pixel's own values -> dense layer

So rung 2 is the MLP's input plus 64 learned summaries of the surroundings,
and it can't tell where in the patch a pattern sits. The building blocks
themselves (convolution, padding, pooling): reprex_cnn_layers.py. After
review, the class goes into models/cnn.py with its tests.
"""

import torch
from torch import nn

from edf_dnn.models.cnn import PatchCNN

torch.manual_seed(1984)   # the layers' starting weights are random

# ---------------------------------------------------------------------------
# 1. Global average pooling: each feature map -> its mean
# ---------------------------------------------------------------------------
# One made-up feature map of 3 x 3 cells (what block 2 leaves of a 9 x 9
# patch after its 3 x 3 max pooling); a batch of one patch, one map
feature_map = torch.tensor([[1.0, 2.0, 3.0],
                            [4.0, 5.0, 6.0],
                            [7.0, 8.0, 9.0]])[None, None]   # [None] adds a dimension: (1, 1, 3, 3)
print(feature_map.mean().item())                          # 5.0, like global(r, "mean") in terra

# Two ways to write it in PyTorch, with the same result. As layers, so it
# fits in nn.Sequential: AdaptiveAvgPool2d(1) averages each map down to
# 1 x 1, and Flatten drops the two size-1 dimensions. Or as a plain mean
# over the last two dimensions (rows and columns).
global_average = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
print(global_average(feature_map))          # tensor([[5.]]): (1 patch, 1 number per map)
print(feature_map.mean(dim=(2, 3)))         # the same

# ---------------------------------------------------------------------------
# 2. Position is lost: a pattern in a corner = the same pattern in the middle
# ---------------------------------------------------------------------------
# Say a feature map lights up (value 1) where block 2 found an old burn scar.
# The scar in the top-left corner, or in the middle cell (the 3 x 3 block
# around the centre pixel):
scar_in_corner = torch.zeros(1, 1, 3, 3)
scar_in_corner[0, 0, 0, 0] = 1
scar_in_middle = torch.zeros(1, 1, 3, 3)
scar_in_middle[0, 0, 1, 1] = 1

# Global average pooling gives 1/9 for both: it only knows how much scar
# the patch holds, not where
print(global_average(scar_in_corner).item(), global_average(scar_in_middle).item())   # 0.111 0.111

# Flatten (PatchCNN's head) keeps the 9 cells apart, so the dense layer gives
# each cell its own weight and can treat a scar at the centre differently.
# That is also what gives PatchCNN room to memorise "this pattern, in this
# spot" (NOTES 2026-12-08)
print(nn.Flatten()(scar_in_corner))         # the 1 in position 0
print(nn.Flatten()(scar_in_middle))         # the 1 in position 4

# ---------------------------------------------------------------------------
# 3. Why the centre pixel goes in on its own
# ---------------------------------------------------------------------------
# After global average pooling, the pixel being predicted is 1 of 81 cells
# in a 9 x 9 mean: the head would hardly know which pixel it is predicting.
# So the centre pixel's 26 values skip the convolutions and go straight to
# the dense layer. Its 25 predictors are exactly the MLP's input
# (test_one_cell_patch_is_the_mlp_input_plus_valid). Its valid value is always
# 1, since only pixels with data are predicted: a constant, harmless.
patch_size, channels = 9, 26                # 25 variables + the valid channel
patches = torch.rand(4, channels, patch_size, patch_size)   # a batch of 4 made-up patches
half = patch_size // 2                      # 4: the middle row and column, counted from 0
centre = patches[:, :, half, half]          # every channel at row 4, column 4
print(centre.shape)                         # (4 patches, 26 values)

# ---------------------------------------------------------------------------
# 4. The whole forward pass at patch 9, shape by shape
# ---------------------------------------------------------------------------
# The same two blocks as PatchCNN (models/cnn.py), so rungs 2 and 3 differ
# only in the head
block_1 = nn.Sequential(nn.Conv2d(channels, 32, kernel_size=3, padding=1),
                        nn.BatchNorm2d(32), nn.ReLU())
block_2 = nn.Sequential(nn.Conv2d(32, 64, kernel_size=3, padding=1),
                        nn.BatchNorm2d(64), nn.ReLU(),
                        nn.MaxPool2d(kernel_size=3, stride=3))
# The head as in PatchCNN, but with 64 + 26 = 90 inputs
hidden_size, dropout = 128, 0.1
head = nn.Sequential(nn.Linear(64 + channels, hidden_size), nn.ReLU(), nn.Dropout(dropout),
                     nn.Linear(hidden_size, 1))

feature_maps = block_1(patches)
print(feature_maps.shape)                   # (4, 32, 9, 9)
feature_maps = block_2(feature_maps)
print(feature_maps.shape)                   # (4, 64, 3, 3)
context = global_average(feature_maps)
print(context.shape)                        # (4, 64): one number per map
# torch.cat glues the two side by side along dimension 1, like
# cbind(context, centre) in R: per patch, 64 summaries then 26 own values
combined = torch.cat([context, centre], dim=1)
print(combined.shape)                       # (4, 90)
logits = head(combined)
print(logits.shape)                         # (4, 1): one logit per patch, as PatchCNN returns


# ---------------------------------------------------------------------------
# 5. Weight counts: by hand, then PyTorch's count
# ---------------------------------------------------------------------------
def count_weights(*parts):
    """Number of learned values in the given layers (pooling layers have none)."""
    return sum(parameter.numel() for part in parts for parameter in part.parameters())


# Blocks: convolution 26 x 32 x 3 x 3 + 32 biases, batch norm 32 scales + 32
# shifts, convolution 32 x 64 x 3 x 3 + 64, batch norm 64 + 64
blocks_by_hand = (26 * 32 * 9 + 32) + 2 * 32 + (32 * 64 * 9 + 64) + 2 * 64
# Head: 90 inputs x 128 + 128, then 128 x 1 + 1
head_by_hand = (90 * 128 + 128) + (128 + 1)
print(blocks_by_hand, count_weights(block_1, block_2))   # 26208 26208: the same as PatchCNN's blocks
print(head_by_hand, count_weights(head))                 # 11777 11777
print(blocks_by_hand + head_by_hand)                     # 37985, against PatchCNN's 100193 at patch 9

# ---------------------------------------------------------------------------
# 6. Larger patches: the same weights, unlike PatchCNN
# ---------------------------------------------------------------------------
# Global average pooling gives 64 numbers whatever the maps' size, so the
# same layers take any patch and the head keeps its 90 inputs. PatchCNN's
# flatten grows with the patch, and its first dense layer with it (74% of
# its weights at patch 9, 89% at 15). So rung 2 can test whether a wider
# view helps without also adding room to memorise (rung 4a)
for size in [9, 15, 21]:
    larger = torch.rand(4, channels, size, size)
    middle = size // 2
    larger_context = global_average(block_2(block_1(larger)))
    logits = head(torch.cat([larger_context, larger[:, :, middle, middle]], dim=1))
    print(size, tuple(logits.shape), count_weights(block_1, block_2, head),
          count_weights(PatchCNN(channels, size, hidden_size, dropout)))
# 9  (4, 1) 37985 100193
# 15 (4, 1) 37985 231265
# 21 (4, 1) 37985 427873

# ---------------------------------------------------------------------------
# 7. A choice for the class: keep block 2's max pooling?
# ---------------------------------------------------------------------------
# Global average pooling could work straight on block 2's 9 x 9 maps,
# without the 3 x 3 max pooling first. Pooling has no weights, so the count
# is the same either way; what changes is what gets averaged:
#   with the max pooling   the mean of 9 local maxima (the strongest response
#                          in each 3 x 3 block)
#   without it             the mean of all 81 cells
# Recommended: keep it, so the blocks are exactly PatchCNN's and rung 2 -> 3
# changes only the head. It keeps PatchCNN's rule too (patch odd and a
# multiple of 3): at patch 11 the max pooling makes 11 // 3 = 3 blocks and
# silently leaves out the last 2 rows and columns.
without_pool = block_2[:-1]                 # block 2 minus its last layer, like x[-length(x)] in R
print(global_average(without_pool(block_1(patches))).shape)      # (4, 64): the same shape
print(block_2(block_1(torch.rand(1, channels, 11, 11))).shape)   # (1, 64, 3, 3): 9 of 11 rows used
