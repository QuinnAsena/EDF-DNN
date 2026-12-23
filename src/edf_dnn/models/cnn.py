"""Patch CNNs: burn probability for the centre pixel of a patch.

Contents
--------
- PatchCNN          : two convolution blocks and one pooling step over a
                      patch, then the MLPs' dense head, returning one raw
                      logit per patch. Rung 3 of the CNN ladder.
- CentreContextCNN  : the same two blocks, then each feature map -> its mean
                      (global average pooling), side by side with the centre
                      pixel's own values, then the dense head. Rung 2.
- convolution_blocks: the two blocks both use, built in one place so the two
                      models differ only in their heads.

How they differ from each other and from the MLP
------------------------------------------------
All three end in the same dense head, the one-hidden-layer MLP's
(FeedforwardSingle): Linear -> ReLU -> dropout -> Linear -> one logit.
What differs is what that head is given:

- MLP (models/mlp.py): the pixel's own variables, nothing around it.
- CentreContextCNN: the pixel's own values (exactly the MLP's input, plus
  valid) and 64 numbers saying how strongly each learned pattern appears
  in the patch, but not where: each feature map is averaged to one
  number, and Flatten then only drops the two size-1 dimensions left.
  The CNN closest to the MLP: if the 64 summaries carry nothing, it
  should score about as the MLP does.
- PatchCNN: every pooled cell of every feature map (64 x 5 x 5 = 1,600
  for a 15 x 15 patch), flattened so each keeps its own weight in the
  head: it knows where in the patch a pattern sits (and can memorise
  places). The centre pixel is not given separately: its values reach
  the head only through the convolutions and the max pooling.

So each comparison asks one question (the ladder, NOTES 2026-12-08):
- CentreContextCNN vs MLP: does the neighbourhood help beyond the point?
- PatchCNN vs CentreContextCNN: does where things sit in the
  neighbourhood help beyond how much of each pattern there is? Both are
  CNNs, so this one is not "CNN vs MLP".

Shapes for a 15 x 15 patch with the real data's 100 channels (data.yaml's
99 variables + valid):

    (batch, 100, 15, 15)   patch, from PatchDataset
    (batch,  32, 15, 15)   block 1: convolution 3 x 3, batch norm, ReLU
    (batch,  64, 15, 15)   block 2: the same, on block 1's feature maps,
    (batch,  64,  5,  5)            then max pooling 3 x 3, stride 3

  PatchCNN:
    (batch, 1600)          flatten: 64 maps x 5 x 5 cells, one long vector
    (batch, hidden_size)   dense layer, ReLU, dropout
    (batch, 1)             one logit, as the MLPs return

  CentreContextCNN:
    (batch, 64)            global average pooling: each map -> its mean
    (batch, 164)           side by side with the centre pixel's 100 values
    (batch, hidden_size)   dense layer, ReLU, dropout
    (batch, 1)             one logit

Like the MLPs, no sigmoid at the end: BCEWithLogitsLoss applies it inside
the loss, and predict_probabilities when probabilities are needed.

The design and why: NOTES 2026-12-03 ("Patch CNN: design") and NOTES
2026-12-08 ("CNN architecture: an ablation ladder"). Each building block on
made-up numbers: manual_zone/scratch/reprex_cnn_layers.py, and for the
centre + context head, reprex_centre_context.py.
"""

import torch
from torch import nn

# Pooling window and step: blocks of 3 x 3 cells, side by side. On an odd
# patch size that is a multiple of 3, every cell is used and the middle
# block is the 3 x 3 around the centre pixel (reprex_cnn_layers.py, section 5)
POOL_SIZE = 3

# Feature maps per block: fixed for now, not searched (NOTES 2026-12-03)
FIRST_CHANNELS, SECOND_CHANNELS = 32, 64


def check_patch_size(patch_size):
    """Refuse a patch size the pooling can't centre on the pixel: it must be odd and a multiple of 3."""
    if patch_size % 2 == 0 or patch_size % POOL_SIZE != 0:
        raise ValueError(f"patch_size must be odd and a multiple of {POOL_SIZE} "
                         f"(9, 15, 21, 27, ...), so the pooling is centred on the "
                         f"pixel; got {patch_size}")


def check_patch_shape(patches, patch_size):
    """Refuse a batch whose patches aren't patch_size x patch_size.

    Without this, a 10 x 10 patch would run through a model built for 9 x 9
    (the convolutions and pooling accept any size up to the head) with its
    centre one cell off, and nothing would say so.
    """
    if tuple(patches.shape[-2:]) != (patch_size, patch_size):
        raise ValueError(f"Patches of {tuple(patches.shape[-2:])} cells, but the model was built "
                         f"for {patch_size} x {patch_size}")


def convolution_blocks(input_channels):
    """The two convolution blocks both CNNs start with, as (block_1, block_2).

    Built here once, so PatchCNN and CentreContextCNN have exactly the same
    blocks and a comparison between them changes only the head.
    """
    # nn.Sequential chains layers: the output of each is the input of the
    # next, like a pipe (|>) in R
    block_1 = nn.Sequential(
        # 32 filters, each a learned 3 x 3 focal window over all input
        # channels: a weighted sum across channels, plus a bias.
        # padding=1 keeps the map at patch_size x patch_size, so the
        # centre pixel stays in the middle
        nn.Conv2d(input_channels, FIRST_CHANNELS, kernel_size=3, padding=1),
        # Batch normalisation: rescale each feature map to mean 0 and sd 1
        # over the batch, then a learned scale and shift. Keeps the values
        # in a steady range from layer to layer, so training is smoother.
        # In evaluation mode it uses averages kept from training instead.
        nn.BatchNorm2d(FIRST_CHANNELS),
        nn.ReLU(),   # the bend: max(0, x), as in the MLPs
    )
    block_2 = nn.Sequential(
        # The same on block 1's feature maps: combinations of patterns,
        # over a wider area (each cell now depends on a 5 x 5 window)
        nn.Conv2d(FIRST_CHANNELS, SECOND_CHANNELS, kernel_size=3, padding=1),
        nn.BatchNorm2d(SECOND_CHANNELS),
        nn.ReLU(),
        # Keep the largest value of each 3 x 3 block of every feature map,
        # like terra::aggregate(fact = 3, fun = "max"): 15 x 15 -> 5 x 5
        nn.MaxPool2d(kernel_size=POOL_SIZE, stride=POOL_SIZE),
    )
    return block_1, block_2


class PatchCNN(nn.Module):
    """Convolutions over the patch, then a dense head: one logit per patch.

    Parameters
    ----------
    input_channels : channels of the patch: the variables plus the valid channel
    patch_size     : width of the patch in cells: odd and a multiple of 3
                     (9, 15, 21, 27, ...)
    hidden_size    : neurons in the dense layer, as for the MLPs
    dropout        : share of the dense layer's neurons switched off on each
                     training pass, as for the MLPs
    """

    def __init__(self, input_channels, patch_size, hidden_size, dropout):
        super().__init__()   # sets up the PyTorch machinery (weight tracking etc.)
        check_patch_size(patch_size)
        self.patch_size = patch_size
        self.block_1, self.block_2 = convolution_blocks(input_channels)

        # Flatten lines up every value of every pooled map into one vector
        # per patch, like as.vector(). It keeps position: each of the 5 x 5
        # blocks gets its own weights in the dense layer, so the network can
        # weigh the middle block (the centre pixel's) differently from the edges
        pooled_size = patch_size // POOL_SIZE
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(SECOND_CHANNELS * pooled_size * pooled_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),   # off automatically in evaluation mode
            nn.Linear(hidden_size, 1),
        )

    def forward(self, patches):
        # forward() is what model(patches) runs: from the patch to one logit
        check_patch_shape(patches, self.patch_size)
        feature_maps = self.block_1(patches)        # (batch, 32, P, P)
        feature_maps = self.block_2(feature_maps)   # (batch, 64, P / 3, P / 3)
        # A raw logit, no sigmoid: BCEWithLogitsLoss applies the sigmoid inside the
        # loss, and predict_probabilities when probabilities are needed
        return self.head(feature_maps)              # (batch, 1)


class CentreContextCNN(nn.Module):
    """The centre pixel plus a position-blind summary of its surroundings: one logit per patch.

    PatchCNN's two blocks, then each feature map is replaced by its mean
    (global average pooling): 64 numbers saying how strongly each learned
    pattern is present in the patch, but not where. The centre pixel's own
    values skip the convolutions and join them, since in a 9 x 9 mean the
    pixel being predicted would be only 1 of 81 cells. So the head sees the
    MLP's input (plus valid, always 1 at the centre) and 64 summaries of the
    surroundings. Rung 2 of the CNN ladder (NOTES 2026-12-08).

    Parameters
    ----------
    As PatchCNN, so run.py builds either the same way. The weights don't
    depend on patch_size (68,769 at hidden 128 and 100 channels, at any
    size); it is only checked, odd and a multiple of 3, because block 2's
    max pooling would otherwise leave out the last rows and columns.
    """

    def __init__(self, input_channels, patch_size, hidden_size, dropout):
        super().__init__()
        check_patch_size(patch_size)
        self.patch_size = patch_size
        self.block_1, self.block_2 = convolution_blocks(input_channels)

        # Each feature map -> its mean, like global(r, "mean") on every layer
        # in terra: AdaptiveAvgPool2d(1) averages each map down to 1 x 1, then
        # Flatten drops those two size-1 dimensions: (batch, 64)
        self.global_average = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())

        # The dense head as in PatchCNN, with 64 summaries + the centre's own
        # values as inputs (164 for the real data's 100 channels), whatever
        # the patch size
        self.head = nn.Sequential(
            nn.Linear(SECOND_CHANNELS + input_channels, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, patches):
        check_patch_shape(patches, self.patch_size)
        feature_maps = self.block_2(self.block_1(patches))   # (batch, 64, P / 3, P / 3)
        context = self.global_average(feature_maps)           # (batch, 64)
        # The centre pixel's values: every channel at the middle row and
        # column. Taken from the patch itself, so it is the true middle of
        # whatever was passed in
        middle = patches.shape[-1] // 2
        centre = patches[:, :, middle, middle]                # (batch, channels)
        # Side by side, like cbind(context, centre) in R: (batch, 64 + channels)
        # A raw logit, no sigmoid: BCEWithLogitsLoss applies the sigmoid inside the
        # loss, and predict_probabilities when probabilities are needed
        return self.head(torch.cat([context, centre], dim=1))   # (batch, 1)
