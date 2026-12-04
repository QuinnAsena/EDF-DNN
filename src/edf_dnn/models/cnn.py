"""Patch CNN: burn probability for the centre pixel of a patch.

Contents
--------
- PatchCNN : two convolution blocks and one pooling step over a patch, then
             the MLPs' dense head, returning one raw logit per patch.

Shapes for a 15 x 15 patch with our 26 channels (25 variables + valid):

    (batch, 26, 15, 15)    patch, from PatchDataset
    (batch, 32, 15, 15)    block 1: convolution 3 x 3, batch norm, ReLU
    (batch, 64, 15, 15)    block 2: the same, on block 1's feature maps,
    (batch, 64,  5,  5)             then max pooling 3 x 3, stride 3
    (batch, 1600)          flatten: 64 maps x 5 x 5 cells, one long vector
    (batch, hidden_size)   dense layer, ReLU, dropout
    (batch, 1)             one logit, as the MLPs return

Like the MLPs, no sigmoid at the end: BCEWithLogitsLoss applies it inside
the loss, and predict_probabilities when probabilities are needed.

The design and why: NOTES 2026-12-03 ("Patch CNN: design"). Each building
block on made-up numbers: manual_zone/scratch/reprex_cnn_layers.py.
"""

from torch import nn

# Pooling window and step: blocks of 3 x 3 cells, side by side. On an odd
# patch size that is a multiple of 3, every cell is used and the middle
# block is the 3 x 3 around the centre pixel (reprex_cnn_layers.py, section 5)
POOL_SIZE = 3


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
        if patch_size % 2 == 0 or patch_size % POOL_SIZE != 0:
            raise ValueError(f"patch_size must be odd and a multiple of {POOL_SIZE} "
                             f"(9, 15, 21, 27, ...), so the pooling is centred on the "
                             f"pixel; got {patch_size}")

        # Feature maps per block: fixed for now, not searched (NOTES 2026-12-03)
        first_channels, second_channels = 32, 64

        # nn.Sequential chains layers: the output of each is the input of the
        # next, like a pipe (|>) in R
        self.block_1 = nn.Sequential(
            # 32 filters, each a learned 3 x 3 focal window over all input
            # channels: a weighted sum across channels, plus a bias.
            # padding=1 keeps the map at patch_size x patch_size, so the
            # centre pixel stays in the middle
            nn.Conv2d(input_channels, first_channels, kernel_size=3, padding=1),
            # Batch normalisation: rescale each feature map to mean 0 and sd 1
            # over the batch, then a learned scale and shift. Keeps the values
            # in a steady range from layer to layer, so training is smoother.
            # In evaluation mode it uses averages kept from training instead.
            nn.BatchNorm2d(first_channels),
            nn.ReLU(),   # the bend: max(0, x), as in the MLPs
        )
        self.block_2 = nn.Sequential(
            # The same on block 1's feature maps: combinations of patterns,
            # over a wider area (each cell now depends on a 5 x 5 window)
            nn.Conv2d(first_channels, second_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(second_channels),
            nn.ReLU(),
            # Keep the largest value of each 3 x 3 block of every feature map,
            # like terra::aggregate(fact = 3, fun = "max"): 15 x 15 -> 5 x 5
            nn.MaxPool2d(kernel_size=POOL_SIZE, stride=POOL_SIZE),
        )

        # Flatten lines up every value of every pooled map into one vector
        # per patch, like as.vector(). It keeps position: each of the 5 x 5
        # blocks gets its own weights in the dense layer, so the network can
        # weigh the middle block (the centre pixel's) differently from the edges
        pooled_size = patch_size // POOL_SIZE
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(second_channels * pooled_size * pooled_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),   # off automatically in evaluation mode
            nn.Linear(hidden_size, 1),
        )

    def forward(self, patches):
        # forward() is what model(patches) runs: from the patch to one logit
        feature_maps = self.block_1(patches)        # (batch, 32, P, P)
        feature_maps = self.block_2(feature_maps)   # (batch, 64, P / 3, P / 3)
        return self.head(feature_maps)              # (batch, 1)
