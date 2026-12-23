"""U-Net: burn probability for every cell of a tile at once.

Contents
--------
- UNet             : an encoder that pools the tile down to see the landscape
                     around each cell, a decoder that scales it back up, and
                     skip connections that carry the fine detail across;
                     returns one raw logit per cell.
- convolution_pair : PatchCNN's block (3 x 3 convolution, batch norm, ReLU),
                     twice, as every level of the U-Net uses it.

How it differs from PatchCNN (models/cnn.py)
--------------------------------------------
- The same building block, used twice per level.
- Deeper: three 2 x 2 poolings (64 -> 32 -> 16 -> 8 cells across), so a
  cell in the middle of a 64-cell tile sees the whole tile (38 km each way),
  where PatchCNN sees 5 km.
- A decoder instead of the dense head: it scales the maps back up, level by
  level, to the tile's size, and a 1 x 1 convolution gives each cell its
  logit. PatchCNN's head gives one logit for the patch's centre pixel.
- Skip connections: each level's maps from the way down are stacked onto
  the decoder's maps at the same size. Pooling blurs where things are; the
  skip brings back the sharp version, so a cell's prediction keeps its own
  values as well as its surroundings'.

The by-hand versions: manual_zone/scratch/reprex_unet_layers.py (shapes,
pooling, bilinear upsampling worked through, the skip, how far a cell sees)
and reprex_unet_tiles.py (tiles, the loss mask, stitching). The plan and its
decisions: NOTES 2026-12-22, "U-Net: decisions and plan"; this is the
prototype's SmallUNet (prototype_unet_folds.py).

Shapes for a 64 x 64 tile, base_maps 16 and the real data's 100 channels
(data.yaml's 99 variables + valid):

    (tiles, 100, 64, 64)   tile, from TileDataset
    (tiles,  16, 64, 64)   level 1: two convolutions       -> kept for the skip
    (tiles,  32, 32, 32)   pool, level 2                   -> kept
    (tiles,  64, 16, 16)   pool, level 3                   -> kept
    (tiles, 128,  8,  8)   pool, the bottom (and dropout)
    (tiles,  64, 16, 16)   up: upsample, 1 x 1 convolution; with level 3's 64
                           maps stacked on, 128 -> two convolutions -> 64
    (tiles,  32, 32, 32)   up, with level 2's maps
    (tiles,  16, 64, 64)   up, with level 1's maps
    (tiles,   1, 64, 64)   1 x 1 convolution: one logit per cell

Like the other models, no sigmoid at the end: the loss applies it inside
(MaskedBCEWithLogitsLoss), and predict_probabilities when probabilities are needed.
"""

import torch
from torch import nn
from torch.nn import functional


def convolution_pair(in_maps, out_maps):
    """Two of PatchCNN's blocks in a row: (3 x 3 convolution, batch norm, ReLU) x 2.

    padding=1 keeps the map's size, so only the poolings change it. Two
    convolutions per level, as in the original U-Net (Ronneberger et al.
    2015, https://arxiv.org/abs/1505.04597): each cell then mixes a 5 x 5
    window at that level before the next pooling.
    """
    return nn.Sequential(
        nn.Conv2d(in_maps, out_maps, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_maps),   # each map rescaled over the batch, as in the CNN
        nn.ReLU(),
        nn.Conv2d(out_maps, out_maps, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_maps),
        nn.ReLU(),
    )


class UNet(nn.Module):
    """A U-Net with `levels` poolings: one logit per cell of the tile.

    Parameters
    ----------
    input_channels : variables + 1 (the valid channel), as for the CNN
    base_maps      : feature maps at the first level; each level down doubles
                     them (16 -> 32 -> 64 -> 128). The width: 16 gives
                     465,153 learned weights with 100 channels, 32 gives 1,827,329
    dropout        : share of whole feature maps switched off at the bottom
                     during training (Dropout2d: neighbouring cells of one map
                     are alike, so dropping single cells would hide little)
    levels         : poolings on the way down (and upsamplings on the way up);
                     a tile's side must be divisible by 2^levels (8 for 3)
    """

    def __init__(self, input_channels, base_maps, dropout, levels=3):
        super().__init__()
        self.levels = levels
        # Maps per level, like base_maps * 2^(0:levels) in R: 16, 32, 64, 128
        maps = [base_maps * 2 ** level for level in range(levels + 1)]

        # nn.ModuleList: a list of layers PyTorch knows about (their weights
        # are trained and saved); a plain Python list would hide them
        self.down = nn.ModuleList([
            convolution_pair(input_channels if level == 0 else maps[level - 1], maps[level])
            for level in range(levels)])
        self.bottom = nn.Sequential(convolution_pair(maps[levels - 1], maps[levels]), nn.Dropout2d(dropout))
        # Up, deepest level first. Bilinear upsampling has no weights (each
        # new cell a distance-weighted mean of the old ones); the 1 x 1
        # convolution after it learns how to mix the maps, and halves them
        # (decision D6: a transposed convolution can leave a checkerboard)
        self.up = nn.ModuleList([
            nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear"),
                          nn.Conv2d(maps[level + 1], maps[level], kernel_size=1))
            for level in reversed(range(levels))])
        # After the skip's maps are stacked on, twice the maps go in
        self.merge = nn.ModuleList([convolution_pair(2 * maps[level], maps[level])
                                    for level in reversed(range(levels))])
        # One logit per cell: a 1 x 1 convolution is a dense layer applied to
        # each cell's base_maps values on its own
        self.head = nn.Conv2d(base_maps, 1, kernel_size=1)

    def forward(self, tiles):
        """(tiles, channels, side, side) -> (tiles, 1, side, side): one logit per cell."""
        side = tiles.shape[-1]
        if tiles.shape[-2] != side or side % 2 ** self.levels:
            raise ValueError(f"Tiles of {tuple(tiles.shape[-2:])} cells, but a U-Net with {self.levels} "
                             f"poolings needs square tiles whose side divides by {2 ** self.levels}")
        kept = []
        for block in self.down:
            tiles = block(tiles)
            kept.append(tiles)                          # for the skip connection on the way up
            tiles = functional.max_pool2d(tiles, 2)     # halve: each 2 x 2 square -> its largest value
        tiles = self.bottom(tiles)
        # zip pairs each upsampling with its merge and the matching kept maps
        # (the deepest first), like purrr::pmap over three lists
        for upsample, merge, skip in zip(self.up, self.merge, reversed(kept)):
            # Stack the kept maps onto the upsampled ones along the map
            # dimension (dim=1), like c() of two raster stacks, then mix them
            tiles = merge(torch.cat([upsample(tiles), skip], dim=1))
        return self.head(tiles)
