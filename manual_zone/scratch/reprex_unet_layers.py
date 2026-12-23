"""Reprex: a U-Net's layers on made-up numbers: down, up, the skip, and how far one output sees.

Run it line by line with Shift+Enter, or all at once (a few seconds, CPU) with:
    pixi run python manual_zone/scratch/reprex_unet_layers.py

The convolution block is PatchCNN's (3 x 3 convolution, batch norm, ReLU;
reprex_cnn_layers.py), used twice per level. New here: 2 x 2 pooling on the
way down, upsampling on the way up, the skip connection that joins them, and
a head that gives one logit per cell instead of one per patch.

In R: max pooling is terra::aggregate(r, fact = 2, fun = "max"); upsampling
is terra::disagg(r, fact = 2) (method = "near" or "bilinear").

U-Net plan: NOTES 2026-12-22, decisions D1 (tile size), D2 (depth and width)
and D6 (upsampling).
"""

import torch
from torch import nn
from torch.nn import functional

torch.manual_seed(1984)

# ---------------------------------------------------------------------------
# 1. Down: 2 x 2 max pooling halves the map
# ---------------------------------------------------------------------------
# Each 2 x 2 square of cells becomes one cell holding its largest value.
# Shape (batch, channels, rows, columns), as for the CNN
feature_map = torch.tensor([[1., 2., 5., 6.],
                            [3., 4., 7., 8.],
                            [9., 10., 13., 14.],
                            [11., 12., 15., 16.]]).reshape(1, 1, 4, 4)
pooled = functional.max_pool2d(feature_map, kernel_size=2)
print(pooled[0, 0])                            # [[4, 8], [12, 16]]: the largest of each square
# Three poolings take a 64-cell tile to 8 x 8: each cell then summarises 8 x 8
# cells (9.6 km), and the convolutions there combine those summaries over
# most of the tile

# ---------------------------------------------------------------------------
# 2. Up: upsampling doubles the map again
# ---------------------------------------------------------------------------
small = torch.tensor([[1., 2.],
                      [3., 4.]]).reshape(1, 1, 2, 2)
# Nearest: each cell copied into a 2 x 2 square (terra::disagg's default)
print(functional.interpolate(small, scale_factor=2, mode="nearest")[0, 0])
# Bilinear: each new cell a distance-weighted mean of the nearest old ones,
# so the map comes out smooth (disagg(method = "bilinear"))
bilinear = functional.interpolate(small, scale_factor=2, mode="bilinear")[0, 0]
print(bilinear)
# By hand for new cell (1, 1): its centre sits a quarter of an old cell
# from old cell (0, 0) towards (1, 1), so the weights are 3/4 and 1/4 in each
# direction: 0.75 x 0.75 on 1, 0.75 x 0.25 on 2 and on 3, 0.25 x 0.25 on 4
print(0.5625 * 1 + 0.1875 * 2 + 0.1875 * 3 + 0.0625 * 4, bilinear[1, 1].item())   # 1.75 1.75
# Upsampling has no weights; a 1 x 1 convolution after it learns how to mix
# the channels (and halves their number, 32 -> 16 below). The alternative, a
# transposed convolution, learns the upsampling itself, but can leave a
# checkerboard pattern on the map (D6)

# ---------------------------------------------------------------------------
# 3. The skip: the encoder's maps stacked onto the decoder's
# ---------------------------------------------------------------------------
# On the way down, each level's maps are kept before pooling. On the way up,
# the upsampled maps from below are stacked with them, channel on channel
# (like c() on two lists of layers, or c(r1, r2) for SpatRasters), and a
# convolution block mixes the two. The maps from below know the wider
# landscape; the kept maps know the fine detail that pooling threw away
kept = torch.randn(1, 16, 8, 8)                # level 1 on the way down: 16 maps at 8 x 8
from_below = torch.randn(1, 32, 4, 4)          # level 2: 32 maps at 4 x 4
upsample = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear"), nn.Conv2d(32, 16, kernel_size=1))
joined = torch.cat([upsample(from_below), kept], dim=1)   # dim=1: the channels
print(joined.shape)                            # (1, 32, 8, 8): 16 from below + 16 kept

# ---------------------------------------------------------------------------
# 4. The whole U-Net on a made-up 64 x 64 tile
# ---------------------------------------------------------------------------


def convolution_block(in_maps, out_maps):
    """PatchCNN's block, twice: (3 x 3 convolution, batch norm, ReLU) x 2; padding keeps the size."""
    return nn.Sequential(nn.Conv2d(in_maps, out_maps, 3, padding=1), nn.BatchNorm2d(out_maps), nn.ReLU(),
                         nn.Conv2d(out_maps, out_maps, 3, padding=1), nn.BatchNorm2d(out_maps), nn.ReLU())


class SmallUNet(nn.Module):
    """levels poolings down and as many upsamplings up; maps double at each level down from base_maps."""

    def __init__(self, input_channels, base_maps=16, levels=3, dropout=0.1):
        super().__init__()
        maps = [base_maps * 2 ** level for level in range(levels + 1)]   # 16, 32, 64, 128
        # nn.ModuleList: a list of layers PyTorch can see (and so train)
        self.down = nn.ModuleList([convolution_block(input_channels if level == 0 else maps[level - 1], maps[level])
                                   for level in range(levels)])
        # The bottom: the widest view. Dropout here (whole maps, Dropout2d) is
        # the U-Net's counterpart of the MLP's and CNN's dropout (D7)
        self.bottom = nn.Sequential(convolution_block(maps[levels - 1], maps[levels]), nn.Dropout2d(dropout))
        self.up = nn.ModuleList([nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear"),
                                               nn.Conv2d(maps[level + 1], maps[level], kernel_size=1))
                                 for level in reversed(range(levels))])
        self.merge = nn.ModuleList([convolution_block(2 * maps[level], maps[level])
                                    for level in reversed(range(levels))])
        # The head: a 1 x 1 convolution, one logit per cell (PatchCNN: flatten + dense, one per patch)
        self.head = nn.Conv2d(base_maps, 1, kernel_size=1)

    def forward(self, tiles):
        kept = []
        for block in self.down:
            tiles = block(tiles)
            kept.append(tiles)                 # for the skip
            tiles = functional.max_pool2d(tiles, 2)
        tiles = self.bottom(tiles)
        for upsample, merge, skip in zip(self.up, self.merge, reversed(kept)):
            tiles = merge(torch.cat([upsample(tiles), skip], dim=1))
        return self.head(tiles)                # (batch, 1, rows, columns)


channels = 90                                  # the real data's 89 variables + the valid channel
unet = SmallUNet(channels)
# Print each level's output shape as a made-up tile passes through, like the
# CNN reprex. A hook is a function PyTorch calls after a layer runs; removed
# afterwards, so later passes stay quiet
hooks = [block.register_forward_hook(lambda module, inputs, output, name=name, level=level:
                                     print(f"{name} {level}: {tuple(output.shape)}"))
         for name, part in [("down", unet.down), ("bottom", [unet.bottom]), ("merge", unet.merge)]
         for level, block in enumerate(part)]
unet.eval()                                    # batch norm and dropout in evaluation mode
logits = unet(torch.randn(1, channels, 64, 64))
# down 0: 16 maps at 64 x 64 ... bottom: 128 maps at 8 x 8 ... merge 2: 16 maps at 64 x 64
for hook in hooks:
    hook.remove()
print(logits.shape)                            # (1, 1, 64, 64): one logit per cell of the tile
# Weights per part: most sit at the bottom and next to it, where the maps are many
for name, part in [("down", unet.down), ("bottom", unet.bottom), ("up", unet.up), ("merge", unet.merge),
                   ("head", unet.head)]:
    print(name, sum(weight.numel() for weight in part.parameters()))
print("all", sum(weight.numel() for weight in unet.parameters()))   # 463,713; PatchCNN: 118,625

# ---------------------------------------------------------------------------
# 5. How far one output sees (its receptive field)
# ---------------------------------------------------------------------------
# Which input cells can move one output cell? Ask the network: the gradient
# of that output with respect to every input cell is 0 for the cells it
# can't see. Each 3 x 3 convolution widens the view by one cell on each side
# at its level, and a cell at a deeper level stands for 2, 4 or 8 cells
for levels in (1, 2, 3):
    network = SmallUNet(channels, levels=levels).eval()
    tile = torch.randn(1, channels, 128, 128, requires_grad=True)   # bigger than the view, so nothing is cut
    network(tile)[0, 0, 64, 64].backward()     # the gradient of one output cell, at the centre
    seen = tile.grad.abs().sum(dim=(0, 1)) > 0  # (128, 128): True where an input cell matters
    rows, columns = seen.nonzero(as_tuple=True)
    print(f"{levels} pooling(s): one output sees {rows.max() - rows.min() + 1} x "
          f"{columns.max() - columns.min() + 1} input cells")
# With 3 poolings it is 108 x 108 cells: more than a 64-cell tile. So the
# tile's size, not the network, sets how far a pixel sees (D1). A cell at the
# tile's corner sees only the part of that view inside the tile
tile = torch.randn(1, channels, 64, 64, requires_grad=True)
unet(tile)[0, 0, 0, 0].backward()
seen = tile.grad.abs().sum(dim=(0, 1)) > 0
print(seen.sum().item(), "of", 64 * 64, "cells move the corner's output")   # a quarter of its view
# Hence the stitching (reprex_unet_tiles.py, section 6): every pixel is taken
# from the tile where it sits most centrally

# ---------------------------------------------------------------------------
# 6. The masked loss: a masked cell's label never moves the weights
# ---------------------------------------------------------------------------
# reprex_unet_tiles.py showed the loss doesn't change; here the gradients,
# which are what training follows, on a made-up tile and labels
tile = torch.randn(2, channels, 64, 64)
labels = (torch.rand(2, 64, 64) < 0.17).float()
mask = torch.zeros(2, 64, 64)
mask[:, :, :20] = 1                            # only the left 20 columns are training pixels


def gradients_after(labels):
    unet.train()
    unet.zero_grad()
    torch.manual_seed(1)                       # the same dropout both times
    per_cell = functional.binary_cross_entropy_with_logits(unet(tile)[:, 0], labels, reduction="none")
    ((per_cell * mask).sum() / mask.sum()).backward()
    return [weight.grad.clone() for weight in unet.parameters()]


original = gradients_after(labels)
masked_flipped = torch.where(mask.bool(), labels, 1 - labels)       # every masked label flipped
counted_flipped = labels.clone()
counted_flipped[0, 10, 10] = 1 - counted_flipped[0, 10, 10]         # one counted label flipped
print(all(torch.allclose(a, b) for a, b in zip(original, gradients_after(masked_flipped))))    # True: no effect
print(all(torch.allclose(a, b) for a, b in zip(original, gradients_after(counted_flipped))))   # False: it counts
