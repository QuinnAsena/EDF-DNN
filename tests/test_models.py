"""Tests for edf_dnn.models: the MLPs and the patch CNNs return one logit per sample, the U-Net one per
cell of its tile; all are found by name.

Run with:  pixi run test
"""

import pandas as pd
import pytest
import torch
from sklearn.preprocessing import MinMaxScaler

from edf_dnn.data.batching import PatchDataset, batch_loader, table_to_grid
from edf_dnn.models import get_architecture
from edf_dnn.models.cnn import CentreContextCNN, PatchCNN
from edf_dnn.models.mlp import FeedforwardSingle, FeedforwardTapered, FeedforwardTwo
from edf_dnn.models.unet import UNet
from edf_dnn.train.loop import predict_probabilities, train_one_epoch


@pytest.mark.parametrize("architecture", [FeedforwardSingle, FeedforwardTwo, FeedforwardTapered])
def test_one_logit_per_pixel(architecture):
    # The shared constructor run.py relies on: (input_size, hidden_size, dropout)
    model = architecture(input_size=25, hidden_size=16, dropout=0.1)
    batch = torch.rand(7, 25)   # 7 pixels, 25 predictors

    logits = model(batch)

    assert logits.shape == (7, 1)


def test_tapered_second_layer_is_half_as_wide():
    model = FeedforwardTapered(input_size=25, hidden_size=16, dropout=0.1)

    assert model.first_hidden_layer.out_features == 16
    assert model.second_hidden_layer.out_features == 8


def test_architectures_are_found_by_name():
    # The configs say e.g. `architecture: FeedforwardTwo`; run.py looks the class up by that name
    assert get_architecture("FeedforwardSingle") is FeedforwardSingle
    assert get_architecture("FeedforwardTwo") is FeedforwardTwo
    assert get_architecture("FeedforwardTapered") is FeedforwardTapered
    assert get_architecture("PatchCNN") is PatchCNN
    assert get_architecture("CentreContextCNN") is CentreContextCNN
    # A typo gives an error that lists the valid names
    with pytest.raises(ValueError, match="FeedforwardTwo"):
        get_architecture("FeedForwardTwo")


# ---------------------------------------------------------------------------
# Patch CNNs: PatchCNN, then (own section below) CentreContextCNN. The tests
# parametrized over both architectures check what the two share.
# ---------------------------------------------------------------------------
BOTH_CNNS = [PatchCNN, CentreContextCNN]


def make_cnn(patch_size=15, input_channels=26, architecture=PatchCNN):
    # 26 channels: a small made-up count (the real data have 100: 99 variables + valid)
    torch.manual_seed(1984)
    return architecture(input_channels=input_channels, patch_size=patch_size, hidden_size=128, dropout=0.1)


@pytest.mark.parametrize("architecture", BOTH_CNNS)
@pytest.mark.parametrize("patch_size", [9, 15, 21])
def test_cnn_gives_one_logit_per_patch(patch_size, architecture):
    patches = torch.rand(7, 26, patch_size, patch_size)   # 7 patches, as PatchDataset gives them

    assert make_cnn(patch_size, architecture=architecture)(patches).shape == (7, 1)


def test_patch_cnn_shapes_block_by_block():
    model = make_cnn(15)
    patches = torch.rand(4, 26, 15, 15)

    after_block_1 = model.block_1(patches)
    after_block_2 = model.block_2(after_block_1)

    assert after_block_1.shape == (4, 32, 15, 15)    # padding 1 keeps 15 x 15
    assert after_block_2.shape == (4, 64, 5, 5)      # pooling 3 x 3, stride 3: 15 -> 5


def test_patch_cnn_layers_in_the_agreed_order():
    # The design in NOTES 2026-12-03, layer by layer. A missing ReLU would
    # still train (max pooling bends too), so only this test would notice it.
    model = make_cnn(15)

    assert [type(layer) for layer in model.block_1] == [torch.nn.Conv2d, torch.nn.BatchNorm2d, torch.nn.ReLU]
    assert [type(layer) for layer in model.block_2] == [torch.nn.Conv2d, torch.nn.BatchNorm2d, torch.nn.ReLU,
                                                         torch.nn.MaxPool2d]
    assert [type(layer) for layer in model.head] == [torch.nn.Flatten, torch.nn.Linear, torch.nn.ReLU,
                                                      torch.nn.Dropout, torch.nn.Linear]


@pytest.mark.parametrize("patch_size, pooled_size", [(9, 3), (15, 5), (21, 7)])
def test_patch_cnn_weight_count_by_hand(patch_size, pooled_size):
    by_hand = (
        26 * 32 * 3 * 3 + 32                       # block 1 convolution: 32 filters of 26 x 3 x 3, + 32 biases
        + 2 * 32                                   # its batch norm: a scale and a shift per map
        + 32 * 64 * 3 * 3 + 64                     # block 2 convolution
        + 2 * 64                                   # its batch norm
        + 64 * pooled_size * pooled_size * 128 + 128   # dense layer: flattened maps -> 128 neurons
        + 128 + 1                                  # output: 128 weights + 1 bias
    )

    model = make_cnn(patch_size)

    assert sum(parameter.numel() for parameter in model.parameters()) == by_hand
    # 15 x 15: 231,265 weights (the two-layer MLP with 256 neurons has 72,705)


@pytest.mark.parametrize("architecture", BOTH_CNNS)
@pytest.mark.parametrize("patch_size", [12, 13, 14])
def test_cnn_refuses_sizes_the_pooling_cannot_centre(patch_size, architecture):
    # 12 and 14 are even (no centre pixel); 13 is odd but 13 // 3 = 4 blocks
    # would leave the last cell out and the pixel off the middle block
    with pytest.raises(ValueError, match="odd and a multiple of 3"):
        make_cnn(patch_size, architecture=architecture)


@pytest.mark.parametrize("architecture", BOTH_CNNS)
def test_every_cell_of_the_patch_reaches_the_logit(architecture):
    # The gradient of the logits with respect to the input says which cells
    # the output depends on: non-zero for every cell of the 15 x 15 window
    # means nothing is cut off (e.g. by pooling that drops a row)
    model = make_cnn(15, architecture=architecture)
    model.eval()                                        # dropout off
    patches = torch.rand(8, 26, 15, 15, requires_grad=True)

    model(patches).sum().backward()

    influence = patches.grad.abs().sum(dim=(0, 1))      # one value per cell, over patches and channels
    assert influence.shape == (15, 15)
    assert bool((influence > 0).all())


@pytest.mark.parametrize("architecture", BOTH_CNNS)
def test_every_weight_gets_a_gradient(architecture):
    # One training step's gradients reach every layer: none is disconnected
    model = make_cnn(15, architecture=architecture)
    patches, labels = torch.rand(8, 26, 15, 15), torch.tensor([0.0, 1.0] * 4)

    loss = torch.nn.BCEWithLogitsLoss()(model(patches).squeeze(1), labels)
    loss.backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name


@pytest.mark.parametrize("architecture", BOTH_CNNS)
def test_cnn_runs_in_the_training_loop(architecture):
    # The reprex grid (5 x 6, elevation = cell_id, cells divisible by 3
    # burned), through table_to_grid, PatchDataset and batch_loader, into the
    # same training loop the MLPs use: nothing in it changes for the CNNs
    table = pd.DataFrame({"cell_id": [cell for cell in range(1, 31) if cell not in [6, 12, 15]]})
    table["elevation"] = table["cell_id"] * 1.0
    table["burned01"] = (table["cell_id"] % 3 == 0).astype(float)
    scaler = MinMaxScaler().fit(table[["elevation"]])
    dataset = PatchDataset(table_to_grid(table, ["elevation"], scaler, (5, 6)), table, patch_size=9)
    model = make_cnn(patch_size=9, input_channels=2, architecture=architecture)   # elevation + valid
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_function = torch.nn.BCEWithLogitsLoss()
    training_loader = batch_loader(dataset, batch_size=8, shuffle=True)

    losses = [train_one_epoch(model, training_loader, loss_function, optimizer, "cpu")
              for _ in range(30)]
    predictions = predict_probabilities(model, batch_loader(dataset, batch_size=8, shuffle=False), "cpu")

    assert losses[-1] < losses[0] / 2                   # it learns: the loss at least halves
    assert predictions["cell_id"].tolist() == table["cell_id"].tolist()
    assert predictions["label"].tolist() == table["burned01"].tolist()
    assert predictions["probability"].between(0, 1).all()


# ---------------------------------------------------------------------------
# CentreContextCNN (rung 2 of the CNN ladder, NOTES 2026-12-08)
# ---------------------------------------------------------------------------
def test_centre_context_has_the_same_blocks_as_patch_cnn():
    # The ladder's premise: rungs 2 and 3 differ only in the head. Same
    # layers, same weight shapes, and from the same seed the same starting
    # weights (the blocks are built first in both)
    patch_cnn = make_cnn(15, architecture=PatchCNN)
    centre_context = make_cnn(15, architecture=CentreContextCNN)

    for block in ["block_1", "block_2"]:
        # Layer by layer (max pooling has no weights, so only this would notice it missing)
        assert ([type(layer) for layer in getattr(patch_cnn, block)]
                == [type(layer) for layer in getattr(centre_context, block)])
        patch_weights = getattr(patch_cnn, block).state_dict()
        centre_weights = getattr(centre_context, block).state_dict()
        assert patch_weights.keys() == centre_weights.keys()
        for name in patch_weights:
            assert torch.equal(patch_weights[name], centre_weights[name]), (block, name)


def test_centre_context_head_in_the_agreed_order():
    model = make_cnn(15, architecture=CentreContextCNN)

    assert [type(layer) for layer in model.global_average] == [torch.nn.AdaptiveAvgPool2d, torch.nn.Flatten]
    assert [type(layer) for layer in model.head] == [torch.nn.Linear, torch.nn.ReLU, torch.nn.Dropout,
                                                      torch.nn.Linear]


@pytest.mark.parametrize("patch_size", [9, 15, 21])
def test_centre_context_weight_count_by_hand_at_any_patch_size(patch_size):
    by_hand = (
        26 * 32 * 3 * 3 + 32 + 2 * 32              # block 1: convolution and batch norm, as PatchCNN
        + 32 * 64 * 3 * 3 + 64 + 2 * 64            # block 2: the same
        + (64 + 26) * 128 + 128                    # dense layer: 64 map means + the centre's 26 values
        + 128 + 1                                  # output
    )

    model = make_cnn(patch_size, architecture=CentreContextCNN)

    # 37,985 whatever the patch size: global average pooling gives 64 numbers
    # from maps of any size (PatchCNN: 100,193 at 9, 231,265 at 15)
    assert sum(parameter.numel() for parameter in model.parameters()) == by_hand == 37_985


def test_centre_pixel_goes_straight_to_the_head():
    # Switch the convolutions off (all their weights and biases 0), so the
    # map means are 0 whatever the patch holds: then only the centre pixel's
    # own values can move the logit. Evaluation mode, so batch norm uses its
    # starting averages (mean 0, variance 1) and dropout is off.
    model = make_cnn(9, architecture=CentreContextCNN)
    model.eval()
    with torch.no_grad():
        for block in [model.block_1, model.block_2]:
            block[0].weight.zero_()
            block[0].bias.zero_()
    empty = torch.zeros(1, 26, 9, 9)
    one_at_centre, one_next_to_it = empty.clone(), empty.clone()
    one_at_centre[0, :, 4, 4] = 1                 # row 4, column 4: the middle of 0-8
    one_next_to_it[0, :, 4, 5] = 1

    # A neighbour changes nothing; the centre pixel does (a centre taken one
    # cell off, or left out of the head, fails one of the two)
    assert torch.equal(model(one_next_to_it), model(empty))
    assert not torch.equal(model(one_at_centre), model(empty))


@pytest.mark.parametrize("architecture", [PatchCNN, CentreContextCNN])
def test_cnns_refuse_patches_of_the_wrong_size(architecture):
    # Built for 9 x 9: a 10 x 10 patch would run with its centre one cell off
    model = make_cnn(patch_size=9, architecture=architecture)

    with pytest.raises(ValueError, match="built for 9 x 9"):
        model(torch.zeros(2, 26, 10, 10))
    assert model(torch.zeros(2, 26, 9, 9)).shape == (2, 1)


# ---------------------------------------------------------------------------
# The U-Net
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("side", [16, 32, 64])
def test_unet_gives_one_logit_per_cell_of_the_tile(side):
    # The constructor run.py relies on: (input_channels, base_maps, dropout)
    model = UNet(input_channels=3, base_maps=4, dropout=0.1)

    logits = model(torch.rand(2, 3, side, side))   # 2 tiles, 3 channels

    assert logits.shape == (2, 1, side, side)


def test_unet_has_the_prototype_s_weights():
    # 90 channels (the table of 2026-12-10: 89 variables + valid): the counts in NOTES 2026-12-22 and
    # reprex_unet_layers.py; one too many or too few layers would change them
    assert sum(weight.numel() for weight in UNet(90, 16, 0.1).parameters()) == 463_713
    assert sum(weight.numel() for weight in UNet(90, 32, 0.1).parameters()) == 1_824_449
    assert get_architecture("UNet") is UNet


@pytest.mark.parametrize("shape", [(36, 36), (32, 16)])
def test_unet_refuses_tiles_it_cannot_halve_three_times(shape):
    # 36 / 8 is not whole, so the upsampled maps would not line up with the
    # kept ones; tiles are square
    with pytest.raises(ValueError, match="divides by 8"):
        UNet(3, 4, 0.0)(torch.rand(2, 3, *shape))


def test_unet_cell_sees_its_neighbourhood_and_its_own_values():
    # One cell's logit changes when cells 20 away change (the poolings reach
    # that far; PatchCNN at patch 9 sees 4), and when its own value changes.
    # Untrained, the network passes only a faint signal that far (about
    # 1e-7), so the test asks for any change at all, not a large one
    torch.manual_seed(1984)
    model = UNet(1, 4, 0.0).eval()
    tiles = torch.rand(1, 1, 64, 64)
    far_away, own = tiles.clone(), tiles.clone()
    far_away[0, 0, 32:36, 52:56] = 5.0      # a block, so max pooling can't hide it
    own[0, 0, 32, 32] = 5.0

    def cell(tile):
        return model(tile)[0, 0, 32, 32]

    assert cell(far_away) != cell(tiles)
    assert cell(own) != cell(tiles)


def test_unet_stacks_each_level_s_maps_onto_the_decoder_s():
    # The skip connections: what each level computed on the way down is
    # stacked, unchanged, behind the upsampled maps going into that level's
    # merge on the way up. Hooks record each layer's output as the tile
    # passes through (register_forward_hook: a function PyTorch calls after
    # the layer runs)
    torch.manual_seed(1984)
    model = UNet(3, 4, 0.0).eval()
    went_down, merged_in = [], []
    for block in model.down:
        block.register_forward_hook(lambda layer, inputs, output: went_down.append(output))
    for block in model.merge:
        block.register_forward_hook(lambda layer, inputs, output: merged_in.append(inputs[0]))

    model(torch.rand(2, 3, 32, 32))

    # Merges run deepest first: merge 1 gets level 3's maps, merge 3 level 1's
    for merge_input, kept in zip(merged_in, reversed(went_down)):
        assert merge_input.shape[1] == 2 * kept.shape[1]
        assert torch.equal(merge_input[:, kept.shape[1]:], kept)
