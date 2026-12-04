"""Tests for edf_dnn.models: the MLPs and the patch CNN return one logit per sample and are found by name.

Run with:  pixi run test
"""

import pandas as pd
import pytest
import torch
from sklearn.preprocessing import MinMaxScaler

from edf_dnn.data.batching import PatchDataset, batch_loader, table_to_grid
from edf_dnn.models import get_architecture
from edf_dnn.models.cnn import PatchCNN
from edf_dnn.models.mlp import FeedforwardSingle, FeedforwardTapered, FeedforwardTwo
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
    # A typo gives an error that lists the valid names
    with pytest.raises(ValueError, match="FeedforwardTwo"):
        get_architecture("FeedForwardTwo")


# ---------------------------------------------------------------------------
# Patch CNN
# ---------------------------------------------------------------------------
def make_cnn(patch_size=15, input_channels=26):
    # 26 channels: our 25 variables + valid
    torch.manual_seed(1984)
    return PatchCNN(input_channels=input_channels, patch_size=patch_size, hidden_size=128, dropout=0.1)


@pytest.mark.parametrize("patch_size", [9, 15, 21])
def test_patch_cnn_gives_one_logit_per_patch(patch_size):
    patches = torch.rand(7, 26, patch_size, patch_size)   # 7 patches, as PatchDataset gives them

    assert make_cnn(patch_size)(patches).shape == (7, 1)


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


@pytest.mark.parametrize("patch_size", [12, 13, 14])
def test_patch_cnn_refuses_sizes_the_pooling_cannot_centre(patch_size):
    # 12 and 14 are even (no centre pixel); 13 is odd but 13 // 3 = 4 blocks
    # would leave the last cell out and the pixel off the middle block
    with pytest.raises(ValueError, match="odd and a multiple of 3"):
        make_cnn(patch_size)


def test_every_cell_of_the_patch_reaches_the_logit():
    # The gradient of the logits with respect to the input says which cells
    # the output depends on: non-zero for every cell of the 15 x 15 window
    # means nothing is cut off (e.g. by pooling that drops a row)
    model = make_cnn(15)
    model.eval()                                        # dropout off
    patches = torch.rand(8, 26, 15, 15, requires_grad=True)

    model(patches).sum().backward()

    influence = patches.grad.abs().sum(dim=(0, 1))      # one value per cell, over patches and channels
    assert influence.shape == (15, 15)
    assert bool((influence > 0).all())


def test_every_weight_gets_a_gradient():
    # One training step's gradients reach every layer: none is disconnected
    model = make_cnn(15)
    patches, labels = torch.rand(8, 26, 15, 15), torch.tensor([0.0, 1.0] * 4)

    loss = torch.nn.BCEWithLogitsLoss()(model(patches).squeeze(1), labels)
    loss.backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name


def test_patch_cnn_runs_in_the_training_loop():
    # The reprex grid (5 x 6, elevation = cell_id, cells divisible by 3
    # burned), through table_to_grid, PatchDataset and batch_loader, into the
    # same training loop the MLPs use: nothing in it changes for the CNN
    table = pd.DataFrame({"cell_id": [cell for cell in range(1, 31) if cell not in [6, 12, 15]]})
    table["elevation"] = table["cell_id"] * 1.0
    table["burned01"] = (table["cell_id"] % 3 == 0).astype(float)
    scaler = MinMaxScaler().fit(table[["elevation"]])
    dataset = PatchDataset(table_to_grid(table, ["elevation"], scaler, (5, 6)), table, patch_size=9)
    model = make_cnn(patch_size=9, input_channels=2)   # elevation + valid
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
