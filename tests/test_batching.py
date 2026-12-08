"""Tests for edf_dnn.data.batching.

Pixels: ten made-up pixels. Patches: the 5 x 6 grid of reprex_patches.py.

Run with:  pixi run test
"""

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import MinMaxScaler

from edf_dnn.data.batching import PatchDataset, batch_loader, table_to_grid, table_to_tensors

# Ten pixels built so every row can be checked: elevation = 10 x cell_id,
# and the even cell_ids burned
TABLE = pd.DataFrame({"cell_id": range(101, 111)})
TABLE["elevation"] = TABLE["cell_id"] * 10.0
TABLE["burned01"] = (TABLE["cell_id"] % 2 == 0).astype(float)
SCALER = MinMaxScaler().fit(TABLE[["elevation"]])


def make_dataset():
    return table_to_tensors(TABLE, ["elevation"], SCALER)


def test_dataset_holds_every_pixel_scaled():
    features, labels, cell_ids = make_dataset().tensors

    # Scaled exactly as the scaler does it, as float32
    assert features.dtype == torch.float32
    assert torch.equal(features, torch.tensor(SCALER.transform(TABLE[["elevation"]]),
                                              dtype=torch.float32))
    # All ten labels, burned and unburned: nothing filtered
    assert labels.tolist() == TABLE["burned01"].tolist()
    assert cell_ids.tolist() == TABLE["cell_id"].tolist()


def test_dataset_uses_the_given_scaler_not_its_own_table():
    # Validation pixels outside the training range (1010-1100 m). Scaled with
    # the TRAINING scaler they fall outside 0-1; a dataset that refitted the
    # scaler on its own table (data leakage) would give exactly 0 and 1.
    validation = pd.DataFrame({"cell_id": [201, 202], "elevation": [1000.0, 1190.0],
                               "burned01": [0.0, 1.0]})

    features, _, _ = table_to_tensors(validation, ["elevation"], SCALER).tensors

    # (1000 - 1010) / 90 and (1190 - 1010) / 90
    assert features.ravel().tolist() == pytest.approx([-10 / 90, 2.0])


def test_shuffled_batches_keep_each_pixel_together():
    torch.manual_seed(1984)
    for features, labels, cell_ids in batch_loader(make_dataset(), batch_size=4, shuffle=True):
        # Undo the scaling: each elevation must be 10 x its own cell_id,
        # and each label must say whether its own cell_id is even
        elevations = SCALER.inverse_transform(features.numpy()).ravel()
        assert elevations.round().tolist() == (cell_ids * 10).tolist()
        assert labels.tolist() == (cell_ids % 2 == 0).float().tolist()


def test_shuffled_epoch_covers_every_pixel_once():
    torch.manual_seed(1984)
    loader = batch_loader(make_dataset(), batch_size=4, shuffle=True)

    epoch_orders = []
    for _ in range(2):
        batches = [cell_ids.tolist() for _, _, cell_ids in loader]
        # 4 + 4 + 2: the last, shorter batch is kept
        assert [len(batch) for batch in batches] == [4, 4, 2]
        order = [cell_id for batch in batches for cell_id in batch]
        # every pixel exactly once per epoch, in a shuffled order
        assert sorted(order) == list(range(101, 111))
        assert order != list(range(101, 111))
        epoch_orders.append(order)

    # a new order every epoch
    assert epoch_orders[0] != epoch_orders[1]


def test_same_seed_gives_the_same_shuffle():
    orders = []
    for _ in range(2):
        torch.manual_seed(1984)
        loader = batch_loader(make_dataset(), batch_size=4, shuffle=True)
        orders.append([cell_ids.tolist() for _, _, cell_ids in loader])

    assert orders[0] == orders[1]


def test_evaluation_batches_keep_table_order():
    loader = batch_loader(make_dataset(), batch_size=4, shuffle=False)

    batches = [cell_ids.tolist() for _, _, cell_ids in loader]

    assert batches == [[101, 102, 103, 104], [105, 106, 107, 108], [109, 110]]


# ---------------------------------------------------------------------------
# Patches (table_to_grid, PatchDataset), on the grid of reprex_patches.py
# ---------------------------------------------------------------------------
#    1  2  3  4  5  6
#    7  8  9 10 11 12
#   13 14 15 16 17 18
#   19 20 21 22 23 24
#   25 26 27 28 29 30
# Cells 6 and 12 are sea and 15 is a lake: not in the table. Here
# elevation = cell_id, so every value in a patch says which cell it came from,
# and the cells divisible by 3 burned.
GRID_SHAPE = (5, 6)
PATCH_TABLE = pd.DataFrame({"cell_id": [cell for cell in range(1, 31) if cell not in [6, 12, 15]]})
PATCH_TABLE["elevation"] = PATCH_TABLE["cell_id"] * 1.0
PATCH_TABLE["burned01"] = (PATCH_TABLE["cell_id"] % 3 == 0).astype(float)
# A scaler fitted on 0 and 1 maps every value to itself, (value - 0) / (1 - 0),
# so the patches below can be read in cell_ids instead of scaled values
UNCHANGED = MinMaxScaler().fit(pd.DataFrame({"elevation": [0.0, 1.0]}))


def make_grid(table=PATCH_TABLE, scaler=UNCHANGED):
    return table_to_grid(table, ["elevation"], scaler, GRID_SHAPE)


def cut_by_hand(grid, cell_id, patch_size):
    """The reprex's cut_patch: pad with numpy, then slice. An independent check on unfold."""
    half = patch_size // 2
    padded = np.pad(grid.numpy(), ((0, 0), (half, half), (half, half)))
    row, column = divmod(cell_id - 1, GRID_SHAPE[1])
    return padded[:, row:row + patch_size, column:column + patch_size]


def test_grid_puts_each_pixel_at_its_cell():
    grid = make_grid()

    assert grid.shape == (2, 5, 6)            # elevation + valid, on the 5 x 6 grid
    assert grid.dtype == torch.float32
    assert grid[0].tolist() == [[1, 2, 3, 4, 5, 0],
                                [7, 8, 9, 10, 11, 0],
                                [13, 14, 0, 16, 17, 18],
                                [19, 20, 21, 22, 23, 24],
                                [25, 26, 27, 28, 29, 30]]
    assert grid[1].tolist() == [[1, 1, 1, 1, 1, 0],
                                [1, 1, 1, 1, 1, 0],
                                [1, 1, 0, 1, 1, 1],
                                [1, 1, 1, 1, 1, 1],
                                [1, 1, 1, 1, 1, 1]]
    # Placed by cell_id, not by row order: a shuffled table gives the same grid
    shuffled = PATCH_TABLE.sample(frac=1, random_state=1984)
    assert torch.equal(make_grid(shuffled), grid)


def test_grid_is_scaled_with_the_given_scaler():
    # A scaler fitted on cells 1-20 only (min 1, max 20), as if they were the
    # training pixels: cells 21-30 then scale above 1, nothing is refitted
    training_scaler = MinMaxScaler().fit(PATCH_TABLE[PATCH_TABLE["cell_id"] <= 20][["elevation"]])

    grid = make_grid(scaler=training_scaler)

    flat_elevation = grid[0].ravel()
    for cell_id in PATCH_TABLE["cell_id"]:
        assert flat_elevation[cell_id - 1].item() == pytest.approx((cell_id - 1) / 19)


def test_grid_refuses_missing_values():
    # One NaN would spread to every patch that shows its cell
    with_gap = PATCH_TABLE.copy()
    with_gap.loc[with_gap["cell_id"] == 22, "elevation"] = np.nan

    with pytest.raises(ValueError, match="Missing predictor values"):
        make_grid(with_gap)


@pytest.mark.parametrize("cell_id", [0, 31])
def test_grid_refuses_cell_ids_off_the_grid(cell_id):
    # 0 would otherwise land silently in the last cell (numpy's position -1);
    # 31 is past the end of the 5 x 6 grid
    off_grid = pd.concat([PATCH_TABLE, pd.DataFrame({"cell_id": [cell_id], "elevation": [1.0],
                                                     "burned01": [0.0]})])

    with pytest.raises(ValueError, match="grid_shape"):
        make_grid(off_grid)


def test_patches_are_the_windows_cut_by_hand():
    # A dataset of three pixels only (a corner, the coast, the interior):
    # their windows still show the neighbours from the whole grid
    three_pixels = PATCH_TABLE[PATCH_TABLE["cell_id"].isin([1, 5, 22])]
    dataset = PatchDataset(make_grid(), three_pixels, patch_size=3)

    assert len(dataset) == 3

    patch, label, cell_id = dataset[0]        # cell 1: top row and left column are padding
    assert patch.shape == (2, 3, 3)
    assert patch[0].tolist() == [[0, 0, 0], [0, 1, 2], [0, 7, 8]]
    assert patch[1].tolist() == [[0, 0, 0], [0, 1, 1], [0, 1, 1]]
    assert (label.item(), cell_id.item()) == (0.0, 1)

    patch, label, cell_id = dataset[1]        # cell 5: the sea (6, 12) is 0 and not valid
    assert patch[0].tolist() == [[0, 0, 0], [4, 5, 0], [10, 11, 0]]
    assert patch[1].tolist() == [[0, 0, 0], [1, 1, 0], [1, 1, 0]]
    assert (label.item(), cell_id.item()) == (0.0, 5)

    patch, label, cell_id = dataset[2]        # cell 22: the lake (15) is 0 and not valid
    assert patch[0].tolist() == [[0, 16, 17], [21, 22, 23], [27, 28, 29]]
    assert patch[1].tolist() == [[0, 1, 1], [1, 1, 1], [1, 1, 1]]
    assert (label.item(), cell_id.item()) == (0.0, 22)


@pytest.mark.parametrize("patch_size", [1, 3, 5, 7])
def test_every_patch_matches_slicing_and_is_centred_on_its_pixel(patch_size):
    grid = make_grid()
    dataset = PatchDataset(grid, PATCH_TABLE, patch_size)
    half = patch_size // 2

    # Every pixel at once, as one batch
    patches, labels, cell_ids = dataset[list(range(len(dataset)))]

    assert patches.shape == (27, 2, patch_size, patch_size)
    for patch, cell_id in zip(patches, cell_ids.tolist()):
        assert np.array_equal(patch.numpy(), cut_by_hand(grid, cell_id, patch_size))
    # The centre is the pixel itself, and it is valid
    assert patches[:, 0, half, half].tolist() == PATCH_TABLE["cell_id"].tolist()
    assert patches[:, 1, half, half].tolist() == [1.0] * 27
    assert labels.tolist() == PATCH_TABLE["burned01"].tolist()


def test_one_cell_patch_is_the_mlp_input_plus_valid():
    # With a real scaler, a 1 x 1 patch holds the same numbers as the MLP's
    # features for that pixel, plus valid = 1
    scaler = MinMaxScaler().fit(PATCH_TABLE[["elevation"]])
    features, _, _ = table_to_tensors(PATCH_TABLE, ["elevation"], scaler).tensors

    patches, _, _ = PatchDataset(make_grid(scaler=scaler), PATCH_TABLE, patch_size=1)[
        list(range(len(PATCH_TABLE)))]

    assert torch.equal(patches[:, 0, 0, 0], features[:, 0])
    assert patches[:, 1, 0, 0].tolist() == [1.0] * 27


def test_patch_batches_keep_each_patch_with_its_label():
    dataset = PatchDataset(make_grid(), PATCH_TABLE, patch_size=3)
    torch.manual_seed(1984)

    seen = []
    for patches, labels, cell_ids in batch_loader(dataset, batch_size=4, shuffle=True):
        assert patches.shape[1:] == (2, 3, 3)                 # (batch, channels, height, width)
        assert patches[:, 0, 1, 1].tolist() == cell_ids.float().tolist()   # centre = own cell
        assert labels.tolist() == (cell_ids % 3 == 0).float().tolist()     # own label
        seen += cell_ids.tolist()

    assert sorted(seen) == PATCH_TABLE["cell_id"].tolist()     # every pixel once per epoch
    assert seen != PATCH_TABLE["cell_id"].tolist()             # in a shuffled order


def test_even_patch_size_is_refused():
    with pytest.raises(ValueError, match="odd"):
        PatchDataset(make_grid(), PATCH_TABLE, patch_size=4)
