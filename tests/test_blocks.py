"""Tests for edf_dnn.data.blocks, on a made-up 100 x 100 km grid of 1 km pixels.

Run with:  pixi run test
"""

import numpy as np
import pandas as pd
import pytest

from edf_dnn.data.blocks import (assign_block_folds, assign_blocks, distance_to_training_km,
                                 hold_out_named_blocks, hold_out_test_blocks)

# 10,000 pixels in terra's cell order (row by row from the top-left corner),
# with pixel centres in metres like the real grid
ROW, COLUMN = np.divmod(np.arange(10_000), 100)
GRID = pd.DataFrame({"cell_id": np.arange(1, 10_001),
                     "x": 500.0 + 1000 * COLUMN, "y": 99_500.0 - 1000 * ROW})
# Burned pixels cluster by place, as on the real map: each 10 km square gets
# its own burn chance (0 to 30%), then its pixels burn at random with it
random_generator = np.random.default_rng(1984)
square_burn_chance = random_generator.uniform(0, 0.3, size=(10, 10))
GRID["burned01"] = (random_generator.uniform(size=10_000)
                    < square_burn_chance[ROW // 10, COLUMN // 10]).astype(float)
BURNED_SHARE = GRID["burned01"].mean()
# 10 km blocks numbered by hand, so the fold tests don't rely on assign_blocks
GRID["block_id"] = (ROW // 10) * 10 + COLUMN // 10


def test_blocks_are_squares_of_the_given_size():
    blocks = assign_blocks(GRID, block_size_km=10)

    assert blocks.index.equals(GRID.index)
    # 100 blocks of 10 x 10 pixels
    assert blocks.nunique() == 100
    assert (blocks.value_counts() == 100).all()
    # The same blocks as the hand-made ids: one hand-made id per block, and as many blocks
    assert (GRID.groupby(blocks)["block_id"].nunique() == 1).all()
    # Within a block, pixel centres are at most 9 km apart in x and in y
    spans = GRID.groupby(blocks)[["x", "y"]].agg(lambda values: values.max() - values.min())
    assert (spans == 9000).all().all()


def test_shifted_blocks():
    # Half a block shift: the edge blocks are cut, 11 x 11 blocks of 25, 50 or 100 pixels
    shifted = assign_blocks(GRID, block_size_km=10, offset_km=5)
    assert shifted.nunique() == 121
    assert sorted(shifted.value_counts().unique()) == [25, 50, 100]
    # Each full shifted block takes a quarter from each of four unshifted blocks
    full_blocks = shifted.value_counts().index[shifted.value_counts() == 100]
    assert (GRID.groupby(shifted)["block_id"].nunique().loc[full_blocks] == 4).all()
    # A whole block shift gives back the same blocks
    assert assign_blocks(GRID, 10, offset_km=10).equals(assign_blocks(GRID, 10))


def test_test_set_is_whole_blocks_and_separate():
    pool, test = hold_out_test_blocks(GRID, "burned01", test_fraction=0.1, seed=1984)

    # No block and no pixel in both, none lost
    assert set(pool["block_id"]).isdisjoint(test["block_id"])
    assert set(pool["cell_id"]).isdisjoint(test["cell_id"])
    assert len(pool) + len(test) == len(GRID)
    # Whole blocks of 100 pixels, about a tenth of them
    assert len(test) % 100 == 0
    assert len(test) / len(GRID) == pytest.approx(0.1, abs=0.02)
    # Roughly the grid's burned share, though blocks differ from 0 to 30%
    assert test["burned01"].mean() == pytest.approx(BURNED_SHARE, abs=0.02)
    # Back in map order
    assert pool["cell_id"].is_monotonic_increasing and test["cell_id"].is_monotonic_increasing


@pytest.mark.parametrize("test_fraction", [0.4, 0.3, 0.15])
def test_a_test_fraction_that_isnt_one_over_a_whole_number_is_refused(test_fraction):
    # The blocks are dealt into round(1 / test_fraction) groups: 0.4 would
    # give 2 groups, a 50% test set
    with pytest.raises(ValueError, match="one over a whole number"):
        hold_out_test_blocks(GRID, "burned01", test_fraction, seed=1984)


def test_a_quarter_is_a_valid_test_fraction():
    _, test = hold_out_test_blocks(GRID, "burned01", test_fraction=0.25, seed=1984)

    assert len(test) / len(GRID) == pytest.approx(0.25, abs=0.02)


def test_test_blocks_follow_the_seed():
    _, first = hold_out_test_blocks(GRID, "burned01", test_fraction=0.1, seed=1984)

    _, again = hold_out_test_blocks(GRID, "burned01", test_fraction=0.1, seed=1984)
    _, other = hold_out_test_blocks(GRID, "burned01", test_fraction=0.1, seed=1985)
    assert first["cell_id"].tolist() == again["cell_id"].tolist()
    assert set(first["block_id"]) != set(other["block_id"])


def test_named_test_blocks_are_held_out_whole():
    # GRID's 10 km blocks: column x // 10 km (0 to 9, west to east), row
    # y // 10 km (0 to 9, south to north). Two of them named
    pool, test = hold_out_named_blocks(GRID, 10, [[0, 0], [3, 7]])

    # Their 200 pixels, every one of them, and nothing else
    columns, rows = GRID["x"] // 10_000, GRID["y"] // 10_000
    wanted = ((columns == 0) & (rows == 0)) | ((columns == 3) & (rows == 7))
    assert test["cell_id"].tolist() == GRID.loc[wanted, "cell_id"].tolist()
    assert len(test) == 200 and len(pool) + len(test) == len(GRID)
    # Whole blocks (GRID's hand-numbered ids say the same), in map order
    assert set(pool["block_id"]).isdisjoint(test["block_id"])
    assert pool["cell_id"].is_monotonic_increasing and test["cell_id"].is_monotonic_increasing


def test_named_test_blocks_stay_put_when_a_few_pixels_change():
    # Dealt, the test set depends on every block's counts; named, a changed
    # label elsewhere leaves it alone
    _, test = hold_out_named_blocks(GRID, 10, [[0, 0], [3, 7]])
    changed = GRID.copy()
    changed.loc[changed.index[-5:], "burned01"] = 1 - changed.loc[changed.index[-5:], "burned01"]

    _, test_again = hold_out_named_blocks(changed, 10, [[0, 0], [3, 7]])

    assert test_again["cell_id"].tolist() == test["cell_id"].tolist()


def test_a_named_test_block_without_pixels_is_refused():
    with pytest.raises(ValueError, match=r"\(12, 0\)"):
        hold_out_named_blocks(GRID, 10, [[0, 0], [12, 0]])


def test_every_pixel_gets_one_fold_and_blocks_stay_whole():
    folds = assign_block_folds(GRID, "burned01", n_folds=5, seed=1984)

    assert folds.index.equals(GRID.index)
    assert sorted(folds.unique()) == [1, 2, 3, 4, 5]
    # Every block in exactly one fold
    assert (folds.groupby(GRID["block_id"]).nunique() == 1).all()
    # 100 blocks of 100 pixels: 20 blocks per fold, give or take one
    assert folds.value_counts().between(1900, 2100).all()
    # Every fold keeps roughly the grid's burned share (stratified)
    for fold in range(1, 6):
        assert GRID.loc[folds == fold, "burned01"].mean() == pytest.approx(BURNED_SHARE, abs=0.01)


def test_block_folds_follow_the_seed():
    first = assign_block_folds(GRID, "burned01", n_folds=5, seed=1984)

    assert first.equals(assign_block_folds(GRID, "burned01", n_folds=5, seed=1984))
    assert not first.equals(assign_block_folds(GRID, "burned01", n_folds=5, seed=1985))


def test_block_folds_work_on_a_pool_with_gaps_in_its_row_labels():
    # After hold_out_test_blocks the pool's row labels have gaps (the test
    # rows are gone); folds go by position, so every pool pixel still gets one
    pool, _ = hold_out_test_blocks(GRID, "burned01", test_fraction=0.1, seed=1984)

    folds = assign_block_folds(pool, "burned01", n_folds=5, seed=1984)

    assert folds.index.equals(pool.index)
    assert (folds > 0).all()
    assert (folds.groupby(pool["block_id"]).nunique() == 1).all()


def test_distance_to_training_by_hand():
    training = pd.DataFrame({"x": [500.0, 5500.0], "y": [500.0, 500.0]})
    # Row labels that aren't 0, 1, 2...: the result must keep them
    evaluation = pd.DataFrame({"x": [1500.0, 3500.0, 500.0, 1500.0],
                               "y": [500.0, 500.0, 3500.0, 1500.0]}, index=[10, 20, 30, 40])

    distance = distance_to_training_km(training, evaluation)

    assert distance.index.equals(evaluation.index)
    # Next door; nearer the second training pixel; straight up; diagonal (straight-line, not grid steps)
    assert distance.tolist() == pytest.approx([1.0, 2.0, 3.0, np.sqrt(2)])


def test_distance_matches_brute_force_on_block_folds():
    folds = assign_block_folds(GRID, "burned01", n_folds=5, seed=1984)
    training, validation = GRID[folds != 1], GRID[folds == 1]

    distance = distance_to_training_km(training, validation)

    # Every validation-training pair, the slow way: (validation x 1) - (1 x training)
    # broadcasts to a validation x training matrix, like outer() in R
    gap_x = validation["x"].to_numpy()[:, None] - training["x"].to_numpy()[None, :]
    gap_y = validation["y"].to_numpy()[:, None] - training["y"].to_numpy()[None, :]
    brute_force_km = np.sqrt(gap_x**2 + gap_y**2).min(axis=1) / 1000
    assert distance.to_numpy() == pytest.approx(brute_force_km)
    # No validation pixel is a training pixel; block edges touch training
    assert distance.min() == 1.0
