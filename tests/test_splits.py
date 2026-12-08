"""Tests for edf_dnn.data.splits, on 1000 made-up pixels.

Run with:  pixi run test
"""

import pandas as pd
import pytest

from edf_dnn.data.splits import assign_folds, downsample, hold_out_test

# 1000 pixels; the first 142 burned (a 14.2% burned share), as if one corner
# of the map burned. Bunched like this, a split that ignored the labels would
# be caught: one that went by position would put every burned pixel in the
# same part, and a random one would deal them out unevenly.
TABLE = pd.DataFrame({"cell_id": range(1, 1001)})
TABLE["burned01"] = (TABLE["cell_id"] <= 142).astype(float)
N_BURNED = 142
SEEDS = range(1984, 1994)     # ten seeds: a split that is even by luck once won't be ten times


def test_test_set_is_stratified_and_separate():
    pool, test = hold_out_test(TABLE, "burned01", test_fraction=0.1, seed=1984)

    assert (len(pool), len(test)) == (900, 100)
    # No pixel in both, none lost
    assert set(pool["cell_id"]).isdisjoint(test["cell_id"])
    assert len(set(pool["cell_id"]) | set(test["cell_id"])) == 1000
    # Back in map order
    assert pool["cell_id"].is_monotonic_increasing and test["cell_id"].is_monotonic_increasing


@pytest.mark.parametrize("seed", SEEDS)
def test_test_set_keeps_the_burned_share(seed):
    _, test = hold_out_test(TABLE, "burned01", test_fraction=0.1, seed=seed)

    # Stratified: a tenth of the 142 burned pixels, rounded either way (14.2
    # -> 14 or 15), with every seed. A random 100 pixels hold 14 or 15 burned
    # only about one time in four.
    assert test["burned01"].sum() in (14, 15)


def test_test_set_follows_the_seed():
    _, first = hold_out_test(TABLE, "burned01", test_fraction=0.1, seed=1984)

    _, again = hold_out_test(TABLE, "burned01", test_fraction=0.1, seed=1984)
    _, other = hold_out_test(TABLE, "burned01", test_fraction=0.1, seed=1985)
    assert first["cell_id"].tolist() == again["cell_id"].tolist()
    assert first["cell_id"].tolist() != other["cell_id"].tolist()


def test_every_pixel_gets_one_fold():
    folds = assign_folds(TABLE, "burned01", n_folds=5, seed=1984)

    assert folds.index.equals(TABLE.index)
    assert sorted(folds.unique()) == [1, 2, 3, 4, 5]
    assert folds.value_counts().tolist() == [200] * 5


@pytest.mark.parametrize("seed", SEEDS)
def test_every_fold_keeps_the_burned_share(seed):
    folds = assign_folds(TABLE, "burned01", n_folds=5, seed=seed)

    # Stratified: the 142 burned pixels dealt out evenly, 28 or 29 per fold
    # (142 / 5 = 28.4), with every seed
    burned_per_fold = TABLE.groupby(folds)["burned01"].sum()
    assert set(burned_per_fold) <= {28, 29}
    assert burned_per_fold.sum() == N_BURNED


def test_folds_follow_the_seed():
    first = assign_folds(TABLE, "burned01", n_folds=5, seed=1984)

    assert first.equals(assign_folds(TABLE, "burned01", n_folds=5, seed=1984))
    assert not first.equals(assign_folds(TABLE, "burned01", n_folds=5, seed=1985))


def test_folds_work_on_a_pool_with_gaps_in_its_row_labels():
    # After hold_out_test, the pool's row labels have gaps (the test rows are
    # gone); folds are assigned by position, so every pool pixel still gets one
    pool, _ = hold_out_test(TABLE, "burned01", test_fraction=0.1, seed=1984)

    folds = assign_folds(pool, "burned01", n_folds=5, seed=1984)

    assert folds.index.equals(pool.index)
    assert (folds > 0).all()


def test_downsample_balances_and_keeps_every_burned_pixel():
    balanced = downsample(TABLE, "burned01", seed=1984)

    burned = balanced[balanced["burned01"] == 1]
    unburned = balanced[balanced["burned01"] == 0]
    assert len(burned) == len(unburned) == N_BURNED
    # All burned pixels kept; the unburned ones are real pixels from the
    # table, each drawn once (without replacement)
    assert set(burned["cell_id"]) == set(TABLE.loc[TABLE["burned01"] == 1, "cell_id"])
    assert set(unburned["cell_id"]) <= set(TABLE["cell_id"])
    assert balanced["cell_id"].is_unique
    # Same seed, same sample; another seed, another sample
    assert balanced.equals(downsample(TABLE, "burned01", seed=1984))
    assert not balanced.equals(downsample(TABLE, "burned01", seed=1985))
