"""Spatial blocks and cross-validation folds on the grid.

Contents
--------
- assign_blocks          : the id of the square block each pixel falls in.
- hold_out_test_blocks   : split off a test set of whole blocks, scored once at the end.
- hold_out_named_blocks  : the same, with the test blocks named (data.yaml's test_blocks).
- assign_block_folds     : give every pool pixel a fold number, whole blocks at a time.
- distance_to_training_km: distance from each pixel to its nearest training pixel.

Why this module exists
----------------------
Neighbouring pixels share terrain, vegetation and fire history, so random
k-fold splits let a model "see" the validation area through its neighbours
and report optimistic scores. Spatial block CV assigns whole rectangular
blocks of the grid to folds instead (Roberts et al. 2017, Ecography,
https://doi.org/10.1111/ecog.02881). In this project the blocks serve model
selection: they stop early stopping and the grid search from rewarding a
model that memorises places (see docs/NOTES.md, "Spatial folds: design",
2026-12-02).

The buffer sits on the validation side: no training pixel is dropped;
instead each validation or test pixel carries its distance to the nearest
training pixel, and scoring only pixels at least d km away removes the
near-neighbour advantage.

The fold map is computed once per run and saved (make_splits in
train/run.py: splits.csv and folds.parquet), and every model gets the same
map from the same data.yaml, so results are comparable across MLP, CNN and
U-Net. These functions mirror hold_out_test and assign_folds in splits.py,
so the rest of the pipeline only needs a fold number per pixel.
"""

import pandas as pd
from scipy.spatial import KDTree
from sklearn.model_selection import StratifiedGroupKFold


def assign_blocks(table, block_size_km, offset_km=0):
    """Give every pixel the id of the square block it falls in.

    Blocks are block_size_km on a side, with their edges on multiples of the
    block size in the grid's projected coordinates (x and y in metres),
    shifted by offset_km in both x and y. A shifted grid gives a second,
    different set of blocks over the same pixels (for repeated spatial
    cross-validation).

    Returns
    -------
    A Series of integer block ids, one per row of the table (same index),
    named "block_id". The ids only label groups: two pixels share an id if
    and only if they share a block.
    """
    block_size_m = block_size_km * 1000
    offset_m = offset_km * 1000
    # Floor division gives the block's column and row, like the cells of
    # terra::aggregate(r, fact = block size) laid over the grid
    block_column = (table["x"] - offset_m) // block_size_m
    block_row = (table["y"] - offset_m) // block_size_m
    # One number per (column, row) pair, like dplyr::group_indices() in R
    return table.groupby([block_column, block_row]).ngroup().rename("block_id")


def hold_out_test_blocks(table, target, test_fraction, seed):
    """Split pixels into a training pool and a held-out test set of whole blocks.

    The table needs a "block_id" column (from assign_blocks). No block is
    split between pool and test. Stratified: burned and unburned pixels are
    each spread evenly, so both sets keep roughly the table's burned share.

    The blocks are dealt into round(1 / test_fraction) groups and the first
    group becomes the test set, so with whole blocks the test share is close
    to, not exactly, test_fraction.

    Returns
    -------
    (pool, test): two pixel tables, each in the original (map) row order
    """
    # StratifiedGroupKFold keeps each group (block) whole and balances the
    # classes over the splits; like blockCV::cv_spatial() with k = 10, keeping
    # one fold. next() takes the first split only, like [[1]] on an R list.
    # The seed barely matters: the blocks are sorted by their class counts and
    # dealt out greedily, the shuffle only breaking ties, so with large blocks
    # every seed gives the same split. A different split needs shifted blocks
    # (assign_blocks' offset_km; NOTES 2026-12-16). The same in assign_block_folds
    group_count = round(1 / test_fraction)
    # 0.4 would give round(2.5) = 2 groups, a 50% test set: refuse fractions
    # that aren't one over a whole number (0.1, 0.2, 0.25, 0.33, 0.5 are fine)
    if abs(1 / test_fraction - group_count) > 0.05:
        raise ValueError(f"test_fraction {test_fraction}: the blocks are dealt into 1 / test_fraction "
                         "groups, so it must be one over a whole number, e.g. 0.1, 0.2 or 0.25")
    splitter = StratifiedGroupKFold(n_splits=group_count, shuffle=True, random_state=seed)
    pool_positions, test_positions = next(
        splitter.split(table, table[target], groups=table["block_id"]))
    # split() returns positions in increasing order, so map order is kept
    return table.iloc[pool_positions], table.iloc[test_positions]


def hold_out_named_blocks(table, block_size_km, test_blocks):
    """Split pixels into a training pool and a test set made of the listed blocks.

    test_blocks are [column, row] pairs on the unshifted block grid: column
    x // block size and row y // block size, in metres, the blocks
    assign_blocks gives with offset 0. Dealing the blocks
    (hold_out_test_blocks) depends on every block's pixel counts, so a few
    pixels more can hand the test set to another group of blocks (the table
    of 2026-12-23: NOTES 2026-12-23); named, the test set stays the same
    place whatever the table.

    Returns
    -------
    (pool, test): two pixel tables, each in the original (map) row order

    Refuses (ValueError) a listed block with no pixels: a typo, or a table
    that doesn't cover it.
    """
    block_size_m = block_size_km * 1000
    columns = (table["x"] // block_size_m).astype(int)
    rows = (table["y"] // block_size_m).astype(int)
    listed = {(int(column), int(row)) for column, row in test_blocks}
    # Each pixel's (column, row) pair looked up in the list, like
    # paste(column, row) %in% listed in R
    in_test = pd.MultiIndex.from_arrays([columns, rows]).isin(listed)
    empty = listed - set(zip(columns[in_test], rows[in_test]))
    if empty:
        raise ValueError(f"test_blocks with no pixels: {sorted(empty)}")
    return table[~in_test], table[in_test]


def assign_block_folds(table, target, n_folds, seed):
    """Give every pixel a fold number from 1 to n_folds, whole blocks at a time.

    The table needs a "block_id" column (from assign_blocks). Every block
    lands in exactly one fold. Stratified like hold_out_test_blocks, which
    also balances fold sizes.

    Returns
    -------
    A Series of fold numbers, one per row of the table (same index), named "fold"
    """
    folds = pd.Series(0, index=table.index, name="fold")
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    # As in assign_folds: split() yields row POSITIONS; only the validation
    # ones are needed to label each fold
    for fold, (_, validation_positions) in enumerate(
            splitter.split(table, table[target], groups=table["block_id"]), start=1):
        folds.iloc[validation_positions] = fold   # iloc: by position, not by row label
    return folds


def distance_to_training_km(training, evaluation):
    """Distance in km from each evaluation pixel to its nearest training pixel.

    Uses the x and y columns (projected, in metres). A pixel in both tables
    is 0 km from training. Scoring only evaluation pixels at least d km from
    training is the validation-side buffer.

    Returns
    -------
    A Series of distances in km, one per row of evaluation (same index),
    named "distance_km"
    """
    # A KDTree indexes the training pixels' locations, so "nearest training
    # pixel" is a quick lookup instead of every evaluation-training pair;
    # like FNN::get.knnx(training, evaluation, k = 1) in R
    tree = KDTree(training[["x", "y"]].to_numpy())
    distance_m, _ = tree.query(evaluation[["x", "y"]].to_numpy())   # _ = which training pixel; not needed
    return pd.Series(distance_m / 1000, index=evaluation.index, name="distance_km")
