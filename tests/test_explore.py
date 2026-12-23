"""Tests for edf_dnn.data.explore: summaries, flags, correlated pairs, config check, pixel map.

On small made-up tables. Run with:  pixi run test
"""

import numpy as np
import pandas as pd
import pytest

from edf_dnn.data.explore import (
    compare_with_config,
    correlated_pairs,
    flag_columns,
    pixel_states,
    summarise_columns,
)


@pytest.fixture
def table():
    """1,000 made-up pixels, one column per kind of problem."""
    rng = np.random.default_rng(1984)
    n = 1000
    symmetric = rng.uniform(0, 1, n)
    return pd.DataFrame({
        "symmetric": symmetric,
        "long_tail": rng.lognormal(0, 1.5, n),                               # like flowacc
        "with_code": np.where(np.arange(n) < 100, 100.0, rng.uniform(0, 40, n)),   # 10% at 100, like ysb
        "constant": np.ones(n),
        "with_gap": np.where(np.arange(n) == 5, np.nan, symmetric),
        "one_far_value": np.where(np.arange(n) == 7, 50.0, symmetric),
        "region": ["north"] * 600 + ["south"] * 400,                          # text, like NA_L3NAME
    })


def test_summary_counts_missing_values_and_gives_the_range(table):
    summary = summarise_columns(table).set_index("column")

    assert summary.loc["with_gap", "missing"] == 1
    assert summary.loc["symmetric", "missing"] == 0
    assert summary.loc["symmetric", "min"] == table["symmetric"].min()
    assert summary.loc["symmetric", "max"] == table["symmetric"].max()
    assert summary.loc["symmetric", "median"] == pytest.approx(table["symmetric"].median())


def test_summary_gives_the_most_common_value_and_its_share(table):
    summary = summarise_columns(table).set_index("column")

    assert summary.loc["with_code", "most_common"] == 100
    assert summary.loc["with_code", "most_common_share"] == pytest.approx(0.1)
    # A text column: counts only, no numbers
    assert summary.loc["region", "unique_values"] == 2
    assert summary.loc["region", "most_common"] == "north"
    assert summary.loc["region", "most_common_share"] == pytest.approx(0.6)
    assert np.isnan(summary.loc["region", "min"])


def test_flags_point_at_what_is_worth_a_look(table):
    flags = flag_columns(summarise_columns(table)).set_index("column")["flags"]

    assert flags["symmetric"] == ""
    assert flags["region"] == ""
    assert "skewed" in flags["long_tail"]
    assert "spike" in flags["with_code"]
    assert "constant" in flags["constant"]
    assert "missing values" in flags["with_gap"]
    # One far value also makes the column skewed, so both flags show
    assert "far outliers" in flags["one_far_value"]


def test_no_far_outliers_when_nearly_every_pixel_has_one_value():
    # 99.5% at 0 (a floor, like 0% wetland): the 1-99% range has no width,
    # and the spike flag already says it
    floor = pd.DataFrame({"wetland": np.r_[np.zeros(995), np.linspace(10, 50, 5)]})

    flags = flag_columns(summarise_columns(floor)).set_index("column")["flags"]

    assert "far outliers" not in flags["wetland"]
    assert "spike" in flags["wetland"]


def test_correlated_pairs_finds_near_copies_either_way_round(table):
    table = table.assign(rescaled=2 * table["symmetric"] + 1, mirrored=-table["symmetric"])

    pairs = correlated_pairs(table, ["symmetric", "long_tail", "rescaled", "mirrored"])

    found = {frozenset([row.first, row.second]): row.r for row in pairs.itertuples()}
    assert set(found) == {frozenset(["symmetric", "rescaled"]), frozenset(["symmetric", "mirrored"]),
                          frozenset(["rescaled", "mirrored"])}
    assert found[frozenset(["symmetric", "mirrored"])] == pytest.approx(-1)


def test_a_constant_column_is_never_a_correlated_pair(table):
    pairs = correlated_pairs(table, ["symmetric", "constant"])
    assert pairs.empty


def test_config_check_names_missing_and_unused_columns():
    data = {"target": "burned01", "carry_along": ["PointID"],
            "variables": ["tcc_mean", "aspect_east", "aspect_north", "slope_mean", "flowacc_mean_log10",
                          "tpi_min_asinh"]}
    file_columns = ["PointID", "x", "y", "burned01", "Aspect", "slope_min", "slope_mean", "flowacc_mean", "extra"]

    missing, unused = compare_with_config(file_columns, data)

    # Aspect's components come from Aspect and slope_min, and
    # flowacc_mean_log10 from flowacc_mean, so none of them is missing or
    # unused; tpi_min_asinh's tpi_min is missing
    assert missing == ["tcc_mean", "tpi_min"]
    assert unused == ["extra"]


def test_pixel_states_mark_rows_and_missing_values():
    # A 2 x 3 grid of 1.2 km cells: a complete row in the top-left cell, a row
    # with a missing value in the bottom-right one, no row elsewhere
    grid = {"cell_size_m": 1200, "x_first_column": 600, "y_top_row": 1800, "n_rows": 2, "n_columns": 3}
    points = pd.DataFrame({"x": [600.0, 3000.0], "y": [1800.0, 600.0], "tcc_mean": [40.0, np.nan]})

    states = pixel_states(points, grid)

    assert states.tolist() == [[1, 0, 0], [0, 0, 2]]
