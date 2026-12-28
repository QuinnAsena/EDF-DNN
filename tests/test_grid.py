"""Tests for edf_dnn.data.grid, using tiny synthetic point tables (no real data needed).

Run with:  pixi run test
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler

from edf_dnn.data.batching import table_to_grid
from edf_dnn.data.grid import (aspect_components, cell_ids_from_xy, grid_array, read_pixel_table,
                               transformed_from)

# ---------------------------------------------------------------------------
# read_pixel_table: the real data's format, points at the cell centres
# ---------------------------------------------------------------------------
# A 3 x 4 grid of 1.2 km cells, as data.yaml describes the real one
GRID = {"crs": "ESRI:102001", "cell_size_m": 1200, "x_first_column": 600, "y_top_row": 3000,
        "n_rows": 3, "n_columns": 4}


def point_table(cells):
    """Points at the centres of the given (row, column) cells of GRID, counted from 0, as the file has them.

    elevation is 10 x the cell's cell_id (worked out by hand here), so a test
    can see each row's values stayed with their cell. "unused" is a column
    nobody asks for.
    """
    rows = np.array([row for row, _ in cells])
    columns = np.array([column for _, column in cells])
    return pd.DataFrame({
        "PointID": np.arange(101, 101 + len(cells)),
        "x": GRID["x_first_column"] + columns * GRID["cell_size_m"],
        "y": GRID["y_top_row"] - rows * GRID["cell_size_m"],   # rows count downwards
        "burned01": np.arange(len(cells)) % 2,
        "elevation": (rows * GRID["n_columns"] + columns + 1) * 10.0,
        "Aspect": 0,
        "slope_min": 5,
        "flowacc_mean": 1.0,
        "tpi_min": 0.0,
        "unused": -1.0,
    })


def read_points(path, variables=("elevation",)):
    return read_pixel_table(path, GRID, "burned01", list(variables), carry_along=["PointID"])


def test_points_get_their_cell_id_from_xy(tmp_path):
    # Four points, out of cell order in the file
    point_table([(1, 2), (2, 3), (0, 0), (0, 3)]).to_csv(tmp_path / "points.csv", index=False)

    table = read_points(tmp_path / "points.csv")

    # cell_id = row x 4 columns + column + 1: 7, 12, 1 and 4, then sorted
    assert table["cell_id"].tolist() == [1, 4, 7, 12]
    assert table["PointID"].tolist() == [103, 104, 101, 102]
    # Each row's values came along with it
    assert (table["elevation"] == table["cell_id"] * 10).all()
    # The listed columns only, in this order: "unused", Aspect and slope_min are not read
    assert list(table.columns) == ["cell_id", "x", "y", "PointID", "burned01", "elevation"]
    assert table["elevation"].dtype == "float32"


def test_cell_ids_put_pixels_where_table_to_grid_expects_them(tmp_path):
    # The cell_id rule must be the one table_to_grid unflattens with, or the
    # CNN's patches would be cut around the wrong cells
    point_table([(1, 2), (2, 0)]).to_csv(tmp_path / "points.csv", index=False)
    table = read_points(tmp_path / "points.csv")
    scaler = MinMaxScaler().fit(table[["elevation"]])

    grid = table_to_grid(table, ["elevation"], scaler, (GRID["n_rows"], GRID["n_columns"]))

    # The valid channel is 1 at row 1, column 2 and at row 2, column 0 only
    assert grid[-1].nonzero().tolist() == [[1, 2], [2, 0]]


def test_points_between_cell_centres_are_refused(tmp_path):
    points = point_table([(0, 0), (1, 1)])
    points.loc[1, "x"] += 100   # 100 m east of its cell centre: another grid
    points.to_csv(tmp_path / "points.csv", index=False)

    with pytest.raises(ValueError, match="cell centre"):
        read_points(tmp_path / "points.csv")


# One row above or below the 3 x 4 grid, one column left or right of it.
# Column 4 matters most: unchecked, it would land on the next row's column 0
@pytest.mark.parametrize("outside_cell", [(-1, 0), (3, 0), (0, -1), (0, 4)])
def test_points_outside_the_grid_are_refused(tmp_path, outside_cell):
    point_table([(0, 0), outside_cell]).to_csv(tmp_path / "points.csv", index=False)

    with pytest.raises(ValueError, match="outside the grid"):
        read_points(tmp_path / "points.csv")


def test_two_points_on_one_cell_are_refused(tmp_path):
    point_table([(0, 0), (1, 1), (1, 1)]).to_csv(tmp_path / "points.csv", index=False)

    with pytest.raises(ValueError, match="more than one point"):
        read_points(tmp_path / "points.csv")


def test_missing_columns_are_named(tmp_path):
    point_table([(0, 0)]).to_csv(tmp_path / "points.csv", index=False)

    with pytest.raises(ValueError, match="slope_1km"):
        read_points(tmp_path / "points.csv", variables=["elevation", "slope_1km"])


def test_missing_values_are_refused(tmp_path):
    points = point_table([(0, 0), (1, 1)])
    points.loc[1, "elevation"] = np.nan
    points.to_csv(tmp_path / "points.csv", index=False)

    with pytest.raises(ValueError, match="Missing values"):
        read_points(tmp_path / "points.csv")


def test_the_target_as_a_predictor_is_refused(tmp_path):
    # A name listed twice; this one would hand the network the answer
    point_table([(0, 0)]).to_csv(tmp_path / "points.csv", index=False)

    with pytest.raises(ValueError, match="burned01"):
        read_points(tmp_path / "points.csv", variables=["elevation", "burned01"])


def test_aspect_becomes_east_and_north_components():
    # North, east, south, west, north again (360), then two cells whose
    # flattest slope is 0: aspect 90 (terra's flat) -> no direction; aspect
    # 180 -> keeps south
    aspect = [0, 90, 180, 270, 360, 90, 180]
    slope_min = [5, 5, 5, 5, 5, 0, 0]

    east, north = aspect_components(aspect, slope_min)

    # approx: sin(180 degrees) is 1e-16 in floating point, not exactly 0
    assert east == pytest.approx([0, 1, 0, -1, 0, 0, 0], abs=1e-12)
    assert north == pytest.approx([1, 0, -1, 0, 1, 0, -1], abs=1e-12)


def test_aspect_is_replaced_by_its_components_on_reading(tmp_path):
    points = point_table([(0, 0), (0, 1)])
    points["Aspect"] = [270, 90]
    points["slope_min"] = [3, 0]   # the second: flat
    points.to_csv(tmp_path / "points.csv", index=False)

    table = read_points(tmp_path / "points.csv", variables=["elevation", "aspect_east", "aspect_north"])

    # Aspect and slope_min were read to make the components, but only what was asked for is kept
    assert list(table.columns)[-3:] == ["elevation", "aspect_east", "aspect_north"]
    assert "Aspect" not in table.columns and "slope_min" not in table.columns
    assert table["aspect_east"].tolist() == pytest.approx([-1, 0], abs=1e-6)
    assert table["aspect_north"].tolist() == pytest.approx([0, 0], abs=1e-6)


def test_slope_min_as_a_predictor_is_read_once_and_kept(tmp_path):
    # slope_min is both a predictor and the flat-cell test of the aspect
    points = point_table([(0, 0), (0, 1)])
    points["Aspect"] = [90, 90]
    points["slope_min"] = [2, 0]   # the first faces east, the second is flat
    points.to_csv(tmp_path / "points.csv", index=False)

    table = read_points(tmp_path / "points.csv", variables=["slope_min", "aspect_east", "aspect_north"])

    assert list(table.columns)[-3:] == ["slope_min", "aspect_east", "aspect_north"]
    assert table["slope_min"].tolist() == [2, 0]
    assert table["aspect_east"].tolist() == pytest.approx([1, 0], abs=1e-6)


def test_a_suffix_names_a_transformed_variable_s_column_and_formula():
    assert transformed_from("flowacc_mean_log10") == ("flowacc_mean", np.log10)
    assert transformed_from("tpi_min_asinh") == ("tpi_min", np.arcsinh)
    assert transformed_from("elevation_mean") is None


def test_transformed_variables_are_made_from_their_columns_on_reading(tmp_path):
    points = point_table([(0, 0), (0, 1), (0, 2)])
    points["flowacc_mean"] = [1, 100, 1_000_000]
    points["tpi_min"] = [-3.0, 0.0, 3.0]
    points.to_csv(tmp_path / "points.csv", index=False)

    table = read_points(tmp_path / "points.csv", variables=["elevation", "flowacc_mean_log10", "tpi_min_asinh"])

    # log10: 1 -> 0, 100 -> 2, a million -> 6
    assert table["flowacc_mean_log10"].tolist() == pytest.approx([0, 2, 6], abs=1e-6)
    # asinh: odd like the data (-3 and 3 mirror each other), 0 -> 0, ln(3 + sqrt(10)) for 3
    assert table["tpi_min_asinh"].tolist() == pytest.approx([-1.818446, 0, 1.818446], abs=1e-6)
    # The source columns were read to make them, but only what was asked for is kept
    assert list(table.columns)[-3:] == ["elevation", "flowacc_mean_log10", "tpi_min_asinh"]
    assert "flowacc_mean" not in table.columns and "tpi_min" not in table.columns
    assert table["flowacc_mean_log10"].dtype == "float32"


def test_a_log_of_zero_is_refused(tmp_path):
    # log10(0) is minus infinity: no number a network could use
    points = point_table([(0, 0), (0, 1)])
    points["flowacc_min"] = [0, 10]
    points.to_csv(tmp_path / "points.csv", index=False)

    with pytest.raises(ValueError, match="flowacc_min_log10"):
        read_points(tmp_path / "points.csv", variables=["flowacc_min_log10"])


# ---------------------------------------------------------------------------
# grid_array: values by cell_id back onto the grid, for maps
# ---------------------------------------------------------------------------

def test_grid_array_puts_each_value_on_its_cell():
    array = grid_array([1, 6, 12], [0.1, 0.2, 0.3], GRID)
    assert array.shape == (3, 4)
    # cell 1: top left; cell 6: row 1, column 1; cell 12: bottom right
    assert array[0, 0] == 0.1 and array[1, 1] == 0.2 and array[2, 3] == 0.3
    assert np.isnan(array).sum() == 9


def test_grid_array_puts_a_point_back_where_its_x_and_y_are():
    # The way back of cell_ids_from_xy: a value at a point's cell_id lands on the point's row and column
    cells = [(0, 3), (2, 0), (1, 2)]
    table = point_table(cells)
    array = grid_array(cell_ids_from_xy(table["x"], table["y"], GRID), [10.0, 20.0, 30.0], GRID)
    for (row, column), value in zip(cells, [10.0, 20.0, 30.0]):
        assert array[row, column] == value


@pytest.mark.parametrize("cell_ids, values, message", [
    ([0], [1.0], "between 1 and"),
    ([13], [1.0], "between 1 and"),
    ([2, 2], [1.0, 2.0], "Repeated"),
    ([1, 2], [1.0], "2 cell_ids but 1 values"),
])
def test_grid_array_refuses_cells_off_the_grid_repeated_or_unmatched(cell_ids, values, message):
    with pytest.raises(ValueError, match=message):
        grid_array(cell_ids, values, GRID)

