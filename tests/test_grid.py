"""Tests for edf_dnn.data.grid, using tiny synthetic point tables and rasters (no real data needed).

Run with:  pixi run test
"""

import numpy as np
import pandas as pd
import pytest
import rasterio
import rioxarray  # noqa: F401  (adds the .rio tools to xarray objects)
import xarray as xr
from rasterio.transform import from_origin
from sklearn.preprocessing import MinMaxScaler

from edf_dnn.data.batching import table_to_grid
from edf_dnn.data.grid import (
    aspect_components,
    crop_to_grid,
    open_stack,
    read_pixel_table,
    to_pixel_table,
)

NODATA = -9999.0


def write_tiny_raster(path, band_names):
    """Write a 2 x 3 pixel GeoTIFF with named bands.

    Every value in band k equals k (band 1 is all 1s, band 2 all 2s...), so a
    test can tell which original band ended up where. The top-left pixel of
    every band is set to nodata, to check it becomes NaN.
    """
    height, width = 2, 3
    with rasterio.open(
        path, "w", driver="GTiff",
        height=height, width=width, count=len(band_names), dtype="float32",
        crs="EPSG:3857", transform=from_origin(0, 2000, 1000, 1000), nodata=NODATA,
    ) as destination:
        for band_number, name in enumerate(band_names, start=1):
            values = np.full((height, width), band_number, dtype="float32")
            values[0, 0] = NODATA
            destination.write(values, band_number)
            destination.set_band_description(band_number, name)


def test_selects_bands_by_name_in_requested_order(tmp_path):
    path = tmp_path / "tiny.tif"
    write_tiny_raster(path, ["burned01", "evergreen", "slope_1km"])

    stack = open_stack(path, ["slope_1km", "burned01"])

    assert list(stack.band.values) == ["slope_1km", "burned01"]
    # slope_1km was band 3 and burned01 band 1: the values prove the right
    # data came along with each name (mean skips the NaN pixel)
    assert float(stack.sel(band="slope_1km").mean()) == 3
    assert float(stack.sel(band="burned01").mean()) == 1
    # The stored band names now describe the selected bands only
    assert stack.attrs["long_name"] == ("slope_1km", "burned01")


def test_nodata_becomes_nan(tmp_path):
    path = tmp_path / "tiny.tif"
    write_tiny_raster(path, ["burned01", "evergreen"])

    stack = open_stack(path, ["evergreen"])

    assert np.isnan(stack.values[0, 0, 0])
    assert not np.isnan(stack.values[0, 1, 1])


def test_missing_variable_raises_and_names_it(tmp_path):
    path = tmp_path / "tiny.tif"
    write_tiny_raster(path, ["burned01", "evergreen"])

    with pytest.raises(ValueError, match="not_a_band"):
        open_stack(path, ["evergreen", "not_a_band"])


def test_variable_listed_twice_raises(tmp_path):
    path = tmp_path / "tiny.tif"
    write_tiny_raster(path, ["burned01", "evergreen"])

    with pytest.raises(ValueError, match="more than once.*evergreen"):
        open_stack(path, ["evergreen", "burned01", "evergreen"])


# ---------------------------------------------------------------------------
# crop_to_grid
# ---------------------------------------------------------------------------

def make_grid(left, top, height, width, cell_size=1000):
    """An in-memory one-band raster with its top-left corner at (left, top); 1 km cells by default.

    Each value is the cell's number, counted row by row from 0 at the top left
    (terra's cell numbers minus 1), so a test can see exactly which cells a
    crop kept.
    """
    values = np.arange(height * width, dtype="float32").reshape(1, height, width)
    # Coordinates are cell centres: half a cell in from the corner
    x = left + cell_size * (np.arange(width) + 0.5)
    y = top - cell_size * (np.arange(height) + 0.5)   # y decreases going down
    raster = xr.DataArray(values, dims=("band", "y", "x"), coords={"band": [1], "y": y, "x": x})
    return raster.rio.write_crs("EPSG:3857")


def test_crop_keeps_the_template_cells():
    stack = make_grid(left=0, top=5000, height=5, width=6)
    # The template starts 2 columns right of and 1 row below the stack's corner
    template = make_grid(left=2000, top=4000, height=2, width=3)

    cropped = crop_to_grid(stack, template)

    # Same grid as the template
    assert cropped.shape == template.shape
    assert cropped.rio.transform() == template.rio.transform()
    # The right cells: rows 1-2 and columns 2-4 of the stack. The top-left
    # cell of the crop is stack cell 1 * 6 + 2 = 8.
    assert cropped.values[0, 0, 0] == 8
    assert np.array_equal(cropped.values, stack.values[:, 1:3, 2:5])


def test_template_on_the_same_grid_keeps_everything():
    # The master-grid case: historical and future on one grid, so the crop
    # cuts nothing and only confirms that the grids match
    stack = make_grid(left=0, top=5000, height=5, width=6)
    template = make_grid(left=0, top=5000, height=5, width=6)

    cropped = crop_to_grid(stack, template)

    assert cropped.rio.transform() == stack.rio.transform()
    assert np.array_equal(cropped.values, stack.values)


def test_different_crs_raises():
    stack = make_grid(left=0, top=5000, height=5, width=6)
    # Same numbers, another projection (UTM zone 33N): the same x/y would be
    # somewhere else on the ground
    other_projection = make_grid(left=2000, top=4000, height=2, width=3).rio.write_crs("EPSG:32633")

    with pytest.raises(ValueError, match="CRS"):
        crop_to_grid(stack, other_projection)


def test_different_cell_size_raises():
    stack = make_grid(left=0, top=5000, height=5, width=6)
    # 2 km cells whose corner sits on a 1 km cell corner: without the check,
    # this would crop 1 km cells silently
    coarser = make_grid(left=0, top=4000, height=2, width=3, cell_size=2000)

    with pytest.raises(ValueError, match="cell sizes"):
        crop_to_grid(stack, coarser)


def test_half_cell_shift_raises():
    stack = make_grid(left=0, top=5000, height=5, width=6)
    shifted = make_grid(left=2500, top=4000, height=2, width=3)   # 2.5 cells right

    with pytest.raises(ValueError, match="line up"):
        crop_to_grid(stack, shifted)


def test_template_past_the_edge_raises():
    stack = make_grid(left=0, top=5000, height=5, width=6)
    # Would need columns 4 to 6, but the stack only has columns 0 to 5
    too_far_right = make_grid(left=4000, top=4000, height=2, width=3)

    with pytest.raises(ValueError, match="edge"):
        crop_to_grid(stack, too_far_right)


# ---------------------------------------------------------------------------
# to_pixel_table
# ---------------------------------------------------------------------------

def test_pixel_table_rows_match_their_cells():
    # 2 rows x 3 columns; each value is the cell's number counted from 0
    stack = make_grid(left=0, top=2000, height=2, width=3).assign_coords(band=["cell_number"])

    table = to_pixel_table(stack)

    assert list(table.columns) == ["cell_id", "x", "y", "cell_number"]
    # cell_id counts from 1 like terra, so every value must be its cell_id - 1
    assert (table["cell_number"] == table["cell_id"] - 1).all()
    # Cell 5 is row 2, column 2 (counting from 1): its centre is 1.5 km
    # right of and 1.5 km below the top-left corner (0, 2000)
    cell_5 = table[table["cell_id"] == 5].iloc[0]
    assert (cell_5["x"], cell_5["y"]) == (1500, 500)


def test_pixel_table_names_are_checked_by_a_scaler():
    one_band = make_grid(left=0, top=2000, height=2, width=3)
    stack = xr.concat([one_band, one_band * 2], dim="band").assign_coords(band=["first", "second"])
    table = to_pixel_table(stack)

    # A scaler fitted on the table must record the band names, so that a
    # column mix-up later fails loudly. (With numpy's text type as column
    # names, sklearn silently records none and checks nothing.)
    scaler = MinMaxScaler().fit(table[["first", "second"]])
    assert list(scaler.feature_names_in_) == ["first", "second"]
    with pytest.raises(ValueError, match="feature names"):
        scaler.transform(table[["second", "first"]])


def test_pixel_table_drops_missing_and_keeps_cell_ids():
    one_band = make_grid(left=0, top=2000, height=2, width=3)
    stack = xr.concat([one_band, one_band], dim="band").assign_coords(band=["first", "second"])
    stack.values[0, 0, 1] = np.nan   # cell 2 missing in the first band only
    stack.values[1, 1, 0] = np.nan   # cell 4 missing in the second band only

    table = to_pixel_table(stack)

    # A pixel missing in any band is dropped; the others keep their cell_id
    assert list(table["cell_id"]) == [1, 3, 5, 6]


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
        "Slope": 5,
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
    # The listed columns only, in this order: "unused", Aspect and Slope are not read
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
    # North, east, south, west, north again (360), then two cells with slope 0:
    # aspect 90 (terra's flat) -> no direction; aspect 180 -> keeps south
    aspect = [0, 90, 180, 270, 360, 90, 180]
    slope = [5, 5, 5, 5, 5, 0, 0]

    east, north = aspect_components(aspect, slope)

    # approx: sin(180 degrees) is 1e-16 in floating point, not exactly 0
    assert east == pytest.approx([0, 1, 0, -1, 0, 0, 0], abs=1e-12)
    assert north == pytest.approx([1, 0, -1, 0, 1, 0, -1], abs=1e-12)


def test_aspect_is_replaced_by_its_components_on_reading(tmp_path):
    points = point_table([(0, 0), (0, 1)])
    points["Aspect"] = [270, 90]
    points["Slope"] = [3, 0]   # the second: flat
    points.to_csv(tmp_path / "points.csv", index=False)

    table = read_points(tmp_path / "points.csv", variables=["elevation", "aspect_east", "aspect_north"])

    # Aspect and Slope were read to make the components, but only what was asked for is kept
    assert list(table.columns)[-3:] == ["elevation", "aspect_east", "aspect_north"]
    assert "Aspect" not in table.columns and "Slope" not in table.columns
    assert table["aspect_east"].tolist() == pytest.approx([-1, 0], abs=1e-6)
    assert table["aspect_north"].tolist() == pytest.approx([0, 0], abs=1e-6)
