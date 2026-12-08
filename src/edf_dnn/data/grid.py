"""Read the driver data and give every pixel its place on one fixed grid.

Contents
--------
The real data (configs/data.yaml):
- read_pixel_table  : a CSV of points at the cell centres -> one row per
                      pixel, with cell_id, x/y and the configured columns.
- cell_ids_from_xy  : each point's cell number on the grid in data.yaml,
                      from its x/y; refuses points that don't fit the grid.
- aspect_components : Aspect in degrees -> its east and north components.

The grid is fixed in data.yaml rather than worked out from each file, so
future files in the same format will give every cell the same cell_id.

Development data only (the geocomp-2025 rasters, configs/data_dev.yaml),
kept while the scratch scripts that used them still run; to go once those
results are regenerated on the real data (TODO):
- open_stack     : open a raster stack and keep the configured variables, by name.
- crop_to_grid   : crop the historical stack to the future grid (a crop, not
                   a resample: both were 1 km, same CRS, already aligned).
- to_pixel_table : one row per pixel with cell_id and x/y.
"""

import numpy as np
import pandas as pd
import rioxarray

# ---------------------------------------------------------------------------
# The real data: a table of points at the cell centres
# ---------------------------------------------------------------------------
# Aspect's two components: not columns of the file, made on reading from
# its Aspect and Slope columns (see aspect_components)
ASPECT_COMPONENTS = ["aspect_east", "aspect_north"]
# terra::terrain() gives flat cells, which face no direction, aspect 90 (east)
FLAT_ASPECT = 90


def cell_ids_from_xy(x, y, grid):
    """Each point's cell number on the grid: row x n_columns + column + 1.

    Like terra::cellFromXY(), but strict: every point must sit on a cell
    centre, inside the grid, and no two points on the same cell. Each of
    those would otherwise pass silently: a point between centres would be
    rounded onto a cell, one past the last column would land on the next
    row's first cell, and two on one cell would overwrite each other on the
    CNN's grid.

    Parameters
    ----------
    x, y : point coordinates (cell centres) in the grid's CRS, in metres
    grid : the `grid` settings of data.yaml: cell_size_m, x_first_column,
           y_top_row, n_rows, n_columns

    Returns
    -------
    An integer array of cell_ids, counted row by row from 1 at the top left
    (terra's cell order): the numbering table_to_grid places pixels by.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    cell_size = grid["cell_size_m"]
    # How many cells each point sits right of the first column and below the
    # top row (rows count downwards, so the top row's y minus the point's y)
    column = (x - grid["x_first_column"]) / cell_size
    row = (grid["y_top_row"] - y) / cell_size

    # A cell centre sits a whole number of cells from the first one. Anything
    # else means the points were sampled on another grid than the one in
    # data.yaml. The tolerance (a millionth of a cell) allows for rounding error
    off_centre = (np.abs(column - np.round(column)) > 1e-6) | (np.abs(row - np.round(row)) > 1e-6)
    if off_centre.any():
        raise ValueError(
            f"Points not on a cell centre of the grid in data.yaml: {off_centre.sum()} "
            f"(the first at x = {x[off_centre][0]}, y = {y[off_centre][0]})"
        )
    column, row = np.round(column).astype(np.int64), np.round(row).astype(np.int64)

    outside = (column < 0) | (column >= grid["n_columns"]) | (row < 0) | (row >= grid["n_rows"])
    if outside.any():
        raise ValueError(
            f"Points outside the grid in data.yaml ({grid['n_rows']} rows x {grid['n_columns']} "
            f"columns): {outside.sum()} (the first at x = {x[outside][0]}, y = {y[outside][0]})"
        )

    cell_ids = row * grid["n_columns"] + column + 1   # + 1: counted from 1, like terra
    cell_numbers, points_per_cell = np.unique(cell_ids, return_counts=True)
    shared = cell_numbers[points_per_cell > 1]
    if len(shared) > 0:
        raise ValueError(f"Cells with more than one point: {len(shared)} "
                         f"(the first cell_ids: {shared[:5].tolist()})")
    return cell_ids


def aspect_components(aspect_degrees, slope):
    """Aspect (degrees clockwise from north) -> (east, north) components; (0, 0) for flat cells.

    Aspect is circular: 0 and 360 are both north, but as plain numbers, and
    after min-max scaling, they are the furthest apart. Its sine and cosine
    put every direction on a circle instead: north (0, 1), east (1, 0),
    south (0, -1), west (-1, 0).

    terra::terrain() gives flat cells aspect 90 (east), though they face no
    direction. Where the aspect is 90 and the slope 0, both components are
    0: no direction, the middle of the circle. Slope is in whole degrees in
    our data, so slope 0 means under half a degree; the many cells with
    slope 0 and any other aspect keep their direction (NOTES 2026-12-08).

    Returns (east, north), two float arrays the length of aspect_degrees.
    """
    aspect_degrees = np.asarray(aspect_degrees, dtype=float)
    slope = np.asarray(slope, dtype=float)
    radians = np.deg2rad(aspect_degrees)   # numpy's sin and cos work in radians, like R's
    flat = (aspect_degrees == FLAT_ASPECT) & (slope == 0)
    # np.where(test, yes, no), like ifelse() in R
    east = np.where(flat, 0.0, np.sin(radians))
    north = np.where(flat, 0.0, np.cos(radians))
    return east, north


def read_pixel_table(table_path, grid, target, variables, carry_along=()):
    """Read the table of points (one row per cell centre) into a pixel table with cell_id.

    The real data's counterpart of open_stack + to_pixel_table: the colleague
    sampled the drivers at the cell centres of a fixed grid, so each row is
    already one pixel, and its x/y give its cell_id.

    Parameters
    ----------
    table_path  : CSV with columns x and y (the cell centre), and the others
                  by name; Aspect and Slope where the variables ask for
                  aspect_east and aspect_north
    grid        : the `grid` settings of data.yaml (see cell_ids_from_xy)
    target      : name of the label column, e.g. "burned01"
    variables   : names of the predictors, in the order wanted
    carry_along : names of other columns to keep with each pixel, e.g. PointID

    Returns
    -------
    A pandas DataFrame, one row per pixel in cell_id order, with columns
    cell_id, x, y, then carry_along, the target and the variables, and no
    others (only those columns are read). Predictors and target are float32,
    the precision networks compute in.

    Refuses (ValueError) a name listed twice, columns missing from the file,
    missing values, and points that don't fit the grid (cell_ids_from_xy).
    """
    # A name listed twice, e.g. the target also listed as a predictor (the
    # network would be handed the answer), fails here rather than giving
    # two columns of one name
    listed = ["x", "y", *carry_along, target, *variables]
    duplicated = sorted({name for name in listed if listed.count(name) > 1})
    if duplicated:
        raise ValueError(f"Listed more than once (as x/y, carry_along, the target or a variable): "
                         f"{duplicated}")

    # The columns to read. Aspect's components are made from Aspect and
    # Slope, so those two are read in their place (Slope is usually a
    # variable too, and is read only once)
    from_file = [name for name in listed if name not in ASPECT_COMPONENTS]
    if any(name in ASPECT_COMPONENTS for name in variables):
        from_file += [name for name in ["Aspect", "Slope"] if name not in from_file]

    # All there? nrows=0 reads the header line only, so a typo fails in a
    # fraction of a second instead of after reading 3.6 GB
    in_file = pd.read_csv(table_path, nrows=0).columns
    missing = [name for name in from_file if name not in in_file]
    if missing:
        raise ValueError(f"Columns not found in {table_path}: {missing}")

    # Read only those columns (usecols, like readr's col_select). The pyarrow
    # engine reads on several cores: seconds instead of a minute. Predictors
    # and target as float32, as the rasters gave them, which halves the memory
    # (float32 keeps about 7 significant digits: plenty for a predictor; x/y
    # stay float64, since they need every digit to find their cell)
    as_float32 = {name: "float32" for name in [target, *variables] if name in from_file}
    table = pd.read_csv(table_path, engine="pyarrow", usecols=from_file, dtype=as_float32)

    # Refuse missing values, rather than drop them silently as to_pixel_table
    # did: the file is meant to have none, so any would be news
    missing_per_column = table.isna().sum()
    if missing_per_column.any():
        raise ValueError(f"Missing values (rows per column): "
                         f"{missing_per_column[missing_per_column > 0].to_dict()}")

    new_columns = {"cell_id": cell_ids_from_xy(table["x"], table["y"], grid)}
    if "Aspect" in from_file:
        east, north = aspect_components(table["Aspect"], table["Slope"])
        new_columns["aspect_east"], new_columns["aspect_north"] = east.astype("float32"), north.astype("float32")
    # Added in one step, side by side like cbind(): pandas warns that adding
    # columns one at a time to a table this wide is slow
    table = pd.concat([table, pd.DataFrame(new_columns, index=table.index)], axis=1)

    # Keep the listed columns only (this drops Aspect, and Slope when it isn't
    # a variable), in cell order like to_pixel_table: the splits then don't
    # depend on the order of the file's rows, should a new export reorder them
    columns = ["cell_id", *listed]
    return table[columns].sort_values("cell_id").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Development data only: named-band rasters (configs/data_dev.yaml)
# ---------------------------------------------------------------------------
def open_stack(raster_path, variables):
    """Open a multi-band GeoTIFF and keep only the named variables, in the given order.

    Parameters
    ----------
    raster_path : path to a GeoTIFF whose bands have names (band descriptions)
    variables   : list of band names to keep, e.g. ["burned01", "evergreen"]

    Returns
    -------
    An xarray DataArray with dimensions (band, y, x). The `band` coordinate
    holds the variable names, so one layer is `stack.sel(band="evergreen")`.
    Values are read lazily: nothing is loaded into memory until it is used.
    """
    # masked=True turns the file's nodata value into NaN, as terra does
    stack = rioxarray.open_rasterio(raster_path, masked=True)

    # rioxarray numbers the bands 1, 2, 3...; the names are stored separately
    # in the "long_name" attribute. A single-band file stores one string.
    band_names = stack.attrs.get("long_name")
    if band_names is None:
        raise ValueError(f"{raster_path} has no band names, so bands cannot be selected by name")
    if isinstance(band_names, str):
        band_names = (band_names,)
    band_names = list(band_names)

    # Fail loudly, listing every duplicated or missing name, rather than
    # continuing with the wrong layers. (A name listed twice in data.yaml
    # would otherwise give two copies of that band.)
    duplicated = sorted({name for name in variables if list(variables).count(name) > 1})
    if duplicated:
        raise ValueError(f"Variables listed more than once: {duplicated}")
    missing = [name for name in variables if name not in band_names]
    if missing:
        raise ValueError(f"Variables not found in {raster_path}: {missing}")

    # Label the bands with their names, then select by name
    stack = stack.assign_coords(band=band_names).sel(band=list(variables))

    # Some attributes can hold one value per ORIGINAL band: in our rasters
    # only the band names, in other files also statistics or scale/offset.
    # Cut those down to the selected bands so they stay correct.
    selected_positions = [band_names.index(name) for name in variables]
    stack.attrs = {
        key: (tuple(value[position] for position in selected_positions)
              if isinstance(value, tuple) and len(value) == len(band_names)
              else value)
        for key, value in stack.attrs.items()
    }
    return stack


def crop_to_grid(stack, template):
    """Cut a raster stack down to the area of a template raster on the same grid.

    The Python equivalent of terra::crop(stack, template), for grids whose
    cells already line up: values are only cut out, never resampled.

    Parameters
    ----------
    stack    : DataArray (band, y, x) to crop, e.g. the historical stack from open_stack
    template : DataArray on the target grid, e.g. rioxarray.open_rasterio(future_raster).
               Only its grid is used (CRS, cell size, position, size), never its values.

    Returns
    -------
    The stack cut to the template's rows and columns. It has the template's
    shape, transform and x/y coordinates, so a cell (row, column) is the same
    place on the ground in both. Still lazy: nothing is read from disk yet.
    """
    # Same projection? Like terra::same.crs(stack, template)
    if stack.rio.crs != template.rio.crs:
        raise ValueError(f"Different CRS: stack {stack.rio.crs}, template {template.rio.crs}")

    # Same cell size? Like comparing terra::res() of both
    if stack.rio.resolution() != template.rio.resolution():
        raise ValueError(
            f"Different cell sizes: stack {stack.rio.resolution()}, "
            f"template {template.rio.resolution()}"
        )

    # How many cells the template's top-left corner sits right of and below the
    # stack's top-left corner. A transform's .c and .f are the x and y of the
    # top-left corner (xmin and ymax of terra::ext()). Cell height is negative
    # because rows count downwards, which makes the row offset positive.
    cell_width, cell_height = stack.rio.resolution()
    column_offset = (template.rio.transform().c - stack.rio.transform().c) / cell_width
    row_offset = (template.rio.transform().f - stack.rio.transform().f) / cell_height

    # Aligned grids sit a whole number of cells apart. Anything else means the
    # cell edges don't line up, and the data would need terra::resample(), not
    # a crop. The tolerance (a millionth of a cell) allows for rounding error.
    off_grid = (abs(column_offset - round(column_offset)) > 1e-6
                or abs(row_offset - round(row_offset)) > 1e-6)
    if off_grid:
        raise ValueError(
            f"Grids don't line up: the template is offset by {column_offset} columns "
            f"and {row_offset} rows, not a whole number of cells"
        )
    column_offset, row_offset = round(column_offset), round(row_offset)

    # The template must lie entirely inside the stack
    if (column_offset < 0 or row_offset < 0
            or column_offset + template.rio.width > stack.rio.width
            or row_offset + template.rio.height > stack.rio.height):
        raise ValueError(
            f"The template runs past the edge of the stack: it starts at column "
            f"{column_offset}, row {row_offset} and is {template.rio.width} x "
            f"{template.rio.height} cells; the stack is {stack.rio.width} x {stack.rio.height}"
        )

    # Cut out the template's rows and columns, like R's stack[rows, cols].
    # isel selects by position, which is safe for rows and columns (their
    # order is fixed, unlike bands). Python counts from 0 and a slice's end
    # is excluded, so slice(259, 259 + 1081) is rows 259 to 1339.
    return stack.isel(
        y=slice(row_offset, row_offset + template.rio.height),
        x=slice(column_offset, column_offset + template.rio.width),
    )


def to_pixel_table(stack):
    """Turn a raster stack into a table with one row per pixel.

    The Python equivalent of
    terra::as.data.frame(stack, xy = TRUE, cells = TRUE, na.rm = TRUE).

    Parameters
    ----------
    stack : DataArray (band, y, x), e.g. the historical stack after crop_to_grid

    Returns
    -------
    A pandas DataFrame with columns cell_id, x, y, then one column per band,
    named after the band. cell_id is terra's cell number on the stack's grid:
    counted row by row from 1 at the top left. On the future grid it is the
    same number as the future CSV's ID. Pixels with a missing value in any
    band are dropped; the rest keep their cell_id, so rows are always matched
    by cell_id, never by row order.
    """
    # Read the values into memory: a numpy array (bands, rows, columns)
    values = stack.values
    band_count, row_count, column_count = values.shape

    # One row per pixel, one column per band. reshape walks the grid row by
    # row (terra's cell order); .T flips (bands x pixels) into (pixels x bands).
    # str() turns numpy's band-name type into plain Python text: sklearn only
    # records (and later checks) column names that are plain text.
    table = pd.DataFrame(
        values.reshape(band_count, row_count * column_count).T,
        columns=[str(name) for name in stack.band.values],
    )

    # Cell centre coordinates in the same row-by-row order. meshgrid repeats
    # the x values down every row and the y values across every column.
    x_grid, y_grid = np.meshgrid(stack.x.values, stack.y.values)
    table.insert(0, "cell_id", np.arange(1, row_count * column_count + 1))   # like terra::cells()
    table.insert(1, "x", x_grid.ravel())
    table.insert(2, "y", y_grid.ravel())

    # Drop pixels with a missing value in any band (na.rm = TRUE in terra),
    # then renumber the rows 0, 1, 2...: a pixel's identity is its cell_id,
    # not its row number
    return table.dropna().reset_index(drop=True)
