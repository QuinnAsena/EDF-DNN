"""Read the driver data and give every pixel its place on one fixed grid.

Contents
--------
The real data (configs/data.yaml):
- read_pixel_table  : a CSV of points at the cell centres -> one row per
                      pixel, with cell_id, x/y and the configured columns.
- cell_ids_from_xy  : each point's cell number on the grid in data.yaml,
                      from its x/y; refuses points that don't fit the grid.
- grid_array        : the reverse: values by cell_id -> a 2-D array of the
                      whole grid, for maps (and predict.py's GeoTIFF).
- aspect_components : Aspect in degrees -> its east and north components.
- TRANSFORMS, transformed_from : variables made on reading by a fixed
                      formula (a log) from one column of the file, named by
                      the column and a suffix (flowacc_mean_log10).

The grid is fixed in data.yaml rather than worked out from each file, so
future files in the same format will give every cell the same cell_id.
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# The real data: a table of points at the cell centres
# ---------------------------------------------------------------------------
# Aspect's two components: not columns of the file, made on reading from
# these two of its columns: the aspect at the cell centre, and the cell's
# flattest slope to tell flat cells (see aspect_components)
ASPECT_COMPONENTS = ["aspect_east", "aspect_north"]
ASPECT_SOURCES = ["Aspect", "slope_min"]
# terra::terrain() gives flat cells, which face no direction, aspect 90 (east)
FLAT_ASPECT = 90
# Variables made on reading from one column of the file by a fixed formula,
# named by the column and the formula's suffix: flowacc_mean_log10 is
# log10(flowacc_mean). Min-max scaling is linear, so it keeps a column's
# shape: where a few extreme pixels set the maximum, it squeezes nearly every
# other pixel into a corner of 0-1, and the network sees an almost constant
# column. A log spreads those pixels out again. Fixed formulas, nothing
# fitted, so no information from validation or test pixels can leak in
# (NOTES 2026-12-16, the user's choice; NOTES 2026-12-23 for the new table)
TRANSFORMS = {
    # flow accumulation (upstream cells, 1 to 79 million): the middle 98% of
    # pixels fill 0-16% of the scaled range, after log10 about 80% (flowacc_min,
    # 1 in 86% of pixels: 19%). log10 needs values > 0
    "_log10": np.log10,
    # topographic position (tpi_min -102 to 0, tpi_max 0 to 69): the middle
    # 98% of pixels fill about 20% of the range. Negative values rule out a
    # log; asinh (the inverse hyperbolic sine, asinh() in R) is like a log for
    # large values of either sign and nearly linear near 0: about 66% (tpi_mean,
    # -0.85 to 0.82, changes little)
    "_asinh": np.arcsinh,
}


def transformed_from(name):
    """The file column and formula a transformed variable is made from, or None for any other name.

    flowacc_mean_log10 -> ("flowacc_mean", np.log10); elevation_mean -> None.
    """
    for suffix, formula in TRANSFORMS.items():
        if name.endswith(suffix):
            return name.removesuffix(suffix), formula
    return None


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


def grid_array(cell_ids, values, grid, fill=np.nan):
    """Values of some cells as a 2-D array of the whole grid: like filling terra's rast() by cell number.

    cell_id - 1 is a cell's position when the grid is read row by row from the
    top left (data.yaml's numbering), so its row is (cell_id - 1) // n_columns
    and its column (cell_id - 1) % n_columns. Cells without a value get
    `fill`. In R: r <- rast(nrows, ncols); r[cell_ids] <- values.

    Refuses cell_ids off the grid, and repeated ones, which would otherwise
    overwrite each other without a sound.
    """
    cell_ids = np.asarray(cell_ids).ravel()
    values = np.asarray(values, dtype=float).ravel()
    n_cells = grid["n_rows"] * grid["n_columns"]
    if len(cell_ids) != len(values):
        raise ValueError(f"{len(cell_ids)} cell_ids but {len(values)} values")
    if len(cell_ids) and (cell_ids.min() < 1 or cell_ids.max() > n_cells):
        raise ValueError(f"cell_ids must lie between 1 and {n_cells:,} (the grid in data.yaml)")
    if len(np.unique(cell_ids)) != len(cell_ids):
        raise ValueError("Repeated cell_ids: one value per cell")
    array = np.full(n_cells, fill, dtype=float)
    array[cell_ids - 1] = values
    return array.reshape(grid["n_rows"], grid["n_columns"])


def aspect_components(aspect_degrees, slope_min):
    """Aspect (degrees clockwise from north) -> (east, north) components; (0, 0) for flat cells.

    Aspect is circular: 0 and 360 are both north, but as plain numbers, and
    after min-max scaling, they are the furthest apart. Its sine and cosine
    put every direction on a circle instead: north (0, 1), east (1, 0),
    south (0, -1), west (-1, 0).

    terra::terrain() gives flat cells aspect 90 (east), though they face no
    direction. Aspect is the value at the cell centre, but the table has the
    slope only over the cell (its min, mean and max; 2026-12-23). A flat
    centre makes the cell's flattest slope 0, so where the aspect is 90 and
    slope_min 0, both components are 0: no direction, the middle of the
    circle. That finds every flat centre (13,101 in the table of 2026-12-10,
    which had the centre's slope), and also takes the direction from 2,483
    cells that face east and have some flat ground (0.2% of pixels; NOTES
    2026-12-23). Slope is in whole degrees in our data, so 0 means under half
    a degree; cells with slope 0 and any other aspect keep their direction
    (NOTES 2026-12-08).

    Returns (east, north), two float arrays the length of aspect_degrees.
    """
    aspect_degrees = np.asarray(aspect_degrees, dtype=float)
    slope_min = np.asarray(slope_min, dtype=float)
    radians = np.deg2rad(aspect_degrees)   # numpy's sin and cos work in radians, like R's
    flat = (aspect_degrees == FLAT_ASPECT) & (slope_min == 0)
    # np.where(test, yes, no), like ifelse() in R
    east = np.where(flat, 0.0, np.sin(radians))
    north = np.where(flat, 0.0, np.cos(radians))
    return east, north


def read_pixel_table(table_path, grid, target, variables, carry_along=()):
    """Read the table of points (one row per cell centre) into a pixel table with cell_id.

    The colleague sampled the drivers at the cell centres of a fixed grid, so
    each row is already one pixel, and its x/y give its cell_id.

    Parameters
    ----------
    table_path  : CSV with columns x and y (the cell centre), and the others
                  by name; Aspect and slope_min where the variables ask
                  for aspect_east and aspect_north, and the source column
                  of any transformed variable asked for (flowacc_mean for
                  flowacc_mean_log10; see TRANSFORMS)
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
    missing values, a transformed variable that isn't a finite number
    everywhere (a log of 0 or less), and points that don't fit the grid
    (cell_ids_from_xy).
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
    # slope_min, so those two are read in their place (slope_min is usually
    # a variable too, and is read only once); a transformed variable's
    # source column is read in its place.
    # {name: (column, formula)}, like a named list in R
    transformed = {name: transformed_from(name) for name in variables if transformed_from(name)}
    wants_aspect = any(name in ASPECT_COMPONENTS for name in variables)
    made_on_reading = [*ASPECT_COMPONENTS, *transformed]
    from_file = [name for name in listed if name not in made_on_reading]
    if wants_aspect:
        from_file += [name for name in ASPECT_SOURCES if name not in from_file]
    for source, _ in transformed.values():
        if source not in from_file:
            from_file.append(source)

    # All there? nrows=0 reads the header line only, so a typo fails in a
    # fraction of a second instead of after reading 3.6 GB
    in_file = pd.read_csv(table_path, nrows=0).columns
    missing = [name for name in from_file if name not in in_file]
    if missing:
        raise ValueError(f"Columns not found in {table_path}: {missing}")

    # Read only those columns (usecols, like readr's col_select). The pyarrow
    # engine reads on several cores: seconds instead of a minute. Predictors
    # and target as float32, which halves the memory
    # (float32 keeps about 7 significant digits: plenty for a predictor; x/y
    # stay float64, since they need every digit to find their cell)
    as_float32 = {name: "float32" for name in [target, *variables] if name in from_file}
    table = pd.read_csv(table_path, engine="pyarrow", usecols=from_file, dtype=as_float32)

    # Refuse missing values, rather than drop them silently: the file is
    # meant to have none, so any would be news
    missing_per_column = table.isna().sum()
    if missing_per_column.any():
        raise ValueError(f"Missing values (rows per column): "
                         f"{missing_per_column[missing_per_column > 0].to_dict()}")

    new_columns = {"cell_id": cell_ids_from_xy(table["x"], table["y"], grid)}
    if wants_aspect:
        east, north = aspect_components(table["Aspect"], table["slope_min"])
        new_columns["aspect_east"], new_columns["aspect_north"] = east.astype("float32"), north.astype("float32")
    for name, (source, formula) in transformed.items():
        # errstate: no numpy warning for log10(0) = -inf; the check below names the column instead
        with np.errstate(divide="ignore", invalid="ignore"):
            values = formula(table[source].to_numpy(dtype=float))
        if not np.isfinite(values).all():
            raise ValueError(f"{name}: {(~np.isfinite(values)).sum()} pixels without a finite value "
                             f"(from {source} values {table[source][~np.isfinite(values)].unique()[:5]})")
        new_columns[name] = values.astype("float32")
    # Added in one step, side by side like cbind(): pandas warns that adding
    # columns one at a time to a table this wide is slow
    table = pd.concat([table, pd.DataFrame(new_columns, index=table.index)], axis=1)

    # Keep the listed columns only (this drops Aspect, slope_min when it
    # isn't a variable, and the source columns of transformed variables), in
    # cell order: the splits then don't depend on the order of the file's
    # rows, should a new export reorder them
    columns = ["cell_id", *listed]
    return table[columns].sort_values("cell_id").reset_index(drop=True)

