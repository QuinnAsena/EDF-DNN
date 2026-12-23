"""How pixels reach the network: PyTorch Datasets and mini-batch loaders.

Contents
--------
- table_to_tensors : pixel table -> scaled tensors (features, labels, cell_ids),
                     bundled as a TensorDataset, one sample per pixel (the
                     MLP's view; replaces the old to_tensors).
- table_to_grid    : pixel table -> scaled predictors back on the grid, by
                     cell_id, plus a valid channel (the CNN's input map).
- PatchDataset     : one sample = the square window around one pixel, cut from
                     that grid on the fly (the patch CNN's view).
- TileDataset      : one sample = a square tile of that grid, every cell of
                     which the U-Net predicts at once; labels only on the
                     pixels a tile may learn from (IGNORED_LABEL elsewhere).
- batch_loader     : hands a dataset out in mini-batches, shuffled for training
                     or in order for evaluation.

A Dataset answers two questions: how many samples are there, and what is
sample number i? A DataLoader then deals the samples out in mini-batches.
Training on mini-batches instead of all pixels at once (full-batch, as in
geocomp-2025) gives many small weight updates per epoch, and is what lets the
CNN fit in memory: every patch stored at once would take about 13 GB.

The patch steps are the ones in manual_zone/scratch/reprex_patches.py; the
tile steps the ones in reprex_unet_tiles.py.
"""

import numpy as np
import torch
from torch.nn import functional
from torch.utils.data import (
    BatchSampler,
    DataLoader,
    Dataset,
    RandomSampler,
    SequentialSampler,
    TensorDataset,
)


def table_to_tensors(table, variables, scaler, target="burned01"):
    """Turn a pixel table into scaled tensors, bundled with one sample per pixel.

    Parameters
    ----------
    table     : pixel table (rows of read_pixel_table), already split: e.g. the
                training pixels of one fold, or its validation pixels
    variables : names of the predictor columns, as the scaler was fitted on
    scaler    : MinMaxScaler fitted on the TRAINING pixels (see normalise.py)
    target    : name of the label column

    Returns
    -------
    A TensorDataset: dataset[i] is (features, label, cell_id) for row i of the
    table, and len(dataset) is the number of pixels. Every pixel is kept,
    burned and unburned; nothing is filtered.
    """
    # Predictors: scaled to 0-1 (sklearn checks the names match the fit), as
    # float32, the precision networks compute in. Shape (pixels, variables).
    features = torch.tensor(scaler.transform(table[variables]), dtype=torch.float32)

    # Labels: the whole 0/1 column, like table$burned01 in R. float32 because
    # the loss function compares them with predicted probabilities. Shape (pixels,).
    labels = torch.tensor(table[target].to_numpy(), dtype=torch.float32)

    # cell_id rides along with every pixel, so predictions are matched back to
    # their place on the map by cell_id, never by row order
    cell_ids = torch.tensor(table["cell_id"].to_numpy())

    # Bundle the three: dataset[i] gives row i of each, so they stay together
    return TensorDataset(features, labels, cell_ids)


def table_to_grid(table, variables, scaler, grid_shape):
    """Put a pixel table's scaled predictors back on the grid, by cell_id.

    Parameters
    ----------
    table      : pixel table with every pixel whose values a patch may show:
                 the whole table, not one split (see below)
    variables  : names of the predictor columns, as the scaler was fitted on
    scaler     : MinMaxScaler fitted on the TRAINING pixels (see normalise.py)
    grid_shape : (rows, columns) of the grid the cell_ids count on, e.g.
                 (template.rio.height, template.rio.width)

    Returns
    -------
    A float32 tensor (channels, rows, columns): one channel per variable, in
    the order given, then the valid channel last (1 = the cell is in the
    table, 0 = it isn't: sea, lakes, rows the colleague removed).
    Cells not in the table are 0 in every variable channel.
    Refuses (ValueError) a table with missing predictor values or with
    cell_ids that don't fit grid_shape.

    Why the whole table: a patch around a training pixel also shows its
    neighbours' predictors, and some neighbours are validation or test
    pixels. That is fine: only labels are held out, and the future
    predictors exist everywhere on the map. Labels never go on the grid.
    """
    n_rows, n_columns = grid_shape
    n_channels = len(variables) + 1

    # Fail loudly on two mistakes that would otherwise pass silently.
    # A missing value: the scaler passes NaN through, and it would spread to
    # every patch that shows the cell (81 pixels' predictions at patch 9).
    # read_pixel_table refuses them; a future table with missing values must
    # drop those pixels first (they become cells without data) or fill them.
    missing_per_variable = table[variables].isna().sum()
    if missing_per_variable.any():
        raise ValueError(f"Missing predictor values (pixels per variable): "
                         f"{missing_per_variable[missing_per_variable > 0].to_dict()}. "
                         f"Drop those pixels or fill them before table_to_grid")
    # A cell_id outside 1 to rows x columns: a table from another grid, or the
    # wrong grid_shape. cell_id 0 would not even raise an error: numpy reads
    # position -1 as the last cell.
    cell_ids = table["cell_id"].to_numpy()
    if cell_ids.min() < 1 or cell_ids.max() > n_rows * n_columns:
        raise ValueError(f"cell_id runs from {cell_ids.min()} to {cell_ids.max()}, but a "
                         f"{n_rows} x {n_columns} grid has cells 1 to {n_rows * n_columns}: "
                         f"is grid_shape the grid this table's cell_ids count on?")

    # Scale with the training scaler, as table_to_tensors does: (pixels, variables)
    scaled = scaler.transform(table[variables])

    # An all-0 grid, flattened row by row (terra's cell order), so cell_id - 1
    # is each pixel's position in it. Starting from 0 and writing the pixels in
    # gives the same as the reprex's NaN -> 0 in one step.
    grid = np.zeros((n_channels, n_rows * n_columns), dtype=np.float32)
    positions = cell_ids - 1
    grid[:-1, positions] = scaled.T        # like r[cells] <- values in terra, one layer per variable
    grid[-1, positions] = 1.0              # the valid channel: 1 wherever a pixel was written

    # Unflatten each channel into rows x columns, like matrix(..., byrow = TRUE) in R
    return torch.from_numpy(grid.reshape(n_channels, n_rows, n_columns))


class PatchDataset(Dataset):
    """One sample per pixel: the patch_size x patch_size window centred on it.

    Parameters
    ----------
    grid       : from table_to_grid, (channels, rows, columns)
    table      : the pixels to sample, e.g. one fold's (downsampled) training
                 pixels, or its validation pixels. Their windows are cut from
                 the whole grid, so they see neighbours outside this table.
    patch_size : width of the window in cells; odd, so the pixel sits in the
                 middle (15 = 7 km on each side)
    target     : name of the label column

    dataset[i] is (patch, label, cell_id) for row i of the table, with patch
    of shape (channels, patch_size, patch_size). dataset[list of rows] gives a
    whole batch at once, patches (batch, channels, patch_size, patch_size):
    that is what batch_loader asks for, so the training loop runs unchanged.

    A class, because a Dataset is something PyTorch asks two questions of:
    len(dataset) (__len__) and dataset[i] (__getitem__). Writing those two
    methods is all it takes to make a Dataset of our own.
    """

    def __init__(self, grid, table, patch_size, target="burned01"):
        if patch_size % 2 == 0:
            raise ValueError(f"patch_size must be odd, so the pixel sits in the middle; got {patch_size}")
        n_columns = grid.shape[2]

        # Pad the grid with half a patch of 0 on every side (valid = 0 there
        # too), so edge pixels get a full window. Like terra::extend(r, half,
        # fill = 0). The pad sizes go (left, right, top, bottom).
        half = patch_size // 2
        padded = torch.nn.functional.pad(grid, (half, half, half, half))

        # Every window of the grid at once, without copying any values:
        # unfold(dimension, size, step) slides a window of `size` cells along
        # one dimension, one cell at a time, like terra::focalValues does in
        # 2D. Done on rows, then columns, it gives (channels, rows, columns,
        # patch_size, patch_size); permute moves channels behind rows and
        # columns. windows[row, column] is then the patch centred on that cell
        # of the original grid, the reprex's padded[:, row:row + P, column:column + P].
        # It is a view (a new way of reading the same memory), so it costs
        # nothing until a batch is cut from it.
        self.windows = (padded.unfold(1, patch_size, 1)
                              .unfold(2, patch_size, 1)
                              .permute(1, 2, 0, 3, 4))

        # Each pixel's row and column on the grid, counted from 0: what
        # divmod(cell_id - 1, n_columns) gave in the reprex, for every pixel at once
        self.cell_ids = torch.tensor(table["cell_id"].to_numpy())
        self.grid_rows = (self.cell_ids - 1) // n_columns
        self.grid_columns = (self.cell_ids - 1) % n_columns

        # Labels as in table_to_tensors: float32, one per pixel, the centre pixel's own
        self.labels = torch.tensor(table[target].to_numpy(), dtype=torch.float32)

    def __len__(self):
        """Number of samples: one per pixel in the table."""
        return len(self.cell_ids)

    def __getitem__(self, samples):
        """Sample number(s) -> (patches, labels, cell_ids).

        samples is one row number of the table or a list of them (a batch).
        Indexing windows with a list of rows and a list of columns picks one
        window per (row, column) pair, and only those values are copied.
        """
        patches = self.windows[self.grid_rows[samples], self.grid_columns[samples]]
        return patches, self.labels[samples], self.cell_ids[samples]


# The label of every cell a U-Net may not learn from: cells without data, and
# pixels of other folds and of the test set, whose labels never go on a tile.
# MaskedBCEWithLogitsLoss (train/loop.py) leaves these cells out of the loss
IGNORED_LABEL = -1.0


class TileDataset(Dataset):
    """One sample per tile: a square of the grid, every cell of which a U-Net predicts at once.

    Parameters
    ----------
    grid      : from table_to_grid, (channels, rows, columns). Shared, never
                copied: move it to the GPU once (grid.to(device)), and every
                TileDataset made from it cuts its tiles there
    table     : the pixels to train on or to predict, e.g. one fold's training
                pixels, or its validation pixels
    tile_size : side of a tile in cells, divisible by 4 (and by 8 for a
                U-Net with three poolings)
    target    : name of the label column
    training  : True for the tiles to train on, False for the tiles to predict from (below)

    The tiles are laid every half tile, so neighbours overlap by half, on
    the grid extended by a quarter tile on the top and left (and as far as
    needed on the bottom and right; outside the grid every channel is 0,
    valid included). Each tile's central part, half a tile square, is then
    one square of a lattice that covers the grid, every cell exactly once.

    training=True: the tiles holding any of the table's pixels. A tile's
    labels are those pixels' own, and IGNORED_LABEL everywhere else: cells
    without data, and pixels of other folds and of the test set, whose
    labels are never put on a tile, so no loss can learn from them. Each
    pixel sits in about four tiles.

    training=False: the tiles whose central part holds any of the table's
    pixels. A tile answers only for the pixels in its central part: its
    cell_ids are 0 everywhere else, and predict_probabilities keeps only
    the cells with a cell_id. So every pixel is predicted once, from the
    tile it sits most centrally in, where it sees at least a quarter tile
    on every side (stitching; manual_zone/scratch/reprex_unet_tiles.py).

    dataset[list of tile numbers] is (tiles, labels, cell_ids): tiles of
    shape (n, channels, tile_size, tile_size), labels and cell_ids
    (n, tile_size, tile_size), on the grid's device.
    """

    def __init__(self, grid, table, tile_size, target="burned01", training=False):
        if tile_size % 4:
            raise ValueError(f"tile_size must be divisible by 4 (tiles every half tile, a quarter tile "
                             f"of margin); got {tile_size}")
        self.grid, self.tile_size, self.training = grid, tile_size, training
        step, margin = tile_size // 2, tile_size // 4
        n_rows, n_columns = grid.shape[1:]
        device = grid.device

        # The table's labels and cell_ids on the grid, by cell_id, the way
        # table_to_grid puts the predictors there; IGNORED_LABEL and 0 on
        # every other cell. Flat first (cell_id - 1 is the position), then
        # unflattened into rows x columns
        # torch.tensor copies the values (pandas may hand out a read-only array)
        positions = torch.tensor(table["cell_id"].to_numpy() - 1, device=device)
        labels = torch.full((n_rows * n_columns,), IGNORED_LABEL, device=device)
        labels[positions] = torch.tensor(table[target].to_numpy(), dtype=torch.float32, device=device)
        cell_ids = torch.zeros(n_rows * n_columns, dtype=torch.int64, device=device)
        cell_ids[positions] = positions + 1
        self.labels, self.cell_ids = labels.reshape(n_rows, n_columns), cell_ids.reshape(n_rows, n_columns)

        # The lattice: tile (i, j)'s central part is grid rows i x step to
        # i x step + step - 1 (and the same for columns); the tile itself
        # reaches a quarter tile (margin) further on every side
        tile_rows, tile_columns = -(-n_rows // step), -(-n_columns // step)   # ceiling division
        in_table = (self.cell_ids > 0).float()[None, None]   # (1, 1, rows, columns), as max_pool2d wants
        if training:
            # Any of the table's pixels anywhere in the tile: the largest
            # value of in_table over each tile's window, the windows laid
            # every step cells on the extended grid (pad sizes go left,
            # right, top, bottom)
            extended = functional.pad(in_table, (margin, (tile_columns - 1) * step + tile_size - margin - n_columns,
                                                 margin, (tile_rows - 1) * step + tile_size - margin - n_rows))
            held = functional.max_pool2d(extended, kernel_size=tile_size, stride=step)
        else:
            # Any of the table's pixels in the central part: the same over
            # the lattice's squares (the grid extended on the bottom and right only)
            extended = functional.pad(in_table, (0, tile_columns * step - n_columns, 0, tile_rows * step - n_rows))
            held = functional.max_pool2d(extended, kernel_size=step, stride=step)
        # Each kept tile's top-left cell on the grid, (row, column); negative
        # where the tile starts above or left of the grid
        self.corners = (held[0, 0].nonzero() * step - margin).cpu()
        # The central part, as a tile-sized True/False mask
        self.central = torch.zeros(tile_size, tile_size, dtype=torch.bool, device=device)
        self.central[margin:margin + step, margin:margin + step] = True

    def __len__(self):
        """Number of samples: one per tile."""
        return len(self.corners)

    def __getitem__(self, samples):
        """Tile number(s) -> (tiles, labels, cell_ids), each tile cut from the grid where it lies.

        Where a tile reaches past the grid's edge it is 0 in every channel,
        with IGNORED_LABEL and cell_id 0, like a cell without data.
        """
        if isinstance(samples, int):   # one tile: a batch of one, without the batch dimension
            return tuple(values[0] for values in self[[samples]])
        corners = self.corners[samples].tolist()
        side = self.tile_size
        n_channels, n_rows, n_columns = self.grid.shape
        tiles = self.grid.new_zeros((len(corners), n_channels, side, side))
        labels = self.labels.new_full((len(corners), side, side), IGNORED_LABEL)
        cell_ids = self.cell_ids.new_zeros((len(corners), side, side))
        for number, (top, left) in enumerate(corners):
            # The part of the tile that lies on the grid: grid rows
            # first_row to last_row - 1, which are tile rows
            # first_row - top onwards (and the same for columns)
            first_row, last_row = max(top, 0), min(top + side, n_rows)
            first_column, last_column = max(left, 0), min(left + side, n_columns)
            on_tile = (slice(first_row - top, last_row - top), slice(first_column - left, last_column - left))
            on_grid = (slice(first_row, last_row), slice(first_column, last_column))
            tiles[number, :, on_tile[0], on_tile[1]] = self.grid[:, on_grid[0], on_grid[1]]
            labels[number, on_tile[0], on_tile[1]] = self.labels[on_grid]
            cell_ids[number, on_tile[0], on_tile[1]] = self.cell_ids[on_grid]
        if not self.training:
            cell_ids = cell_ids * self.central   # each tile answers only for its central part
        return tiles, labels, cell_ids


def batch_loader(dataset, batch_size, shuffle):
    """Hand out a dataset in mini-batches, one batch per step of a for loop.

    Parameters
    ----------
    dataset    : from table_to_tensors (pixels), a PatchDataset (patches) or a TileDataset (tiles)
    batch_size : samples per batch (pixels, patches or tiles); the last batch
                 holds whatever is left over
    shuffle    : True for training (a new random order every epoch), False for
                 evaluation (the dataset's own order)

    Returns
    -------
    A DataLoader: `for features, labels, cell_ids in loader:` gives one batch per step
    (for a PatchDataset, the features are the batch's patches; for a TileDataset,
    its tiles, with labels and cell_ids one per cell).
    """
    # The order to visit the rows in: random, like sample(n) in R, or 0, 1, 2...
    # like seq_len(n). The random order is redrawn every epoch from torch's
    # random numbers, so torch.manual_seed() makes it repeatable.
    order = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)

    # Cut that order into chunks of batch_size rows, like
    # split(order, ceiling(seq_along(order) / batch_size)) in R.
    # drop_last=False keeps the last, shorter chunk, so no pixel is left out.
    chunks = BatchSampler(order, batch_size=batch_size, drop_last=False)

    # The DataLoader fetches each chunk's rows from the dataset in one go
    # (dataset[rows]). batch_size=None means "the chunks already are the
    # batches" (left at its default, it would wrap each chunk in an extra
    # batch dimension). A plain DataLoader(dataset, batch_size, shuffle=True)
    # fetches pixel by pixel and regroups them: about 10x slower (4.9 s
    # instead of 0.4 s per epoch on our data).
    return DataLoader(dataset, sampler=chunks, batch_size=None)
