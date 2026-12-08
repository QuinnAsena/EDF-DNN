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
- batch_loader     : hands a dataset out in mini-batches, shuffled for training
                     or in order for evaluation.

A Dataset answers two questions: how many samples are there, and what is
sample number i? A DataLoader then deals the samples out in mini-batches.
Training on mini-batches instead of all pixels at once (full-batch, as in
geocomp-2025) gives many small weight updates per epoch, and is what lets the
CNN fit in memory: every patch stored at once would take about 13 GB.

The patch steps are the ones in manual_zone/scratch/reprex_patches.py.
"""

import numpy as np
import torch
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


def batch_loader(dataset, batch_size, shuffle):
    """Hand out a dataset in mini-batches, one batch per step of a for loop.

    Parameters
    ----------
    dataset    : from table_to_tensors (pixels) or a PatchDataset (patches)
    batch_size : pixels per batch; the last batch holds whatever is left over
    shuffle    : True for training (a new random order every epoch), False for
                 evaluation (the dataset's own order)

    Returns
    -------
    A DataLoader: `for features, labels, cell_ids in loader:` gives one batch per step
    (for a PatchDataset, the features are the batch's patches).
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
