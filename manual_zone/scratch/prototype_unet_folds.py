"""Prototype: a U-Net on repeat 1's four folds of the real data, before any package code.

The U-Net plan (NOTES 2026-12-22, "U-Net: decisions and plan") has eight
decisions. This prototype tests the ones the data can answer, on
cross-validation folds only (the test set is never predicted or scored):
does a U-Net learn here at all, how long does it take, how does it score on
half 2 beside the MLP and the CNN on the same folds, and what do tile size
(D1), width (D2), weighting burned pixels (D4) and the learning rate change?

Everything is in this file: the model (as reprex_unet_layers.py), tiles,
the masked loss and stitching (as reprex_unet_tiles.py). Nothing in src/
changes. It follows train_one_fold's recipe where it can: runs/cnn_patch's
split and folds (the same pixels as every model), the fold's scaler from its
training pixels, early stopping on half 1, scores on half 2.

Run on hansenws2's GPU when nothing else is running (one real-data job at a time):
    pixi run -e cuda python manual_zone/scratch/prototype_unet_folds.py
Writes runs/scratch_unet/: unet_folds.csv (one row per training), and per
training its history and its half-1 and half-2 predictions. A training whose
row is saved is skipped, so it resumes after a stop.
"""

import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import MinMaxScaler
from torch import nn
from torch.nn import functional

from edf_dnn.data.batching import table_to_grid
from edf_dnn.train.metrics import compute_metrics
from edf_dnn.train.run import load_pixel_table, read_saved_splits

RUN_DIR = Path("runs/cnn_patch")      # its split and folds: the pixels every model was trained and scored on
OUT_DIR = Path("runs/scratch_unet")
REPEAT = 1
MAX_EPOCHS, PATIENCE = 200, 20        # an epoch passes each training pixel about 4 times (tiles overlap by half)
PREDICTION_TILES_PER_BATCH = 64

# The plan's recommendations (D1, D2, D4, D7's middle values), then one change at a time
BASE = {"tile": 64, "base_maps": 16, "learning_rate": 1e-3, "weight_decay": 0.01, "dropout": 0.1,
        "weight_burned": False, "tiles_per_batch": 16, "seed": 1984}
VARIANTS = {
    "base": {},
    "seed_1985": {"seed": 1985},                        # with the next one: how much a random start moves it
    "seed_1986": {"seed": 1986},
    "learning_rate_1e-4": {"learning_rate": 1e-4},       # PatchCNN's best learning rate
    "weight_burned": {"weight_burned": True},            # D4's alternative: burned pixels weighted ~5x
    "tile_32": {"tile": 32, "tiles_per_batch": 64},      # D1: 38 km tiles, the same cells per batch
    "maps_32": {"base_maps": 32},                        # D2: 32 -> 256 maps, 1.8 million weights
    # Second round: tile 32 and 32 maps each beat the base by more than the
    # base's own seeds differ, but on one start; two more starts each
    "tile_32_seed_1985": {"tile": 32, "tiles_per_batch": 64, "seed": 1985},
    "tile_32_seed_1986": {"tile": 32, "tiles_per_batch": 64, "seed": 1986},
    "maps_32_seed_1985": {"base_maps": 32, "seed": 1985},
    "maps_32_seed_1986": {"base_maps": 32, "seed": 1986},
}


def convolution_block(in_maps, out_maps):
    """PatchCNN's block, twice: (3 x 3 convolution, batch norm, ReLU) x 2; padding keeps the size."""
    return nn.Sequential(nn.Conv2d(in_maps, out_maps, 3, padding=1), nn.BatchNorm2d(out_maps), nn.ReLU(),
                         nn.Conv2d(out_maps, out_maps, 3, padding=1), nn.BatchNorm2d(out_maps), nn.ReLU())


class SmallUNet(nn.Module):
    """As reprex_unet_layers.py: levels poolings down, as many upsamplings up, one logit per cell."""

    def __init__(self, input_channels, base_maps=16, levels=3, dropout=0.1):
        super().__init__()
        maps = [base_maps * 2 ** level for level in range(levels + 1)]
        self.down = nn.ModuleList([convolution_block(input_channels if level == 0 else maps[level - 1], maps[level])
                                   for level in range(levels)])
        self.bottom = nn.Sequential(convolution_block(maps[levels - 1], maps[levels]), nn.Dropout2d(dropout))
        self.up = nn.ModuleList([nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear"),
                                               nn.Conv2d(maps[level + 1], maps[level], kernel_size=1))
                                 for level in reversed(range(levels))])
        self.merge = nn.ModuleList([convolution_block(2 * maps[level], maps[level])
                                    for level in reversed(range(levels))])
        self.head = nn.Conv2d(base_maps, 1, kernel_size=1)

    def forward(self, tiles):
        kept = []
        for block in self.down:
            tiles = block(tiles)
            kept.append(tiles)
            tiles = functional.max_pool2d(tiles, 2)
        tiles = self.bottom(tiles)
        for upsample, merge, skip in zip(self.up, self.merge, reversed(kept)):
            tiles = merge(torch.cat([upsample(tiles), skip], dim=1))
        return self.head(tiles)


def on_raster(cell_ids, values, grid_shape):
    """Values put on the grid by cell_id (0 elsewhere), as a float32 tensor (rows, columns)."""
    raster = np.zeros(grid_shape[0] * grid_shape[1], dtype=np.float32)
    raster[np.asarray(cell_ids) - 1] = values
    return torch.from_numpy(raster.reshape(grid_shape))


class Tiling:
    """Tiles of one size over the grid: every tile // 2 cells, on the grid padded so every cell is in one tile's centre.

    As reprex_unet_tiles.py, section 3: a quarter tile of padding on the top
    and left, as much as needed on the bottom and right. Tile positions are
    top-left corners in the padded grid; tile (i, j)'s central part is the
    original rows i x step ... i x step + step - 1 (and the same for columns).
    """

    def __init__(self, tile, grid_shape):
        self.tile, self.step, self.pad = tile, tile // 2, tile // 4
        self.grid_shape = grid_shape
        n_rows, n_columns = grid_shape
        self.n_tiles = (-(-n_rows // self.step), -(-n_columns // self.step))   # ceiling division
        padded = [(count - 1) * self.step + tile for count in self.n_tiles]
        self.padding = (self.pad, padded[1] - self.pad - n_columns, self.pad, padded[0] - self.pad - n_rows)

    def padded(self, raster):
        """The raster (rows, columns) or grid (channels, rows, columns), padded with 0 (no data)."""
        return functional.pad(raster, self.padding)

    def tiles_holding(self, padded_mask):
        """Positions of the tiles with any masked cell anywhere in them (the ones worth training on)."""
        # The largest mask value over each tile's window: 1 if the tile holds any
        held = functional.max_pool2d(padded_mask[None, None], kernel_size=self.tile, stride=self.step)[0, 0]
        return held.nonzero() * self.step

    def tiles_centring(self, mask):
        """Positions of the tiles whose central part holds any masked cell (the ones to predict them from)."""
        n_rows, n_columns = self.grid_shape
        canvas = functional.pad(mask, (0, self.n_tiles[1] * self.step - n_columns, 0, self.n_tiles[0] * self.step - n_rows))
        held = functional.max_pool2d(canvas[None, None], kernel_size=self.step, stride=self.step)[0, 0]
        return held.nonzero() * self.step

    def cut(self, padded_raster, positions):
        """The tiles at these positions, stacked: (tiles, channels, tile, tile) or (tiles, tile, tile)."""
        return torch.stack([padded_raster[..., top:top + self.tile, left:left + self.tile]
                            for top, left in positions.tolist()])

    def predict(self, model, padded_grid, cell_ids):
        """Each cell's probability from the tile it sits most centrally in (stitching); one value per cell_id."""
        device = padded_grid.device
        mask = on_raster(cell_ids, 1.0, self.grid_shape).to(device)
        positions = self.tiles_centring(mask)
        canvas = torch.full((self.n_tiles[0] * self.step, self.n_tiles[1] * self.step), float("nan"), device=device)
        model.eval()
        with torch.no_grad():
            for first in range(0, len(positions), PREDICTION_TILES_PER_BATCH):
                batch = positions[first:first + PREDICTION_TILES_PER_BATCH]
                probabilities = torch.sigmoid(model(self.cut(padded_grid, batch))[:, 0])
                for (top, left), tile_probabilities in zip(batch.tolist(), probabilities):
                    centre = tile_probabilities[self.pad:self.pad + self.step, self.pad:self.pad + self.step]
                    canvas[top:top + self.step, left:left + self.step] = centre
        n_rows, n_columns = self.grid_shape
        probabilities = canvas[:n_rows, :n_columns].reshape(-1)[torch.as_tensor(np.asarray(cell_ids) - 1,
                                                                                device=device)]
        if torch.isnan(probabilities).any():
            raise RuntimeError("Some cells got no prediction: the tiling missed them")
        return probabilities.cpu().numpy()


def masked_loss(logits, labels, mask, pos_weight=None):
    """The loss of every cell, times the mask, averaged over the cells that count (reprex_unet_tiles.py, section 5)."""
    per_cell = functional.binary_cross_entropy_with_logits(logits, labels, reduction="none", pos_weight=pos_weight)
    return (per_cell * mask).sum() / mask.sum()


def train_one(settings, fold_inputs, device, max_epochs=MAX_EPOCHS, patience=PATIENCE):
    """One U-Net on one fold: train on the training pixels' tiles, stop early on half 1, predict both halves.

    fold_inputs: from prepare_fold (the padded grid, labels and mask for this tile size, the halves).
    Returns (history, best_epoch, predictions, seconds per epoch).
    """
    tiling, padded_grid = fold_inputs["tiling"], fold_inputs["padded_grid"]
    labels, mask, training_positions = fold_inputs["labels"], fold_inputs["mask"], fold_inputs["training_positions"]
    halves = fold_inputs["validation"]
    stopping = halves[halves["half"] == 1]

    torch.manual_seed(settings["seed"])        # starting weights, tile order, dropout
    model = SmallUNet(padded_grid.shape[0], settings["base_maps"], 3, settings["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    # D4's alternative: each burned pixel's loss counts unburned / burned times (about 5), like 1:1 balancing
    pos_weight = (torch.tensor(fold_inputs["unburned_per_burned"], device=device)
                  if settings["weight_burned"] else None)

    history, best_roc_auc, best_epoch, best_weights = [], -1.0, 0, None
    started = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(len(training_positions))
        loss_sum, cells_sum = 0.0, 0.0
        for first in range(0, len(order), settings["tiles_per_batch"]):
            batch = training_positions[order[first:first + settings["tiles_per_batch"]]]
            tile_mask = tiling.cut(mask, batch)
            loss = masked_loss(model(tiling.cut(padded_grid, batch))[:, 0], tiling.cut(labels, batch), tile_mask,
                               pos_weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * tile_mask.sum().item()
            cells_sum += tile_mask.sum().item()
        probabilities = tiling.predict(model, padded_grid, stopping["cell_id"])
        roc_auc = roc_auc_score(stopping["label"], probabilities)
        history.append({"epoch": epoch, "training_loss": loss_sum / cells_sum, "stopping_half_roc_auc": roc_auc,
                        "stopping_half_mean_probability": probabilities.mean()})
        if roc_auc > best_roc_auc:             # fit()'s rule: strictly better, or the first highest stays
            best_roc_auc, best_epoch = roc_auc, epoch
            best_weights = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break
    seconds_per_epoch = (time.perf_counter() - started) / len(history)
    model.load_state_dict(best_weights)
    predictions = halves[["cell_id", "label", "half"]].assign(
        probability=tiling.predict(model, padded_grid, halves["cell_id"]))
    return pd.DataFrame(history), best_epoch, predictions, seconds_per_epoch


def prepare_fold(training, validation, tile, grid, grid_shape, target, device):
    """The padded inputs for one fold and tile size, on the device.

    grid: the fold's scaled grid (table_to_grid, every pixel's predictors).
    The label raster holds the TRAINING pixels' labels only: validation and
    test labels are never on it, so no mask could let them through.
    """
    tiling = Tiling(tile, grid_shape)
    labels = on_raster(training["cell_id"], training[target].to_numpy(), grid_shape)
    mask = on_raster(training["cell_id"], 1.0, grid_shape)
    padded_mask = tiling.padded(mask).to(device)
    burned = training[target].sum()
    return {"tiling": tiling, "padded_grid": tiling.padded(grid).to(device),
            "labels": tiling.padded(labels).to(device), "mask": padded_mask,
            "training_positions": tiling.tiles_holding(padded_mask),
            "unburned_per_burned": float((len(training) - burned) / burned),
            "validation": validation.rename(columns={target: "label"})[["cell_id", "label", "half"]]}


def main():
    OUT_DIR.mkdir(exist_ok=True)
    with open(RUN_DIR / "config.yaml") as file:
        data = yaml.safe_load(file)["data"]
    variables, target = data["variables"], data["target"]
    grid_shape = (data["grid"]["n_rows"], data["grid"]["n_columns"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)                   # leave the CPU to others (the GAMs)
    print("Device:", device, flush=True)

    results_path = OUT_DIR / "unet_folds.csv"
    done = pd.read_csv(results_path) if results_path.exists() else pd.DataFrame(columns=["variant", "fold"])
    historical_data = load_pixel_table(data)
    pool, test = read_saved_splits(historical_data, RUN_DIR)
    del test                                   # never used: the test set stays untouched
    folds = pd.read_parquet(RUN_DIR / "folds.parquet")
    one_repeat = folds[folds["repeat"] == REPEAT].set_index("cell_id")
    fold_of_pixel = pool["cell_id"].map(one_repeat["fold"])
    half_of_pixel = pool["cell_id"].map(one_repeat["half"])

    for fold in range(1, data["n_folds"] + 1):
        to_train = [name for name in VARIANTS
                    if not ((done["variant"] == name) & (done["fold"] == fold)).any()]
        if not to_train:
            continue
        training = pool[fold_of_pixel != fold]
        validation = pool[fold_of_pixel == fold].assign(half=half_of_pixel[fold_of_pixel == fold])
        # The fold's scaler from its training pixels only (all of them; nothing is downsampled here)
        scaler = MinMaxScaler().fit(training[variables])
        grid = table_to_grid(historical_data[["cell_id", *variables]], variables, scaler, grid_shape)
        prepared = {}
        for name in to_train:
            settings = {**BASE, **VARIANTS[name]}
            if settings["tile"] not in prepared:
                prepared.clear()               # one tile size on the GPU at a time (about 2 GB each)
                torch.cuda.empty_cache()
                prepared[settings["tile"]] = prepare_fold(training, validation, settings["tile"], grid, grid_shape,
                                                          target, device)
            fold_inputs = prepared[settings["tile"]]
            started = time.perf_counter()
            history, best_epoch, predictions, seconds_per_epoch = train_one(settings, fold_inputs, device)
            scored = predictions[predictions["half"] == 2]
            chose = predictions[predictions["half"] == 1]
            row = {"variant": name, **settings, "repeat": REPEAT, "fold": fold, "best_epoch": best_epoch,
                   "epochs_run": len(history), "seconds_per_epoch": round(seconds_per_epoch, 1),
                   "minutes": round((time.perf_counter() - started) / 60, 2),
                   "training_tiles": len(fold_inputs["training_positions"]),
                   **{f"validation_{metric}": value
                      for metric, value in compute_metrics(scored["label"], scored["probability"]).items()},
                   "validation_mean_probability": scored["probability"].mean(),
                   "stopping_half_roc_auc": roc_auc_score(chose["label"], chose["probability"])}
            history.to_csv(OUT_DIR / f"{name}_fold{fold}_history.csv", index=False)
            predictions.to_parquet(OUT_DIR / f"{name}_fold{fold}_predictions.parquet", index=False)
            pd.DataFrame([row]).to_csv(results_path, mode="a", header=not results_path.exists(), index=False)
            print(f"{name}, fold {fold}: best epoch {best_epoch} of {len(history)}, half-2 ROC AUC "
                  f"{row['validation_roc_auc']:.3f}, average precision {row['validation_average_precision']:.3f}, "
                  f"mean probability {row['validation_mean_probability']:.3f} (burned "
                  f"{row['validation_burned_share']:.3f}), {seconds_per_epoch:.1f} s per epoch, "
                  f"{row['minutes']:.1f} min", flush=True)
        del grid, prepared
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
