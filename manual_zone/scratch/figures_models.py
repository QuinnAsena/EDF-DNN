"""What our models look like: the training pipeline, the MLPs, the CNNs and the U-Net, drawn from the code.

Textbook diagrams (e.g. manual_zone/artifacts/) show a generic network and
leave out how it is trained. These figures show this project's models as
they are:

- pipeline.png : from the CSV to a trained model and its test score: test
                 set, folds and halves of whole blocks, repeats, scaling,
                 downsampling, batches, the epoch loop, early stopping on
                 half 1, scores on half 2, the final model and the
                 ensemble (train/run.py, train/loop.py).
- mlps.png     : the three MLPs (models/mlp.py), layer by layer.
- cnns.png     : CentreContextCNN and PatchCNN (models/cnn.py): the same
                 convolution blocks, then their two different heads.
- unets.png    : the U-Net (models/unet.py), one box per level: down,
                 the bottom, up, and the skip connections across.
- tiles.png    : how the U-Net sees the map (TileDataset in
                 data/batching.py), on a real piece of the grid: a training
                 tile and its labels, tiles overlapping by half, and the
                 central squares a prediction is taken from.

Nothing is typed in by hand that the code can say. Every layer, its output
shape and its weight count come from running a batch through the real
models; the pixel counts come from run.py's own split (make_splits) applied
to the real pixels. So after a change to a model or to the data, a rerun
redraws the figures to match.

Colours (three hues that the dataviz validator passes in any pairing on the
dark background) and box widths:
- blue, wide    : a layer with learned weights (Linear, Conv2d, BatchNorm)
- aqua, narrow  : an operation without weights (ReLU, pooling, Flatten, ...)
- orange        : happens in training only (dropout, the loss, the weight update)
- grey          : data and bookkeeping
- dashed border : not in run.py yet (planned, or only in scratch scripts)

Run it line by line with Shift+Enter, or all at once (about a minute) with:
    pixi run python manual_zone/scratch/figures_models.py
The figures go to runs/scratch_model_figures/.
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from torch import nn

from edf_dnn.data.batching import IGNORED_LABEL, TileDataset
from edf_dnn.data.grid import read_pixel_table
from edf_dnn.data.source import historical_table_path, load_data_config
from edf_dnn.data.splits import downsample
from edf_dnn.models.cnn import CentreContextCNN, PatchCNN
from edf_dnn.models.mlp import FeedforwardSingle, FeedforwardTapered, FeedforwardTwo
from edf_dnn.models.unet import UNet
from edf_dnn.train.run import N_STARTS, fold_split, grid_settings, make_splits

# ---------------------------------------------------------------------------
# 1. Settings: from the configs where they exist
# ---------------------------------------------------------------------------
data = load_data_config()                      # configs/data.yaml
experiment = yaml.safe_load(open("configs/experiments/mlp_two_layer.yaml"))
target, seed = data["target"], data["random_seed"]
n_variables = len(data["variables"])
n_channels = n_variables + 1                   # + the valid channel
training_settings = experiment["training"]
mlp_batch_size = training_settings["batch_size"]
learning_rates = " or ".join(str(rate) for rate in training_settings["learning_rate"])
# The CNN's from its config: batch size, and the first patch size in its grid
cnn_experiment = yaml.safe_load(open("configs/experiments/cnn_patch.yaml"))
cnn_batch_size = cnn_experiment["training"]["batch_size"]
weight_decays = " or ".join(str(decay) for decay in cnn_experiment["training"]["weight_decay"])
patch_size = cnn_experiment["model"]["patch_size"][0]
# The U-Net's from its config: the larger tile and the narrower width of
# its grid (the plan's base), and its batch: cells, so this many tiles
unet_experiment = yaml.safe_load(open("configs/experiments/unet.yaml"))
tile_size = max(unet_experiment["model"]["tile_size"])
base_maps = min(unet_experiment["model"]["base_maps"])
unet_batch_cells = unet_experiment["training"]["batch_size"]
tiles_per_batch = max(1, unet_batch_cells // tile_size ** 2)    # as run.py's make_loader
patience = {name: yaml.safe_load(open(f"configs/experiments/{name}.yaml"))["training"]["patience"]
            for name in ("mlp_two_layer", "cnn_patch", "unet")}
# One value from each grid, to draw the layers with
hidden_size, dropout = 128, 0.1

output_dir = Path("runs/scratch_model_figures")
output_dir.mkdir(parents=True, exist_ok=True)
torch.manual_seed(seed)

# ---------------------------------------------------------------------------
# 2. The real pixel counts, from run.py's own split
# ---------------------------------------------------------------------------
# Only the pixels' places and labels are needed to count, so the table is
# read the way run.py reads it (read_pixel_table: the same pixels, cell_id,
# x/y and row order, from the table data.yaml names) but
# without the predictors. Then run.py's make_splits, with data.yaml's
# settings: the same test set, folds and halves as every run
labels = read_pixel_table(historical_table_path(data), data["grid"], target, [], [])
pool, test, folds = make_splits(labels, data)
# Fold 1 of repeat 1 as the example: the other folds train
training, validation = fold_split(pool, folds, 1, 1, {**data, "variables": []})
balanced = downsample(training, target, seed)
repeat_offsets_km = [round((repeat - 1) * data["block_size_km"] / data["n_repeats"])
                     for repeat in range(1, data["n_repeats"] + 1)]
counts = {
    "pixels": len(labels), "burned_share": labels[target].mean(),
    "test_burned_share": test[target].mean(), "validation_burned_share": validation[target].mean(),
    "test": len(test), "test_blocks": test["block_id"].nunique(), "pool": len(pool),
    "validation": len(validation), "validation_blocks": folds.query("repeat == 1 and fold == 1")["block_id"].nunique(),
    "half_1": int((validation["half"] == 1).sum()), "half_2": int((validation["half"] == 2).sum()),
    "training": len(training), "training_burned": int(training[target].sum()),
    "balanced": len(balanced),
    "mlp_batches": math.ceil(len(balanced) / mlp_batch_size),   # ceiling: the last batch is smaller
    "cnn_batches": math.ceil(len(balanced) / cnn_batch_size),
    "settings": len(grid_settings(experiment)),
}
# The U-Net's training tiles for fold 1: TileDataset needs the grid only for
# its size (the tiles themselves aren't cut here), so one channel of zeros
grid_shape = (data["grid"]["n_rows"], data["grid"]["n_columns"])
training_tiles = TileDataset(torch.zeros(1, *grid_shape), training, tile_size, target, training=True)
counts["unet_tiles"] = len(training_tiles)
counts["unet_batches"] = math.ceil(len(training_tiles) / tiles_per_batch)
print(counts)


# ---------------------------------------------------------------------------
# 3. Every layer of a model, as it runs: forward hooks
# ---------------------------------------------------------------------------
# A forward hook is a function PyTorch calls each time a layer runs, with
# the layer, its input and its output: a way to watch a model from outside
# without changing it. Hooks fire per call, so a layer used twice (the
# MLPs reuse one ReLU and one Dropout) is recorded twice, in order.
def record_layers(model, batch):
    """Run one batch through the model; return each layer call in order.

    Each record: (name, layer, input shape, output shape, weights), for the
    innermost layers only (not the nn.Sequential containers around them).
    """
    records, hooks = [], []
    for name, layer in model.named_modules():
        if len(list(layer.children())) == 0:   # innermost layers only
            def hook(layer, inputs, output, name=name):   # name=name: freeze this loop's name
                weights = sum(parameter.numel() for parameter in layer.parameters())
                records.append((name, layer, tuple(inputs[0].shape), tuple(output.shape), weights))
            hooks.append(layer.register_forward_hook(hook))
    model.eval()   # evaluation mode, so BatchNorm doesn't update its running averages here
    with torch.no_grad():
        model(batch)
    for registered in hooks:
        registered.remove()
    return records


def shape_text(shape):
    """(256, 32, 15, 15), as PyTorch prints a shape."""
    return "(" + ", ".join(str(size) for size in shape) + ")"


def total_weights(model):
    """All learned numbers in a model: weights and biases of every layer."""
    return sum(parameter.numel() for parameter in model.parameters())


# ---------------------------------------------------------------------------
# 4. Drawing: boxes, arrows, frames
# ---------------------------------------------------------------------------
# The dark style of the artifacts. Colours from the dataviz skill's dark
# palette, slots 1-3, the only three that pass its checks in every pairing.
# Near-black text on the colours (contrast 5.7-6.5), white on grey
SURFACE, INK, INK_SECONDARY = "#191919", "#efefef", "#9c9c9c"
GREY, FRAME_LINE, INK_ON_COLOUR = "#3a3a3a", "#5a5a5a", "#0b0b0b"
WEIGHTS, TRAINING_ONLY, NO_WEIGHTS = "#338ced", "#e76624", "#00a888"
WIDE, NARROW = 10.0, 7.0       # box widths: layers with weights, operations without
INCH_PER_UNIT = 0.42           # drawing units -> inches
ARROW = dict(arrowstyle="-|>", color=INK_SECONDARY, lw=1.2, shrinkA=0, shrinkB=0, mutation_scale=12)


def new_canvas(width, height, title, subtitle, dashed_key=False):
    """A blank dark figure, width x height drawing units, with a title and the colour key.

    Draw from the top down; save with bbox_inches="tight" to crop what's unused.
    """
    figure = plt.figure(figsize=(width * INCH_PER_UNIT, height * INCH_PER_UNIT), facecolor=SURFACE)
    axes = figure.add_axes([0, 0, 1, 1])     # one axes over the whole figure
    axes.set_xlim(0, width)
    axes.set_ylim(0, height)
    axes.axis("off")
    axes.text(0.8, height - 0.8, title, color=INK, size=20, weight="bold", va="top")
    axes.text(0.8, height - 2.0, subtitle, color=INK_SECONDARY, size=10.5, va="top", linespacing=1.5)
    # The key: one small box per colour, labelled, so colour is never the only cue
    key = [(WEIGHTS, "layer with learned weights (wide)"), (NO_WEIGHTS, "operation, no weights (narrow)"),
           (TRAINING_ONLY, "training only"), (GREY, "data, bookkeeping")]
    if dashed_key:
        key.append((None, "not in run.py yet"))
    key_x = 0.8
    for colour, label in key:
        axes.add_patch(FancyBboxPatch(
            (key_x, height - 4.35), 0.7, 0.45, boxstyle="round,pad=0,rounding_size=0.1",
            facecolor=colour or "none", edgecolor="none" if colour else INK_SECONDARY,
            linestyle="-" if colour else (0, (3, 2))))
        axes.text(key_x + 0.95, height - 4.13, label, color=INK_SECONDARY, size=10, va="center")
        key_x += 1.6 + 0.165 * len(label)
    return figure, axes


def save_figure(figure, axes, width, height, lowest, name):
    """Crop the canvas to what was drawn (down to `lowest`), then save it.

    The axes covers the whole figure, so bbox_inches="tight" can't crop it:
    the y range and the figure height shrink together instead, keeping the scale.
    """
    bottom = lowest - 0.6
    axes.set_ylim(bottom, height)
    figure.set_size_inches(width * INCH_PER_UNIT, (height - bottom) * INCH_PER_UNIT)
    figure.savefig(output_dir / name, dpi=130, facecolor=SURFACE)


def draw_box(axes, centre_x, top, width, title, detail="", fill=GREY, dashed=False):
    """A rounded box with a bold title and smaller detail lines; returns its bottom y."""
    n_lines = detail.count("\n") + 1 if detail else 0
    height = 0.8 + 0.45 * n_lines
    axes.add_patch(FancyBboxPatch(
        (centre_x - width / 2, top - height), width, height,
        boxstyle="round,pad=0,rounding_size=0.2", facecolor=fill,
        edgecolor=INK_SECONDARY if dashed else "none", linewidth=1.2,
        linestyle=(0, (4, 3)) if dashed else "-"))
    ink = INK_ON_COLOUR if fill in (WEIGHTS, TRAINING_ONLY, NO_WEIGHTS) else INK
    axes.text(centre_x, top - 0.22, title, color=ink, size=10.5, weight="bold", ha="center", va="top")
    if detail:
        axes.text(centre_x, top - 0.68, detail, color=ink, size=9, ha="center", va="top", linespacing=1.45)
    return top - height


def draw_arrow(axes, x, top, bottom, label=""):
    """An arrow straight down from top to bottom at x, with a label beside it; returns bottom."""
    axes.annotate("", xy=(x, bottom), xytext=(x, top), arrowprops=ARROW)
    if label:
        axes.text(x + 0.25, (top + bottom) / 2, label, color=INK_SECONDARY, size=9,
                  va="center", ha="left", family="monospace", linespacing=1.3)
    return bottom


def draw_frame(axes, left, top, right, bottom, title):
    """An outlined rounded rectangle around a loop, titled in its top-left corner."""
    axes.add_patch(FancyBboxPatch((left, bottom), right - left, top - bottom, facecolor="none",
                                  edgecolor=FRAME_LINE, linewidth=1.3,
                                  boxstyle="round,pad=0,rounding_size=0.3"))
    axes.text(left + 0.4, top - 0.3, title, color=INK_SECONDARY, size=9.5, va="top",
              style="italic", linespacing=1.4)


def draw_loop_back(axes, x, from_y, to_y, from_left, to_left, label):
    """A 'go round again' arrow on the left: out from one box's left edge to x, up, into another's."""
    axes.plot([from_left, x, x], [from_y, from_y, to_y], color=INK_SECONDARY, lw=1.2)
    axes.annotate("", xy=(to_left, to_y), xytext=(x, to_y), arrowprops=ARROW)
    axes.text(x - 0.2, (from_y + to_y) / 2, label, color=INK_SECONDARY, size=9, rotation=90,
              ha="right", va="center", style="italic")


# ---------------------------------------------------------------------------
# 5. One layer -> its box: title, detail, colour, width
# ---------------------------------------------------------------------------
def describe(layer, input_shape, output_shape, weights):
    """What a layer does, in words, for its box: (title, detail, fill, width)."""
    if isinstance(layer, nn.Linear):
        inputs, outputs = layer.in_features, layer.out_features
        if outputs == 1:
            detail = f"the output neuron: a weighted sum of\nthe {inputs} + bias = one logit"
        else:
            detail = f"each of {outputs} neurons: a weighted sum\nof all {inputs:,} inputs + bias"
        return f"Linear {inputs:,} → {outputs}", f"{detail}\n{weights:,} weights", WEIGHTS, WIDE
    if isinstance(layer, nn.Conv2d):
        size = layer.kernel_size[0]
        return (f"Conv2d {layer.in_channels} → {layer.out_channels} maps, {size} × {size}, padding {layer.padding[0]}",
                f"{layer.out_channels} filters, each {size} × {size} × {layer.in_channels} weights + bias,\n"
                f"each slid over every cell of the patch\n{weights:,} weights", WEIGHTS, WIDE)
    if isinstance(layer, nn.BatchNorm2d):
        return ("BatchNorm",
                "each map to mean 0, sd 1 over the batch,\nthen a learned scale and shift\n"
                f"(evaluation: averages kept from training)\n{weights} weights", WEIGHTS, WIDE)
    if isinstance(layer, nn.ReLU):
        return "ReLU", "max(0, x): the bend", NO_WEIGHTS, NARROW
    if isinstance(layer, nn.Dropout):
        # PyTorch also scales the kept neurons up by 1 / (1 - p), so the
        # layer's output keeps the same average with or without dropout
        return (f"Dropout {layer.p}", f"switches off {layer.p:.0%} of neurons at\nrandom, scales the rest "
                f"× 1/{1 - layer.p:g};\noff in evaluation", TRAINING_ONLY, NARROW)
    if isinstance(layer, nn.MaxPool2d):
        size = layer.kernel_size
        return (f"MaxPool {size} × {size}, stride {layer.stride}",
                f"the largest value of each\n{size} × {size} block, map by map", NO_WEIGHTS, NARROW)
    if isinstance(layer, nn.AdaptiveAvgPool2d):
        return "Global average", "each map → its mean: how much\nof the pattern, not where", NO_WEIGHTS, NARROW
    if isinstance(layer, nn.Flatten):
        if input_shape[2:] == (1, 1):
            return "Flatten", "drops the two size-1 dimensions", NO_WEIGHTS, NARROW
        maps, rows, columns = input_shape[1:]
        return ("Flatten", f"{maps} maps × {rows} × {columns} cells → one\nrow of {output_shape[1]:,}; "
                "each cell keeps\nits own weight below: where", NO_WEIGHTS, NARROW)
    raise ValueError(f"No description for {type(layer).__name__}")


def receptive_fields(records):
    """How many input cells (per side) each cell of each layer's output can see.

    Starts at 1; each convolution or pooling adds (kernel - 1) x jump, and
    pooling multiplies the jump by its stride (docs/glossary.md, "Receptive
    field"). Labelled only where a block's map is finished (after a ReLU or
    the pooling); None elsewhere.
    """
    field, jump, fields = 1, 1, []
    for _, layer, _, output_shape, _ in records:
        if isinstance(layer, (nn.Conv2d, nn.MaxPool2d)):
            size = layer.kernel_size if isinstance(layer.kernel_size, int) else layer.kernel_size[0]
            stride = layer.stride if isinstance(layer.stride, int) else layer.stride[0]
            field += (size - 1) * jump
            jump *= stride
        finished = isinstance(layer, (nn.ReLU, nn.MaxPool2d)) and len(output_shape) == 4
        fields.append(field if finished else None)
    return fields


def shape_label(record, field=None):
    """The label on the arrow after a layer: its output shape, and what one cell sees."""
    label = shape_text(record[3])
    if field:
        label += f"\neach cell sees {field} × {field} input cells"
    return label


def draw_layers(axes, centre_x, top, records, fields=None):
    """Draw records as a column of boxes joined by arrows labelled with the shapes.

    No arrow after the last box: the caller draws it, to wherever comes next.
    Returns the last box's bottom y.
    """
    fields = fields or [None] * len(records)
    for number, record in enumerate(records):
        if number > 0:
            gap = 1.1 if fields[number - 1] else 0.8   # room for a two-line label
            top = draw_arrow(axes, centre_x, top, top - gap,
                             shape_label(records[number - 1], fields[number - 1]))
        # record[1:] = layer, input shape, output shape, weights
        title, detail, fill, box_width = describe(*record[1:])
        top = draw_box(axes, centre_x, top, box_width, title, detail, fill)
    return top


def draw_training_tail(axes, left, right, columns, logit_label, batches_per_epoch, has_batch_norm,
                       optimizer_step):
    """The two ways every model's logits are used: the training step, and prediction.

    columns: (x, bottom y) of each model's last box. Each feeds one shared
    line, and that line feeds both boxes: every model is trained and
    predicts the same way. Returns the boxes' bottom y.
    """
    middle = (left + right) / 2
    width = (right - left) / 2 - 0.4
    box_centres = [(left + middle) / 2, (middle + right) / 2]
    line_y = min(bottom for _, bottom in columns) - 1.4
    top = line_y - 0.7
    for x, bottom in columns:
        axes.plot([x, x], [bottom, line_y], color=INK_SECONDARY, lw=1.2)
        axes.text(x + 0.25, (bottom + line_y) / 2, logit_label, color=INK_SECONDARY, size=9,
                  va="center", family="monospace", linespacing=1.3)
    every_x = [x for x, _ in columns] + box_centres
    axes.plot([min(every_x), max(every_x)], [line_y, line_y], color=INK_SECONDARY, lw=1.2)
    for x in box_centres:
        draw_arrow(axes, x, line_y, top)
    training_bottom = draw_box(axes, box_centres[0], top, width, "Training: loss, gradients, one weight update",
             "BCEWithLogitsLoss(logits, the batch's labels): sigmoid and log loss in one\n"
             "loss.backward(): the gradient of every weight above\n"
             f"{optimizer_step}\n"
             f"{batches_per_epoch:,} batches = {batches_per_epoch:,} weight updates per epoch", TRAINING_ONLY)
    evaluation_mode = "dropout off" + (", BatchNorm on its kept averages" if has_batch_norm else "")
    prediction_bottom = draw_box(axes, box_centres[1], top, width, "Prediction (evaluation mode)",
                                 f"{evaluation_mode}\nsigmoid(logit) = P(burn), like plogis() in R\n"
                                 "for the validation pixels after each epoch,\nand for the test set once at the end",
                                 GREY)
    return min(training_bottom, prediction_bottom)


# ---------------------------------------------------------------------------
# 6. The MLPs
# ---------------------------------------------------------------------------
mlp_batch = torch.rand(mlp_batch_size, n_variables)
mlp_columns = [
    ("FeedforwardSingle", "one hidden layer", FeedforwardSingle),
    ("FeedforwardTwo", "two hidden layers: interactions", FeedforwardTwo),
    ("FeedforwardTapered", "two, the second half as wide", FeedforwardTapered),
]
width, height = 38, 60
figure, axes = new_canvas(
    width, height, "The MLPs: one pixel at a time",
    f"models/mlp.py at hidden size {hidden_size}, dropout {dropout}. A batch is {mlp_batch_size:,} pixels from "
    f"fold 1's {counts['balanced']:,} downsampled training pixels,\n"
    f"each a row of its {n_variables} scaled variables (table_to_tensors). "
    "Shapes are (pixels in the batch, values per pixel).")
column_ends = []
for number, (name, description, architecture) in enumerate(mlp_columns):
    centre_x = 7 + number * 12
    model = architecture(n_variables, hidden_size, dropout)
    records = record_layers(model, mlp_batch)
    axes.text(centre_x, height - 5.4, name, color=INK, size=13, weight="bold", ha="center", va="top")
    axes.text(centre_x, height - 6.2, f"{description} | {total_weights(model):,} weights",
              color=INK_SECONDARY, size=10, ha="center", va="top")
    top = draw_box(axes, centre_x, height - 7.1, WIDE, "A batch of pixels",
                   f"{mlp_batch_size:,} rows × {n_variables} variables, scaled 0-1", GREY)
    top = draw_arrow(axes, centre_x, top, top - 0.8, shape_text(mlp_batch.shape))
    column_ends.append((centre_x, draw_layers(axes, centre_x, top, records), records[-1]))
lowest = draw_training_tail(axes, 1.5, width - 1.5, [(x, bottom) for x, bottom, _ in column_ends],
                            shape_text(column_ends[0][2][3]) + "\none logit per pixel",
                            counts["mlp_batches"], has_batch_norm=False,
                            optimizer_step=f"Adam step (learning rate {learning_rates}): "
                                           "every weight moves a little")
save_figure(figure, axes, width, height, lowest, "mlps.png")

# ---------------------------------------------------------------------------
# 7. The CNNs: shared blocks, then two heads
# ---------------------------------------------------------------------------
cnn_batch = torch.rand(cnn_batch_size, n_channels, patch_size, patch_size)
centre_context = CentreContextCNN(n_channels, patch_size, hidden_size, dropout)
patch_cnn = PatchCNN(n_channels, patch_size, hidden_size, dropout)
centre_context_records = record_layers(centre_context, cnn_batch)
patch_cnn_records = record_layers(patch_cnn, cnn_batch)
# The blocks are the layers named block_1.* and block_2.*; the rest is the head
blocks = [record for record in patch_cnn_records if record[0].startswith("block_")]
patch_head = [record for record in patch_cnn_records if not record[0].startswith("block_")]
# CentreContextCNN's head: global average + Flatten, then (torch.cat, not a
# layer, so no hook sees it) the dense layers
average_part = [record for record in centre_context_records if record[0].startswith("global_average")]
dense_part = [record for record in centre_context_records if record[0].startswith("head")]
middle = patch_size // 2
joined_width = dense_part[0][2][1]          # the first dense layer's input: 64 + channels

width, height = 38, 80
figure, axes = new_canvas(
    width, height, "The CNNs: a patch around each pixel",
    f"models/cnn.py at patch {patch_size}, hidden size {hidden_size}, dropout {dropout}. A batch is "
    f"{cnn_batch_size} patches (PatchDataset): for each of {cnn_batch_size} pixels from fold 1's "
    f"{counts['balanced']:,}\ndownsampled training pixels, the {patch_size} × {patch_size} window around it, "
    f"{n_channels} channels deep ({n_variables} scaled variables + valid). "
    "Shapes are (patches, channels or maps, rows, columns).\n"
    "run.py trains PatchCNN (configs/experiments/cnn_patch.yaml); CentreContextCNN ran only in the "
    "scratch comparisons, and was dropped.")
trunk_x = width / 2
axes.text(trunk_x, height - 5.4, "The two convolution blocks: the same in both (convolution_blocks)",
          color=INK, size=13, weight="bold", ha="center", va="top")
input_top = height - 6.4
input_bottom = draw_box(axes, trunk_x, input_top, WIDE, "A batch of patches",
                        f"{cnn_batch_size} pixels, each with its {patch_size} × {patch_size}\n"
                        f"window of {n_channels} channels", GREY)
top = draw_arrow(axes, trunk_x, input_bottom, input_bottom - 0.8, shape_text(cnn_batch.shape))
block_fields = receptive_fields(blocks)
trunk_bottom = draw_layers(axes, trunk_x, top, blocks, block_fields)

# The fork: a stem with the blocks' output shape, then an elbow to each head
left_x, right_x = 9.0, 29.0
stem_bottom = trunk_bottom - 1.4
axes.plot([trunk_x, trunk_x], [trunk_bottom, stem_bottom], color=INK_SECONDARY, lw=1.2)
axes.text(trunk_x + 0.25, (trunk_bottom + stem_bottom) / 2, shape_label(blocks[-1], block_fields[-1]),
          color=INK_SECONDARY, size=9, va="center", family="monospace", linespacing=1.3)
axes.plot([left_x, right_x], [stem_bottom, stem_bottom], color=INK_SECONDARY, lw=1.2)
heads_top = stem_bottom - 0.6
for x in (left_x, right_x):
    draw_arrow(axes, x, stem_bottom, heads_top)
for x, model, name, what in [
        (left_x, centre_context, "CentreContextCNN (dropped)",
         "the pixel + how much of each pattern is around it, not where"),
        (right_x, patch_cnn, "PatchCNN",
         "where each pattern sits in the patch; no separate centre pixel")]:
    axes.text(x, heads_top - 0.1, name, color=INK, size=13, weight="bold", ha="center", va="top")
    axes.text(x, heads_top - 0.9, f"{what}\n{total_weights(model):,} weights", color=INK_SECONDARY,
              size=10, ha="center", va="top", linespacing=1.4)
head_top = heads_top - 2.6

# Left head: global average, then the centre pixel joins
left_bottom = draw_layers(axes, left_x, head_top, average_part)
left_top = draw_arrow(axes, left_x, left_bottom, left_bottom - 0.8, shape_label(average_part[-1]))
join_bottom = draw_box(axes, left_x, left_top, NARROW, "torch.cat: side by side",
                       f"64 summaries + the centre's {n_channels}\nvalues, like cbind() in R", NO_WEIGHTS)
# The centre pixel's path: from the input batch, past the blocks, into the join
path_x = 1.3
join_middle = left_top - 0.6
axes.plot([trunk_x - WIDE / 2, path_x, path_x], [input_top - 0.6, input_top - 0.6, join_middle],
          color=INK_SECONDARY, lw=1.2, linestyle=(0, (4, 3)))
axes.annotate("", xy=(left_x - NARROW / 2, join_middle), xytext=(path_x, join_middle), arrowprops=ARROW)
axes.text(path_x + 0.3, input_top - 1.2,
          f"the centre pixel's own values:\npatches[:, :, {middle}, {middle}]\n"
          f"{shape_text((cnn_batch_size, n_channels))}\nskips the convolutions",
          color=INK_SECONDARY, size=9, va="top", family="monospace", linespacing=1.4)
left_top = draw_arrow(axes, left_x, join_bottom, join_bottom - 0.8, shape_text((cnn_batch_size, joined_width)))
left_bottom = draw_layers(axes, left_x, left_top, dense_part)

# Right head: flatten keeps position
right_bottom = draw_layers(axes, right_x, head_top, patch_head)

lowest = draw_training_tail(axes, 1.5, width - 1.5, [(left_x, left_bottom), (right_x, right_bottom)],
                            shape_text(patch_head[-1][3]) + "\none logit per patch",
                            counts["cnn_batches"], has_batch_norm=True,
                            optimizer_step=f"AdamW step (learning rate {learning_rates}): every weight "
                                           f"moves a little,\nand weight decay {weight_decays} shrinks it "
                                           "a little towards 0")
save_figure(figure, axes, width, height, lowest, "cnns.png")

# ---------------------------------------------------------------------------
# 8. The pipeline: from the CSV to a trained model and its test score
# ---------------------------------------------------------------------------
width, height = 40, 90
figure, axes = new_canvas(
    width, height, "The training pipeline: from the CSV to a scored model",
    f"train/run.py and train/loop.py, as configs/experiments/mlp_two_layer.yaml runs them, with the real "
    f"pixel counts (fold 1 of repeat 1 as the example).\nThe model inside is any of three families: mlps.png, cnns.png "
    "and unets.png show what happens inside \"the network\".", dashed_key=True)
# x positions, left to right: the three loops' frames and their go-round-again
# lines nest on the left; the main column; the test set's boxes and lane on the right
cv_left, cv_loop_x = 1.0, 1.8
epoch_left, epoch_loop_x = 2.8, 3.6
batch_left = 4.6
step_width, step_gap = 6.4, 0.6
row_left = batch_left + 0.8
row_right = row_left + 4 * step_width + 3 * step_gap
main_x, main_width = (row_left + row_right) / 2, 18.0
main_left, main_right = main_x - main_width / 2, main_x + main_width / 2
side_width = 8.4
side_x = main_right + 1.0 + side_width / 2
test_lane_x = side_x + side_width / 2 + 0.9

top = height - 5.6
top = draw_box(axes, main_x, top, main_width, f"{data['historical_table']}",
               f"{counts['pixels']:,} pixels (rows): the colleague's table")
top = draw_arrow(axes, main_x, top, top - 0.8)
top = draw_box(axes, main_x, top, main_width, "read_pixel_table (data/grid.py)",
               "cell_id from x/y on data.yaml's grid; Aspect → aspect_east, aspect_north;\n"
               "flowacc → log10, tpi → asinh (named by a suffix: flowacc_mean_log10, ...)\n"
               f"{n_variables} variables + {target} ({counts['burned_share']:.1%} burned)")
top = draw_arrow(axes, main_x, top, top - 0.8)
split_top = top
top = draw_box(axes, main_x, top, main_width, "The test set (data/blocks.py)",
               f"{counts['test_blocks']} whole {data['block_size_km']} km blocks, named in data.yaml "
               f"(test_blocks), about {counts['test'] / counts['pixels']:.0%}:\nthe same place whatever the "
               f"table (whole places: the test set is {counts['test_burned_share']:.1%} burned)")
# The test set goes to the side, and stays there until the very end
test_bottom = draw_box(axes, side_x, split_top, side_width, f"Test set: {counts['test']:,} pixels",
                       "set aside, not seen\nagain until the end")
axes.annotate("", xy=(side_x - side_width / 2, split_top - 0.6), xytext=(main_right, split_top - 0.6),
              arrowprops=ARROW)
top = draw_arrow(axes, main_x, top, top - 0.9, f"pool: {counts['pool']:,} pixels")
folds_top = top
top = draw_box(axes, main_x, top, main_width, "deal_folds (train/run.py, data/blocks.py)",
               f"{data['n_folds']} folds of whole blocks, about {counts['validation']:,} pixels each, "
               "stratified;\nand each fold's blocks into two halves, the same way (folds.parquet)")
planned_bottom = draw_box(axes, side_x, test_bottom - 0.5, side_width, f"{data['n_repeats']} repeats",
                          "the pool dealt again on\nblock grids shifted by\n"
                          f"{', '.join(str(offset) for offset in repeat_offsets_km)} km: new blocks,\n"
                          "folds and halves; the\ntest set stays put")

# Cross-validation: settings x folds. Its frame is drawn last, once its bottom is known
frame_top = min(top, planned_bottom) - 0.8
settings_text = " × ".join(f"{name.replace('_', ' ')} {' or '.join(str(value) for value in values)}"
                           for name, values in [("hidden_size", experiment["model"]["hidden_size"]),
                                                ("dropout", experiment["model"]["dropout"]),
                                                ("learning_rate", training_settings["learning_rate"])])
axes.annotate("", xy=(main_x, frame_top - 1.7), xytext=(main_x, top), arrowprops=ARROW)
top = frame_top - 1.7
fold_box_top = top
top = draw_box(axes, main_x, top, main_width, "One fold (fold 1 of repeat 1 here)",
               f"validation: fold 1, {counts['validation']:,} pixels in {counts['validation_blocks']} blocks: "
               f"half 1 {counts['half_1']:,}, half 2 {counts['half_2']:,}\n"
               f"training: folds 2-{data['n_folds']}, {counts['training']:,} pixels")
top = draw_arrow(axes, main_x, top, top - 0.8)
top = draw_box(axes, main_x, top, main_width, "MinMaxScaler, fitted on the training pixels only",
               "each variable's min and max from training, then (value − min) / (max − min)\n"
               "for training, validation and (CNN, U-Net) the whole grid")
top = draw_arrow(axes, main_x, top, top - 0.8)
top = draw_box(axes, main_x, top, main_width, "Balancing: the training pixels only",
               f"MLP, CNN (downsample): all {counts['training_burned']:,} burned + as many unburned at random = "
               f"{counts['balanced']:,} (50/50)\nU-Net: every training pixel, at its real share; "
               f"validation keeps its real share ({counts['validation_burned_share']:.1%} in fold 1)")
# Three ways into batches: rows of a table (MLP), or windows (CNN) and tiles
# (U-Net) cut from the whole grid (table_to_grid: every pixel, scaled, on
# the grid; 0 where no pixel)
fork_top = top
branch_width = 6.8
mlp_x, cnn_x, unet_x = main_x - 7.0, main_x, main_x + 7.0
branch_top = fork_top - 0.9
for x in (mlp_x, cnn_x, unet_x):
    axes.annotate("", xy=(x, branch_top), xytext=(main_x, fork_top), arrowprops=ARROW)
grid_text = f"{data['grid']['n_rows']:,} × {data['grid']['n_columns']:,} grid"
branch_bottoms = [
    draw_box(axes, mlp_x, branch_top, branch_width, "MLP: table_to_tensors",
             f"one row per pixel:\n({counts['balanced']:,}, {n_variables})"),
    draw_box(axes, cnn_x, branch_top, branch_width, "CNN: PatchDataset",
             f"the {patch_size} × {patch_size} window around\none pixel, cut from the\n"
             f"{grid_text}, {n_channels} channels"),
    draw_box(axes, unet_x, branch_top, branch_width, "U-Net: TileDataset",
             f"{tile_size} × {tile_size} tiles cut from the\n{grid_text}; labels on\n"
             "training pixels only (tiles.png)")]
top = min(branch_bottoms) - 0.9
for x, bottom in zip((mlp_x, cnn_x, unet_x), branch_bottoms):
    axes.annotate("", xy=(main_x, top), xytext=(x, bottom), arrowprops=ARROW)
top = draw_box(axes, main_x, top, main_width, "batch_loader: mini-batches",
               "training: a new random order every epoch; validation: in order\n"
               f"MLP: {mlp_batch_size:,} pixels per batch → {counts['mlp_batches']} batches; "
               f"CNN: {cnn_batch_size} patches → {counts['cnn_batches']:,} batches;\n"
               f"U-Net: {tiles_per_batch} tiles ({unet_batch_cells:,} cells) → {counts['unet_batches']} batches")

# The epoch loop, and inside it the batch loop: four steps in a row
epoch_frame_top = top - 0.8
batch_frame_top = epoch_frame_top - 1.1
step_top = batch_frame_top - 1.1
axes.annotate("", xy=(main_x, batch_frame_top), xytext=(main_x, top), arrowprops=ARROW)
steps = [("model(batch) → logits", "the network (mlps.png, cnns.png,\nunets.png), dropout on", WEIGHTS),
         ("BCEWithLogitsLoss", "how wrong (U-Net: on its\ntraining pixels only)", TRAINING_ONLY),
         ("loss.backward()", "the gradient of\nevery weight", TRAINING_ONLY),
         ("optimizer.step()", "AdamW: every weight\nmoves a little", TRAINING_ONLY)]
step_centres = [row_left + step_width / 2 + number * (step_width + step_gap) for number in range(len(steps))]
for number, ((title, detail, fill), x) in enumerate(zip(steps, step_centres)):
    step_bottom = draw_box(axes, x, step_top, step_width, title, detail, fill)
    if number > 0:
        axes.annotate("", xy=(x - step_width / 2, step_top - 0.6),
                      xytext=(x - step_width / 2 - step_gap, step_top - 0.6), arrowprops=ARROW)
# Next batch: from the update back to the model, under the row
under_row = step_bottom - 0.5
axes.plot([step_centres[-1], step_centres[-1], step_centres[0]], [step_bottom, under_row, under_row],
          color=INK_SECONDARY, lw=1.2)
axes.annotate("", xy=(step_centres[0], step_bottom), xytext=(step_centres[0], under_row), arrowprops=ARROW)
axes.text((step_centres[0] + step_centres[-1]) / 2, under_row - 0.15,
          f"next batch ({counts['mlp_batches']} per epoch for the MLP, {counts['cnn_batches']:,} for the CNN, "
          f"{counts['unet_batches']} for the U-Net)",
          color=INK_SECONDARY, size=9, ha="center", va="top", style="italic")
batch_frame_bottom = under_row - 0.8
draw_frame(axes, batch_left, batch_frame_top, row_right + 0.8, batch_frame_bottom,
           "train_one_epoch: every batch in turn (model.train())")
top = draw_arrow(axes, main_x, batch_frame_bottom, batch_frame_bottom - 0.8)
top = draw_box(axes, main_x, top, main_width, "predict_probabilities: half 1 of the validation fold",
               f"model.eval(): dropout off; sigmoid(logit) = P(burn) for its {counts['half_1']:,} pixels\n"
               "→ ROC AUC on half 1, the score early stopping watches")
top = draw_arrow(axes, main_x, top, top - 0.8)
stop_top = top
top = draw_box(axes, main_x, top, main_width, "Early stopping",
               "a better half-1 ROC AUC than every epoch before? keep a copy of the weights\n"
               f"{patience['mlp_two_layer']} epochs without one (CNN {patience['cnn_patch']}, U-Net "
               f"{patience['unet']}) → stop, and go back to the best epoch's weights")
epoch_frame_bottom = top - 0.6
draw_frame(axes, epoch_left, epoch_frame_top, row_right + 1.6, epoch_frame_bottom,
           f"fit (train/loop.py): epoch after epoch, up to {training_settings['max_epochs']:,}")
draw_loop_back(axes, epoch_loop_x, stop_top - 0.6, (batch_frame_top + batch_frame_bottom) / 2,
               main_left, batch_left, "next epoch")
top = draw_arrow(axes, main_x, epoch_frame_bottom, epoch_frame_bottom - 0.8)
record_top = top
top = draw_box(axes, main_x, top, main_width, "Score and record the fold",
               "the best epoch's model predicts the whole validation fold; ROC AUC, average precision, ...\n"
               "on half 2, which had no say in the epoch (cv_folds.csv; half 1's ROC AUC beside it);\n"
               "every epoch (cv_history.csv); every validation pixel's probability (cv_predictions.parquet)")
cv_frame_bottom = top - 0.6
draw_frame(axes, cv_left, frame_top, row_right + 2.4, cv_frame_bottom,
           # Short lines: the arrow into the frame runs down its middle
           f"Cross-validation (run.py step b): every setting on every fold of every repeat,\n"
           f"{counts['settings']} × {data['n_folds']} × {data['n_repeats']} = "
           f"{counts['settings'] * data['n_folds'] * data['n_repeats']} models, each from fresh weights "
           f"(seed {seed})\nsettings: {settings_text}")
draw_loop_back(axes, cv_loop_x, record_top - 0.6, fold_box_top - 0.6, main_left, main_left,
               "next fold, next setting, next repeat")
top = draw_arrow(axes, main_x, cv_frame_bottom, cv_frame_bottom - 0.8)

# After cross-validation
top = draw_box(axes, main_x, top, main_width, "Pick the setting",
               f"the highest mean half-2 ROC AUC over its {data['n_repeats']} repeats × {data['n_folds']} folds "
               "(cv_results.csv)")
top = draw_arrow(axes, main_x, top, top - 0.8)
top = draw_box(axes, main_x, top, main_width, "Final model (run.py step c)",
               f"the same recipe on the whole pool: scaler fitted on all {counts['pool']:,} pool pixels,\n"
               f"balanced as above, trained for the median of its {data['n_repeats'] * data['n_folds']} best epochs;\n"
               "no early stopping: the test set must not steer training")
top = draw_arrow(axes, main_x, top, top - 0.8)
saved_top = top
top = draw_box(axes, main_x, top, main_width, "model.pt + scaler.pkl",
               "the single final model's weights and scaler")
top = draw_arrow(axes, main_x, top, top - 0.8)
saved_top = top
n_models = N_STARTS * data["n_folds"] * data["n_repeats"]
top = draw_box(axes, main_x, top, main_width, "Ensemble (run.py step d)",
               f"the chosen setting from {N_STARTS} random starts on every fold of every repeat: "
               f"{N_STARTS} × {data['n_folds']} × {data['n_repeats']} = {n_models} models,\n"
               "each stopped early on its own fold's half 1, each saved with its scaler (ensemble/);\n"
               "their predictions averaged pixel by pixel: what predict.py will load")
draw_box(axes, side_x, saved_top, side_width, "Test set scored once",
         f"the final model, and the\n{n_models} models' average: ROC\nAUC, average precision, ...")
axes.annotate("", xy=(side_x - side_width / 2, saved_top - 0.6), xytext=(main_right, saved_top - 0.6),
              arrowprops=ARROW)
# The test set's lane: from its box at the top, down the right, into the scoring
axes.plot([side_x + side_width / 2, test_lane_x, test_lane_x],
          [split_top - 0.6, split_top - 0.6, saved_top - 0.6], color=INK_SECONDARY, lw=1.2)
axes.annotate("", xy=(side_x + side_width / 2, saved_top - 0.6), xytext=(test_lane_x, saved_top - 0.6),
              arrowprops=ARROW)
axes.text(test_lane_x + 0.25, (split_top + saved_top) / 2, "the test set, untouched until here",
          color=INK_SECONDARY, size=9, rotation=270, ha="left", va="center", style="italic")
top = draw_arrow(axes, main_x, top, top - 0.8)
lowest = draw_box(axes, main_x, top, main_width, "predict.py",
                  f"future climate drivers → each of the {n_models} models with its own scaler → their "
                  "average → burn-probability GeoTIFF",
                  dashed=True)
save_figure(figure, axes, width, height, lowest, "pipeline.png")

# ---------------------------------------------------------------------------
# 9. The U-Net: down, the bottom, up, and the skips across
# ---------------------------------------------------------------------------
unet_batch = torch.rand(tiles_per_batch, n_channels, tile_size, tile_size)
unet = UNet(n_channels, base_maps, dropout)
unet_records = record_layers(unet, unet_batch)
levels = unet.levels


def part(prefix):
    """The records of one named part of the U-Net, e.g. down.0: the first level's two convolutions."""
    return [record for record in unet_records if record[0] == prefix or record[0].startswith(prefix + ".")]


def part_weights(records):
    """All learned numbers in one part."""
    return sum(record[4] for record in records)


def convolution_lines(records):
    """One line per 3 x 3 convolution of a part (each comes with BatchNorm and ReLU in convolution_pair)."""
    return "\n".join(f"Conv2d {layer.in_channels} → {layer.out_channels} maps, 3 × 3, BatchNorm, ReLU"
                     for _, layer, _, _, _ in records
                     if isinstance(layer, nn.Conv2d) and layer.kernel_size[0] == 3)


def draw_arrow_up(axes, x, bottom, top, label=""):
    """An arrow straight up from bottom to top at x, with a label on its left; returns top."""
    axes.annotate("", xy=(x, top), xytext=(x, bottom), arrowprops=ARROW)
    if label:
        axes.text(x - 0.25, (top + bottom) / 2, label, color=INK_SECONDARY, size=9,
                  va="center", ha="right", family="monospace", linespacing=1.3)
    return top


def measured_field(model, side=176, n_tiles=4):
    """How many input rows can change one output cell in the middle of a big tile: from gradients.

    The gradient of the middle cell's logit is non-zero exactly at the
    input cells it depends on (in evaluation mode, where the tiles of a
    batch don't affect each other); several random tiles, so no ReLU
    happening to be off hides a cell.
    """
    model.eval()
    tiles = torch.rand(n_tiles, n_channels, side, side, requires_grad=True)
    model(tiles)[:, 0, side // 2, side // 2].sum().backward()
    rows = tiles.grad.abs().sum(dim=(0, 1, 3)).nonzero()
    return int(rows.max() - rows.min() + 1)


# How far a cell sees on the way down: each 3 x 3 convolution adds 2 x jump
# cells, each 2 x 2 pooling adds 1 x jump and doubles the jump
field, jump, level_fields, pooled_fields = 1, 1, [], []
for level in range(levels + 1):          # the levels, then the bottom
    field += 2 * 2 * jump                # two convolutions
    level_fields.append(field)
    if level < levels:
        field += jump
        jump *= 2
        pooled_fields.append(field)
output_field = measured_field(UNet(n_channels, base_maps, dropout))
print("cells seen per level:", level_fields, "after pooling:", pooled_fields, "output:", output_field)

other_tile = min(unet_experiment["model"]["tile_size"])
other_maps = max(unet_experiment["model"]["base_maps"])
width, height = 40, 72
figure, axes = new_canvas(
    width, height, "The U-Net: a whole tile at once",
    f"models/unet.py at base maps {base_maps}, tile {tile_size}, dropout {dropout}. A batch is {tiles_per_batch} "
    f"tiles ({unet_batch_cells:,} cells) cut from the whole grid (TileDataset, tiles.png),\n"
    f"each {tile_size} × {tile_size} cells and {n_channels} channels deep ({n_variables} scaled variables + valid). "
    "Shapes are (tiles, channels or maps, rows, columns).\n"
    f"The grid search also tries {other_maps} maps and {other_tile}-cell tiles: other sizes, the same shape. "
    f"{total_weights(unet):,} weights in all.")
enc_x, dec_x, mid_x = 8.0, 31.5, 19.75
row_gap, row_height = 1.3, 2.6               # the tallest box in a row has 4 detail lines

# The input (top left) and the head (top right) share the first row
input_top = height - 6.0
draw_box(axes, enc_x, input_top, WIDE, "A batch of tiles",
         f"{tiles_per_batch} tiles of {tile_size} × {tile_size} cells,\n"
         f"{n_channels} values per cell", GREY)
head = part("head")
head_layer = head[0][1]
head_bottom = draw_box(axes, dec_x, input_top, WIDE, f"Conv2d 1 × 1, {head_layer.in_channels} → 1",
                       f"a dense layer on each cell's own\n{head_layer.in_channels} values: one logit per cell\n"
                       f"{part_weights(head)} weights", WEIGHTS)

# Row tops: a level row, then a pooling row, for each level; then the bottom
level_tops, pool_tops = [], []
top = head_bottom - row_gap
for level in range(levels):
    level_tops.append(top)
    top -= row_height + row_gap
    pool_tops.append(top)
    top -= row_height + row_gap
bottom_top = top

# Down: the encoder, on the left
axes.text(enc_x, input_top + 0.9, "Down: what is there", color=INK, size=13, weight="bold", ha="center")
axes.text(dec_x, input_top + 0.9, "Up: where, cell by cell", color=INK, size=13, weight="bold", ha="center")
draw_arrow(axes, enc_x, input_top - 1.7, level_tops[0], shape_text(unet_batch.shape))
pool_bottoms = []
for level in range(levels):
    down = part(f"down.{level}")
    level_bottom = draw_box(axes, enc_x, level_tops[level], WIDE, f"Level {level + 1}: two convolutions",
                            f"{convolution_lines(down)}\n{part_weights(down):,} weights", WEIGHTS)
    draw_arrow(axes, enc_x, level_bottom, pool_tops[level],
               f"{shape_text(down[-1][3])}\neach cell sees {level_fields[level]} × {level_fields[level]}")
    pool_bottoms.append(draw_box(axes, enc_x, pool_tops[level], NARROW, "MaxPool 2 × 2",
                                 "the largest of each 2 × 2\nsquare: half the rows, columns", NO_WEIGHTS))
    pooled_shape = (down[-1][3][0], down[-1][3][1], down[-1][3][2] // 2, down[-1][3][3] // 2)
    if level < levels - 1:
        draw_arrow(axes, enc_x, pool_bottoms[level], level_tops[level + 1],
                   f"{shape_text(pooled_shape)}\neach cell sees {pooled_fields[level]} × {pooled_fields[level]}")

# The bottom, in the middle: two convolutions, then dropout
bottom = part("bottom")
bottom_convolutions = [record for record in bottom if not isinstance(record[1], nn.Dropout2d)]
bottom_dropout = [record for record in bottom if isinstance(record[1], nn.Dropout2d)][0][1]
bottom_box_bottom = draw_box(axes, mid_x, bottom_top, WIDE, "The bottom: two convolutions",
                             f"{convolution_lines(bottom_convolutions)}\n"
                             f"{part_weights(bottom_convolutions):,} weights", WEIGHTS)
entry_y = bottom_top - 0.7
axes.plot([enc_x, enc_x], [pool_bottoms[-1], entry_y], color=INK_SECONDARY, lw=1.2)
axes.annotate("", xy=(mid_x - WIDE / 2, entry_y), xytext=(enc_x, entry_y), arrowprops=ARROW)
axes.text(enc_x + 0.25, (pool_bottoms[-1] + entry_y) / 2,
          f"{shape_text(pooled_shape)}\neach cell sees {pooled_fields[-1]} × {pooled_fields[-1]}",
          color=INK_SECONDARY, size=9, va="center", family="monospace", linespacing=1.3)
dropout_top = draw_arrow(axes, mid_x, bottom_box_bottom, bottom_box_bottom - 1.1,
                         f"{shape_text(bottom_convolutions[-1][3])}\n"
                         f"each cell sees {level_fields[-1]} × {level_fields[-1]}")
dropout_bottom = draw_box(axes, mid_x, dropout_top, NARROW, f"Dropout2d {bottom_dropout.p}",
                          f"whole maps off at random\n({bottom_dropout.p:.0%}); off in evaluation",
                          TRAINING_ONLY)
# From the bottom across to the way up
exit_y = dropout_top - 0.7
axes.plot([mid_x + NARROW / 2, dec_x], [exit_y, exit_y], color=INK_SECONDARY, lw=1.2)

# Up: the decoder, on the right, deepest first; each level's skip comes across
previous_top, previous_y = exit_y, exit_y   # where the arrow into the next up box starts
for step_number, level in enumerate(reversed(range(levels))):
    up, merge = part(f"up.{step_number}"), part(f"merge.{step_number}")
    upsample_conv = [record for record in up if isinstance(record[1], nn.Conv2d)][0][1]
    up_bottom = draw_box(axes, dec_x, pool_tops[level], WIDE, "Upsample × 2, then Conv2d 1 × 1",
                         "bilinear: each new cell a weighted mean of\nits neighbours (no weights); then "
                         f"{upsample_conv.in_channels} → {upsample_conv.out_channels} maps\n"
                         f"{part_weights(up):,} weights", WEIGHTS)
    draw_arrow_up(axes, dec_x, previous_top, up_bottom,
                  shape_text(bottom_convolutions[-1][3] if step_number == 0 else part(f"merge.{step_number - 1}")[-1][3]))
    stacked = merge[0][2][1]                 # the maps going into the first convolution
    merge_bottom = draw_box(axes, dec_x, level_tops[level], WIDE, "Stack the skip, two convolutions",
                            f"torch.cat: {stacked // 2} upsampled + level {level + 1}'s {stacked // 2} kept "
                            f"= {stacked} maps\n{convolution_lines(merge)}\n{part_weights(merge):,} weights",
                            WEIGHTS)
    draw_arrow_up(axes, dec_x, pool_tops[level], merge_bottom, shape_text(up[-1][3]))
    # The skip: level's kept maps straight across
    skip_y = level_tops[level] - 0.7
    axes.annotate("", xy=(dec_x - WIDE / 2, skip_y), xytext=(enc_x + WIDE / 2, skip_y), arrowprops=ARROW)
    axes.text((enc_x + dec_x) / 2, skip_y + 0.15,
              f"skip: level {level + 1}'s {stacked // 2} maps, as they were",
              color=INK_SECONDARY, size=9, ha="center", va="bottom", style="italic")
    previous_top = level_tops[level]
draw_arrow_up(axes, dec_x, level_tops[0], head_bottom, shape_text(part("merge.2")[-1][3]))

# The logits: from the head down the right-hand side to the training tail
lane_x = dec_x + WIDE / 2 + 1.2
tail_line_y = dropout_bottom - 1.4
axes.plot([dec_x + WIDE / 2, lane_x, lane_x], [input_top - 0.7, input_top - 0.7, tail_line_y],
          color=INK_SECONDARY, lw=1.2)
axes.text(lane_x + 0.25, (input_top + tail_line_y) / 2,
          f"{shape_text(head[0][3])}: one logit per cell; each depends on up to {output_field} × "
          f"{output_field} input cells, as far as its tile reaches",
          color=INK_SECONDARY, size=9, rotation=270, ha="left", va="center", style="italic")
left, right = 1.5, lane_x
box_width = (right - left) / 2 - 0.4
box_centres = [left + (right - left) / 4, left + 3 * (right - left) / 4]
axes.plot([box_centres[0], lane_x], [tail_line_y, tail_line_y], color=INK_SECONDARY, lw=1.2)
for x in box_centres:
    draw_arrow(axes, x, tail_line_y, tail_line_y - 0.7)


def either(values):
    """[0.001, 0.0005, 0.0001] -> '0.001, 0.0005 or 0.0001'."""
    values = [f"{value:g}" for value in values]
    return values[0] if len(values) == 1 else ", ".join(values[:-1]) + " or " + values[-1]


unet_rates = either(unet_experiment["training"]["learning_rate"])
unet_decays = either(unet_experiment["training"]["weight_decay"])
training_bottom = draw_box(
    axes, box_centres[0], tail_line_y - 0.7, box_width, "Training: the masked loss, one weight update",
    "MaskedBCEWithLogitsLoss: log loss over the cells with a label\n"
    "(the training pixels); the rest (−1: no data, other folds,\nthe test set) counts for nothing\n"
    f"loss.backward(), then AdamW (learning rate {unet_rates};\nweight decay {unet_decays})\n"
    f"{counts['unet_batches']} batches = {counts['unet_batches']} weight updates per epoch\n"
    f"(fold 1: the {counts['unet_tiles']:,} tiles that hold a training pixel)", TRAINING_ONLY)
prediction_bottom = draw_box(
    axes, box_centres[1], tail_line_y - 0.7, box_width, "Prediction (evaluation mode)",
    "dropout off, BatchNorm on its kept averages\n"
    "sigmoid(logit) = P(burn), every cell of a tile at once\n"
    "each pixel taken from the tile it sits most\ncentrally in (tiles.png)\n"
    "for the validation pixels after each epoch,\nand for the test set once at the end", GREY)
save_figure(figure, axes, width, height, min(training_bottom, prediction_bottom), "unets.png")


# ---------------------------------------------------------------------------
# 10. How the U-Net sees the map: tiles on a real piece of the grid
# ---------------------------------------------------------------------------
step, margin = tile_size // 2, tile_size // 4
n_rows, n_columns = grid_shape
cell_km = data["grid"]["cell_size_m"] / 1000
# Every cell's part when fold 1 of repeat 1 validates, laid on the grid by
# cell_id (cell_id - 1 is the position, row by row, as in table_to_grid)
NO_PIXEL, TRAINING_PIXEL, VALIDATION_PIXEL, TEST_PIXEL = 0, 1, 2, 3
roles = np.full(n_rows * n_columns, NO_PIXEL, dtype=np.int8)
for role, pixels in ((TEST_PIXEL, test), (VALIDATION_PIXEL, validation), (TRAINING_PIXEL, training)):
    roles[pixels["cell_id"].to_numpy() - 1] = role
roles = roles.reshape(grid_shape)

# The example: a training tile with training, validation and no-pixel cells
# all well represented, whose neighbours to the right, below and on the
# diagonal are training tiles too (for the overlap panel), away from the
# grid's edges
corners = training_tiles.corners.tolist()
known = {tuple(corner) for corner in corners}
example, example_score = None, -1.0
for top, left in corners:
    region_fits = (top - margin >= 0 and left - margin >= 0
                   and top + tile_size + step + margin <= n_rows and left + tile_size + step + margin <= n_columns)
    neighbours = all((top + down, left + across) in known for down, across in ((0, step), (step, 0), (step, step)))
    if not (region_fits and neighbours):
        continue
    window = roles[top:top + tile_size, left:left + tile_size]
    share = np.bincount(window.ravel(), minlength=4) / window.size
    score = min(share[NO_PIXEL], share[TRAINING_PIXEL], share[VALIDATION_PIXEL])
    if score > example_score:
        example, example_score = (top, left), score
top, left = example
_, example_labels, _ = training_tiles[corners.index([top, left])]
print("example tile at", example, "shares:",
      np.round(np.bincount(roles[top:top + tile_size, left:left + tile_size].ravel(), minlength=4)
               / tile_size ** 2, 2))

# The piece of map shown: the example tile, its neighbours, and a margin
region_top, region_left = top - margin, left - margin
region_side = tile_size + step + 2 * margin
region = roles[region_top:region_top + region_side, region_left:region_left + region_side]
region_extent = (region_left - 0.5, region_left + region_side - 0.5,
                 region_top + region_side - 0.5, region_top - 0.5)   # columns across, rows down: north up
BURNED = TRAINING_ONLY                                               # the orange, here for burned cells
role_colours = ListedColormap([GREY, WEIGHTS, NO_WEIGHTS, INK_SECONDARY])
label_colours = ListedColormap([GREY, WEIGHTS, BURNED])


def tile_outline(axes, top, left, side, **style):
    """A square outline around grid rows top to top + side - 1 (and the same columns)."""
    axes.add_patch(Rectangle((left - 0.5, top - 0.5), side, side, fill=False, **style))


def map_panel(position, title, caption, background_alpha=1.0):
    """One panel: the piece of map coloured by each cell's part, a title above and a caption below."""
    axes = figure.add_axes(position, facecolor=SURFACE)
    axes.imshow(region, cmap=role_colours, vmin=0, vmax=3, interpolation="nearest",
                extent=region_extent, alpha=background_alpha)
    axes.set_xticks([])
    axes.set_yticks([])
    for spine in axes.spines.values():
        spine.set_visible(False)
    axes.set_title(title, color=INK, size=12.5, weight="bold", loc="left", pad=8)
    axes.text(0, -0.025, caption, transform=axes.transAxes, color=INK_SECONDARY, size=10,
              va="top", linespacing=1.45)
    return axes


figure = plt.figure(figsize=(13, 15), facecolor=SURFACE)
figure.text(0.04, 0.975, "How the U-Net sees the map: tiles", color=INK, size=20, weight="bold", va="top")
figure.text(0.04, 0.948,
            f"TileDataset (data/batching.py) on a real piece of the grid, fold 1 of repeat 1 validating: "
            f"tiles of {tile_size} × {tile_size} cells ({tile_size * cell_km:.0f} km).\n"
            f"A tile carries every cell's {n_variables} variables; only its labels are limited. North is up.",
            color=INK_SECONDARY, size=11, va="top", linespacing=1.5)
role_key = [Patch(facecolor=colour, label=label) for colour, label in (
    (WEIGHTS, "training pixel (folds 2-4)"), (NO_WEIGHTS, "validation pixel (fold 1)"),
    (INK_SECONDARY, "test pixel"), (GREY, "no pixel (not forest, or outside the domain)"))]
figure.legend(handles=role_key, loc="upper left", bbox_to_anchor=(0.035, 0.915), ncol=4, frameon=False,
              labelcolor=INK_SECONDARY, fontsize=10, handlelength=1.2, columnspacing=1.6)

# (a) The example tile, where it lies
axes = map_panel([0.05, 0.50, 0.42, 0.36], "1. A training tile",
                 f"Any tile holding a training pixel is a training sample ({counts['unet_tiles']:,} for this "
                 f"fold).\nIt is cut whole from the grid: its validation and no-pixel\ncells are inputs too.")
tile_outline(axes, top, left, tile_size, edgecolor=INK, linewidth=2.2)
bar_top = region_top + region_side - 5
axes.add_patch(Rectangle((region_left + 1.5, bar_top - 10), step + 5, 13, facecolor=SURFACE, alpha=0.85,
                         edgecolor="none"))
axes.plot([region_left + 4, region_left + 4 + step], [bar_top, bar_top], color=INK, lw=2.5)
axes.text(region_left + 4 + step / 2, bar_top - 2, f"{step} cells = {step * cell_km:.1f} km", color=INK,
          size=9.5, ha="center", va="bottom")

# (b) Its labels
axes = figure.add_axes([0.54, 0.50, 0.42, 0.36], facecolor=SURFACE)
label_codes = (example_labels.cpu().numpy() - IGNORED_LABEL).astype(int)   # -1, 0, 1 -> 0, 1, 2
axes.imshow(label_codes, cmap=label_colours, vmin=0, vmax=2, interpolation="nearest",
            extent=(left - 0.5, left + tile_size - 0.5, top + tile_size - 0.5, top - 0.5))
axes.set_xticks([])
axes.set_yticks([])
for spine in axes.spines.values():
    spine.set_color(INK)
    spine.set_linewidth(2.2)
axes.set_title("2. What the loss sees: the tile's labels", color=INK, size=12.5, weight="bold", loc="left", pad=8)
axes.text(0, -0.025,
          f"Training pixels keep their label, 0 or 1. Every other cell gets {IGNORED_LABEL:g}\n"
          "and the masked loss skips it: a validation or test label never\nreaches training.",
          transform=axes.transAxes, color=INK_SECONDARY, size=10, va="top", linespacing=1.45)
label_key = [Patch(facecolor=colour, label=label) for colour, label in (
    (WEIGHTS, "0: unburned"), (BURNED, "1: burned"), (GREY, f"{IGNORED_LABEL:g}: ignored"))]
axes.legend(handles=label_key, loc="upper left", bbox_to_anchor=(0.0, -0.13), ncol=3, frameon=False,
            labelcolor=INK_SECONDARY, fontsize=10, handlelength=1.2)

# (c) Tiles every half tile
axes = map_panel([0.05, 0.05, 0.42, 0.36], "3. Tiles every half tile",
                 f"A new tile starts every {step} cells ({step * cell_km:.1f} km) across and down, so\n"
                 "tiles overlap by half: the shaded square lies in all four drawn,\n"
                 "and each pixel is trained on in about four tiles.", background_alpha=0.4)
axes.add_patch(Rectangle((left + step - 0.5, top + step - 0.5), step, step, facecolor=INK, alpha=0.35,
                         edgecolor="none"))
for (down, across), style in zip(((0, 0), (0, step), (step, 0), (step, step)),
                                 ("-", (0, (5, 3)), (0, (1, 2)), (0, (6, 2, 1, 2)))):
    inset = 0.8 * (down // step + across // step)    # nudged apart, so shared edges stay visible
    tile_outline(axes, top + down + inset, left + across + inset, tile_size - 2 * inset,
                 edgecolor=INK, linewidth=1.8, linestyle=style)

# (d) Prediction: the central squares
axes = map_panel([0.54, 0.05, 0.42, 0.36], "4. Prediction: from the most central tile",
                 f"The tiles' central squares ({step} × {step} cells) cover the map, every cell\n"
                 f"once. A pixel is predicted from the tile around its square, so it\n"
                 f"sees at least {margin} cells ({margin * cell_km:.0f} km) of map on every side.",
                 background_alpha=0.4)
first_line = -(-region_top // step) * step       # the lattice's lines in view: multiples of step
for line in range(first_line, region_top + region_side, step):
    axes.axhline(line - 0.5, color=INK_SECONDARY, lw=0.8)
first_line = -(-region_left // step) * step
for line in range(first_line, region_left + region_side, step):
    axes.axvline(line - 0.5, color=INK_SECONDARY, lw=0.8)
square_top = (region_top + region_side // 2) // step * step   # the square holding the middle of the view
square_left = (region_left + region_side // 2) // step * step
axes.add_patch(Rectangle((square_left - 0.5, square_top - 0.5), step, step, facecolor=INK, alpha=0.35,
                         edgecolor=INK, linewidth=2))
tile_outline(axes, square_top - margin, square_left - margin, tile_size, edgecolor=INK, linewidth=2,
             linestyle=(0, (5, 3)))
axes.set_xlim(region_extent[0], region_extent[1])
axes.set_ylim(region_extent[2], region_extent[3])
figure.savefig(output_dir / "tiles.png", dpi=130, facecolor=SURFACE)

print("figures in", output_dir)
