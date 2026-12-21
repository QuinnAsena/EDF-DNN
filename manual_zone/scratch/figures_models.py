"""What our models look like: the training pipeline, the MLPs and the CNNs, drawn from the code.

Textbook diagrams (e.g. manual_zone/artifacts/) show a generic network and
leave out how it is trained. These figures show this project's models as
they are:

- pipeline.png : from the CSV to a trained model and its test score: test
                 set, folds and halves of whole blocks, repeats, scaling,
                 downsampling, batches, the epoch loop, early stopping on
                 half 1, scores on half 2, the final model (train/run.py,
                 train/loop.py).
- mlps.png     : the three MLPs (models/mlp.py), layer by layer.
- cnns.png     : CentreContextCNN and PatchCNN (models/cnn.py): the same
                 convolution blocks, then their two different heads.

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
import pandas as pd
import torch
import yaml
from matplotlib.patches import FancyBboxPatch
from torch import nn

from edf_dnn.data.grid import read_pixel_table
from edf_dnn.data.source import historical_table_path, load_data_config
from edf_dnn.data.splits import downsample
from edf_dnn.models.cnn import CentreContextCNN, PatchCNN
from edf_dnn.models.mlp import FeedforwardSingle, FeedforwardTapered, FeedforwardTwo
from edf_dnn.train.run import fold_split, grid_settings, make_splits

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
    f"pixel counts (fold 1 of repeat 1 as the example).\nThe model inside is either family: mlps.png and cnns.png show "
    "what happens inside \"the network\".", dashed_key=True)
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
               "cell_id from x/y on data.yaml's grid; Aspect → aspect_east, aspect_north\n"
               f"{n_variables} variables + {target} ({counts['burned_share']:.1%} burned)")
top = draw_arrow(axes, main_x, top, top - 0.8)
split_top = top
top = draw_box(axes, main_x, top, main_width, "hold_out_test_blocks (data/blocks.py)",
               f"whole {data['block_size_km']} km blocks, about {data['test_fraction']:.0%}: "
               f"{counts['test_blocks']} blocks, stratified\n(whole places: the test set is "
               f"{counts['test_burned_share']:.1%} burned)")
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
               "for training, validation and (CNN) the whole grid")
top = draw_arrow(axes, main_x, top, top - 0.8)
top = draw_box(axes, main_x, top, main_width, "downsample: the training pixels only",
               f"all {counts['training_burned']:,} burned + as many unburned at random = "
               f"{counts['balanced']:,} (50/50)\nvalidation keeps its real share "
               f"({counts['validation_burned_share']:.1%} in fold 1), as the map will")
# Two ways into batches: rows of a table (MLP), or windows cut from the grid (CNN)
fork_top = top
mlp_x, cnn_x, branch_width = main_x - 4.8, main_x + 4.8, 8.8
branch_top = fork_top - 0.9
for x in (mlp_x, cnn_x):
    axes.annotate("", xy=(x, branch_top), xytext=(main_x, fork_top), arrowprops=ARROW)
mlp_bottom = draw_box(axes, mlp_x, branch_top, branch_width, "MLP: table_to_tensors",
                      f"one row per pixel:\n({counts['balanced']:,}, {n_variables})")
cnn_bottom = draw_box(axes, cnn_x, branch_top, branch_width, "CNN: table_to_grid + PatchDataset",
                      f"all pixels on the {data['grid']['n_rows']:,} × {data['grid']['n_columns']:,}\n"
                      f"grid, {n_channels} channels, 0 where no pixel;\n"
                      f"a sample = the {patch_size} × {patch_size} window\naround one pixel")
top = min(mlp_bottom, cnn_bottom) - 0.9
for x, bottom in ((mlp_x, mlp_bottom), (cnn_x, cnn_bottom)):
    axes.annotate("", xy=(main_x, top), xytext=(x, bottom), arrowprops=ARROW)
top = draw_box(axes, main_x, top, main_width, "batch_loader: mini-batches",
               "training: a new random order every epoch; validation: in order\n"
               f"MLP: {mlp_batch_size:,} pixels per batch → {counts['mlp_batches']} batches; "
               f"CNN: {cnn_batch_size} patches → {counts['cnn_batches']:,} batches")

# The epoch loop, and inside it the batch loop: four steps in a row
epoch_frame_top = top - 0.8
batch_frame_top = epoch_frame_top - 1.1
step_top = batch_frame_top - 1.1
axes.annotate("", xy=(main_x, batch_frame_top), xytext=(main_x, top), arrowprops=ARROW)
steps = [("model(batch) → logits", "the network (mlps.png,\ncnns.png), dropout on", WEIGHTS),
         ("BCEWithLogitsLoss", "how wrong, against\nthe batch's labels", TRAINING_ONLY),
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
          f"next batch ({counts['mlp_batches']} per epoch for the MLP, {counts['cnn_batches']:,} for the CNN)",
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
               f"{training_settings['patience']} epochs without one → stop, and go back to the "
               "best epoch's weights")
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
               f"downsampled, trained for the median of its {data['n_repeats'] * data['n_folds']} best epochs;\n"
               "no early stopping: the test set must not steer training")
top = draw_arrow(axes, main_x, top, top - 0.8)
saved_top = top
top = draw_box(axes, main_x, top, main_width, "model.pt + scaler.pkl",
               "the weights and the scaler: what predict.py will load")
draw_box(axes, side_x, saved_top, side_width, "Test set scored once",
         "ROC AUC, average precision,\n... (test_results.csv)")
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
                  "future climate drivers → the same scaler → the model → burn-probability GeoTIFF",
                  dashed=True)
save_figure(figure, axes, width, height, lowest, "pipeline.png")
print("figures in", output_dir)
