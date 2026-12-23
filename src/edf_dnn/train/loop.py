"""The training loop: train on mini-batches, check on validation pixels, stop early.

Contents
--------
- choose_device           : the GPU if there is one, else the CPU; also fixes the GPU's
                            number precision (set_float_precision).
- set_float_precision     : TF32 for convolutions, full float32 for matrix products.
- MaskedBCEWithLogitsLoss : the usual loss, over the cells that have a label only
                            (the U-Net's tiles; cells labelled -1 count for nothing).
- train_one_epoch         : one pass over the training batches, updating the weights after each.
- predict_probabilities   : burn probability for every pixel in a loader, with its
                            label and cell_id (validation, test or, later, future pixels).
- fit                     : train_one_epoch + predict_probabilities, epoch after epoch,
                            until validation ROC AUC stops improving; the model keeps
                            its best epoch's weights.

Early stopping watches validation ROC AUC, not validation loss: with
downsampled training, the validation loss wobbles up and down while the
ranking keeps improving (see NOTES.md, 2026-11-19).
"""

import copy

import pandas as pd
import torch
from torch.nn import functional

from edf_dnn.train.metrics import compute_metrics


def set_float_precision():
    """Fix how precisely the GPU multiplies: TF32 in convolutions, full float32 in matrix products.

    TF32 (TensorFloat-32) is a shortcut format of NVIDIA GPUs: inside a
    convolution's multiplications it keeps about 3 significant digits
    instead of float32's 7, then adds up at full precision. Faster, and
    training doesn't suffer. These are PyTorch 2.14's own defaults (the CNN
    and MLP runs used them); written down here so a newer PyTorch or another
    GPU can't change them silently. The one visible effect: a CNN pixel's
    probability can shift by up to 0.0025 with the batch it is predicted in
    (NOTES 2026-12-22). No effect on the CPU.
    """
    torch.backends.cudnn.conv.fp32_precision = "tf32"    # convolutions (the CNN, the U-Net)
    torch.backends.cuda.matmul.fp32_precision = "ieee"   # matrix products (the MLPs' layers, the dense heads)


def choose_device(setting="auto"):
    """Where the model and data live: "auto" picks the GPU if there is one, else the CPU.

    "cpu" or "cuda" force one. Everything else just moves tensors to this
    device, so the same code runs on the laptop (CPU) and on Casper (GPU).
    Every run and check starts here, so the GPU's number precision is fixed
    here too (set_float_precision).
    """
    set_float_precision()
    if setting == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(setting)


class MaskedBCEWithLogitsLoss(torch.nn.Module):
    """Binary cross-entropy over the cells labelled 0 or 1; cells labelled -1 count for nothing.

    A U-Net predicts every cell of a tile, but only some cells may teach it:
    the fold's training pixels. Every other cell (no data, validation and
    test pixels) carries the label -1 (data/batching.py, TileDataset), and
    this loss leaves it out: the usual BCEWithLogitsLoss, on the counted
    cells alone. A left-out cell then moves no weight at all. PyTorch's loss
    for several classes has this built in (ignore_index); the binary one
    hasn't, hence this class. For labels that are all 0 or 1 (the MLPs and
    the CNN) it is BCEWithLogitsLoss.
    """

    def forward(self, logits, labels):
        counted = labels >= 0   # True where the cell has a label, like !is.na() in R
        return functional.binary_cross_entropy_with_logits(logits[counted], labels[counted])


def train_one_epoch(model, loader, loss_function, optimizer, device):
    """One pass over all training batches, updating the weights after each batch.

    Returns the mean training loss over the epoch's pixels (for a U-Net, its
    labelled cells: MaskedBCEWithLogitsLoss).
    """
    model.train()   # training mode: dropout on
    total_loss, pixel_count = 0.0, 0
    for features, labels, _ in loader:   # cell_ids are not needed for training
        features, labels = features.to(device), labels.to(device)
        optimizer.zero_grad()                     # clear the last batch's gradients
        # One logit per pixel: (batch, 1) -> (batch,); a U-Net's one per
        # cell of each tile: (tiles, 1, tile, tile) -> (tiles, tile, tile)
        logits = model(features).squeeze(1)
        loss = loss_function(logits, labels)      # how wrong, on average, on this batch
        loss.backward()                           # gradients: which way to move each weight
        optimizer.step()                          # move every weight a small step that way
        # Weight each batch's loss by the pixels it counted (the last batch
        # is smaller; a tile counts only its labelled cells, those not -1)
        counted = int((labels >= 0).sum())
        total_loss += loss.item() * counted
        pixel_count += counted
    return total_loss / pixel_count


def predict_probabilities(model, loader, device):
    """Predicted burn probability for every pixel in a loader.

    Returns a DataFrame with cell_id, label and probability, one row per
    pixel. This is what gets saved per fold, and matched back by cell_id.
    """
    model.eval()   # evaluation mode: dropout off, so predictions are repeatable
    batches = []
    with torch.no_grad():   # no gradients needed when only predicting: faster, less memory
        for features, labels, cell_ids in loader:
            logits = model(features.to(device)).squeeze(1)
            # The cells this batch answers for: those with a cell_id. A U-Net
            # predicts every cell of its tiles, but each tile answers only for
            # the pixels in its central part (the others have cell_id 0;
            # TileDataset). The MLPs and the CNN: every pixel, in order
            answers = cell_ids > 0
            batches.append(pd.DataFrame({
                # .cpu() brings values back from the GPU (no-op on the CPU)
                "cell_id": cell_ids[answers].cpu().numpy(),
                "label": labels[answers].cpu().numpy(),
                # sigmoid turns logits into probabilities, like plogis() in R
                "probability": torch.sigmoid(logits[answers.to(logits.device)]).cpu().numpy(),
            }))
    return pd.concat(batches, ignore_index=True)   # stack the batches, like do.call(rbind, ...)


def fit(model, training_loader, validation_loader, loss_function, optimizer, device,
        max_epochs, patience):
    """Train until validation ROC AUC has not improved for `patience` epochs.

    Afterwards the model holds the weights of its best epoch, not its last.

    Returns
    -------
    history    : DataFrame, one row per epoch: epoch, training_loss, and every
                 metric from compute_metrics on the validation pixels, named
                 validation_roc_auc, validation_log_loss, ...
    best_epoch : the epoch whose weights the model now holds
    """
    history = []
    best_roc_auc, best_epoch, best_weights = -1.0, 0, None

    for epoch in range(1, max_epochs + 1):
        training_loss = train_one_epoch(model, training_loader, loss_function, optimizer, device)
        predictions = predict_probabilities(model, validation_loader, device)
        metrics = compute_metrics(predictions["label"], predictions["probability"])

        # One row of the history: the epoch, the training loss, then each
        # validation metric with "validation_" in front of its name
        row = {"epoch": epoch, "training_loss": training_loss}
        for name, value in metrics.items():
            row[f"validation_{name}"] = value
        history.append(row)

        if metrics["roc_auc"] > best_roc_auc:
            # New best: keep a copy of these weights. deepcopy freezes them;
            # state_dict() on its own would keep changing as training goes on.
            best_roc_auc, best_epoch = metrics["roc_auc"], epoch
            best_weights = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break   # no improvement for `patience` epochs: stop

    # Go back to the best epoch's weights
    model.load_state_dict(best_weights)
    return pd.DataFrame(history), best_epoch
