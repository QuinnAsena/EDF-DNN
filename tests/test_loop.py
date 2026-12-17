"""Tests for edf_dnn.train.loop, on 200 made-up pixels with an easy rule to learn.

Run with:  pixi run test
"""

import torch
from torch.utils.data import TensorDataset

from edf_dnn.data.batching import batch_loader
from edf_dnn.models.mlp import FeedforwardSingle
from edf_dnn.train.loop import choose_device, fit, predict_probabilities, train_one_epoch
from edf_dnn.train.metrics import compute_metrics

CPU = torch.device("cpu")


def make_pixels():
    """200 pixels with two random predictors; a pixel 'burned' if the first is above 0.5."""
    torch.manual_seed(1984)
    features = torch.rand(200, 2)
    burned = (features[:, 0] > 0.5).float()
    cell_ids = torch.arange(1, 201)
    return features, burned, cell_ids


def make_model(dropout=0.0):
    torch.manual_seed(1984)
    model = FeedforwardSingle(input_size=2, hidden_size=8, dropout=dropout)
    return model, torch.optim.Adam(model.parameters(), lr=0.01)


def test_choose_device():
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert choose_device("auto").type == expected
    assert choose_device("cpu").type == "cpu"


def test_training_lowers_the_loss():
    features, burned, cell_ids = make_pixels()
    loader = batch_loader(TensorDataset(features, burned, cell_ids), batch_size=50, shuffle=True)
    model, optimizer = make_model()

    losses = [train_one_epoch(model, loader, torch.nn.BCEWithLogitsLoss(), optimizer, CPU)
              for _ in range(30)]

    assert losses[-1] < losses[0] * 0.5


def test_predict_probabilities_gives_one_row_per_pixel():
    features, burned, cell_ids = make_pixels()
    loader = batch_loader(TensorDataset(features, burned, cell_ids), batch_size=50, shuffle=False)
    # Heavy dropout: predictions are only repeatable if dropout is switched off
    model, _ = make_model(dropout=0.5)

    predictions = predict_probabilities(model, loader, CPU)

    assert list(predictions.columns) == ["cell_id", "label", "probability"]
    assert predictions["cell_id"].tolist() == cell_ids.tolist()
    assert predictions["label"].tolist() == burned.tolist()
    assert predictions["probability"].between(0, 1).all()
    assert predictions.equals(predict_probabilities(model, loader, CPU))


def test_fit_stops_after_patience_and_keeps_the_best_weights():
    features, burned, cell_ids = make_pixels()
    training = batch_loader(TensorDataset(features, burned, cell_ids), batch_size=50, shuffle=True)
    # Validation pixels follow the OPPOSITE rule: the better the model learns
    # the training rule, the worse its validation AUC. So the best epoch is
    # the first, and the last is much worse (AUC 0.89 at epoch 1, 0.004 at 6).
    validation = batch_loader(TensorDataset(features, 1 - burned, cell_ids), batch_size=50,
                              shuffle=False)
    model, optimizer = make_model()

    history, best_epoch = fit(model, training, validation, torch.nn.BCEWithLogitsLoss(),
                              optimizer, CPU, max_epochs=50, patience=5)

    # Stopped 5 epochs after the best one, long before max_epochs
    assert best_epoch == 1
    assert history["epoch"].tolist() == [1, 2, 3, 4, 5, 6]
    # The model now holds epoch 1's weights, not epoch 6's
    predictions = predict_probabilities(model, validation, CPU)
    roc_auc_now = compute_metrics(predictions["label"], predictions["probability"])["roc_auc"]
    assert roc_auc_now == history.loc[0, "validation_roc_auc"]
    assert roc_auc_now > history.loc[5, "validation_roc_auc"]


def test_fit_runs_to_max_epochs_while_improving():
    features, burned, cell_ids = make_pixels()
    training = batch_loader(TensorDataset(features, burned, cell_ids), batch_size=50, shuffle=True)
    validation = batch_loader(TensorDataset(features, burned, cell_ids), batch_size=50,
                              shuffle=False)
    model, optimizer = make_model()

    history, _ = fit(model, training, validation, torch.nn.BCEWithLogitsLoss(),
                     optimizer, CPU, max_epochs=4, patience=100)

    assert len(history) == 4
    # Every validation metric is logged, with a validation_ prefix
    assert {"training_loss", "validation_roc_auc", "validation_log_loss"} <= set(history.columns)


def test_every_training_batch_runs_with_dropout_on():
    # fit predicts after every epoch, and predicting switches the model to
    # evaluation mode (dropout off). train_one_epoch must switch it back
    # (model.train()); without that, every epoch after the first would train
    # with dropout off, and the dropout values in a grid would all train
    # alike. Nothing else would show it: no error, just quietly wrong numbers
    features, burned, cell_ids = make_pixels()
    training = batch_loader(TensorDataset(features, burned, cell_ids), batch_size=50, shuffle=True)
    validation = batch_loader(TensorDataset(features, burned, cell_ids), batch_size=50,
                              shuffle=False)
    model, optimizer = make_model(dropout=0.5)
    # A forward pre-hook: a function PyTorch calls just before every forward
    # pass, like trace() on a function in R. It notes the model's mode, and
    # whether gradients are on: they are for training batches only
    # (predict_probabilities turns them off)
    passes = []
    model.register_forward_pre_hook(
        lambda module, inputs: passes.append((module.training, torch.is_grad_enabled())))

    fit(model, training, validation, torch.nn.BCEWithLogitsLoss(), optimizer, CPU,
        max_epochs=3, patience=100)

    training_batches = [in_training_mode for in_training_mode, with_gradients in passes if with_gradients]
    assert len(training_batches) == 3 * 4      # 3 epochs x 4 batches of 50 pixels
    assert all(training_batches)               # dropout on in every one, epochs 2 and 3 included
    predicting_batches = [in_training_mode for in_training_mode, with_gradients in passes if not with_gradients]
    assert len(predicting_batches) == 3 * 4 and not any(predicting_batches)   # and off when predicting
