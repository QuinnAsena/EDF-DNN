"""Calibration: turning a model's probabilities into real chances of burning.

The MLPs and the CNN train on downsampled pixels: every burned training
pixel and as many unburned ones (1:1), so they learn odds of burning that
are too high by a known factor. A fixed formula undoes that ("prior
correction"; King & Zeng 2001, Saerens et al. 2002, Dal Pozzolo et al.
2015); nothing is fitted. The U-Net trains on the real burned share and
needs no correction. reports/modelling_process.qmd, "Calibration", has the
derivation and the references.
"""

import numpy as np


def undo_downsampling(probabilities, training_burned_share):
    """Probabilities from a model trained on 1:1 pixels, put back on the real burned share.

    Downsampling keeps every burned pixel and a fraction beta of the unburned
    ones, beta = burned / unburned = share / (1 - share) for 1:1. A model
    trained on that sample sees unburned pixels beta times as often as they
    occur, so its odds of burning are 1 / beta times too high; multiplying
    them by beta undoes it. On the logit scale this is a shift of log(beta),
    like moving a GLM's intercept: plogis(qlogis(p) + log(beta)) in R.
    The order of the pixels doesn't change, so ROC AUC and average precision
    don't either; only the level of the probabilities does.

    probabilities         : the model's probabilities (array-like, in [0, 1])
    training_burned_share : the burned share of the training pixels before
                            downsampling (the folds the model trained on)
    """
    probabilities = np.asarray(probabilities, dtype=float)
    beta = training_burned_share / (1 - training_burned_share)
    # beta * p / (beta * p + 1 - p) is odds * beta turned back into a probability,
    # written without dividing by 1 - p, so p = 1 gives 1 (up to rounding) instead of dividing by zero
    return beta * probabilities / (beta * probabilities + 1 - probabilities)
