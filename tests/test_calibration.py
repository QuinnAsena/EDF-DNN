"""The fixed correction for downsampling (train/calibration.py), checked against run.py's own downsampling."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata

from edf_dnn.data.splits import downsample
from edf_dnn.train.calibration import undo_downsampling


def test_the_correction_recovers_the_real_chances_after_real_downsampling():
    # A made-up population: 5 kinds of pixel, each with a known chance of burning
    random = np.random.default_rng(1984)
    real_chances = np.array([0.02, 0.08, 0.15, 0.3, 0.6])
    kinds = random.integers(0, 5, 400_000)
    table = pd.DataFrame({"kind": kinds, "burned01": (random.random(len(kinds)) < real_chances[kinds]).astype(int)})
    # Downsampled as run.py does it (every burned pixel, as many unburned); a model
    # that learned the balanced sample perfectly would give each kind its burned share there
    balanced = downsample(table, "burned01", seed=1984)
    balanced_chances = balanced.groupby("kind")["burned01"].mean().to_numpy()
    assert balanced["burned01"].mean() == 0.5
    assert np.all(balanced_chances > real_chances)          # 1:1 training inflates every chance
    corrected = undo_downsampling(balanced_chances, table["burned01"].mean())
    # Back to the real chances, up to the sampling noise of 400,000 pixels
    assert corrected == pytest.approx(real_chances, abs=0.005)


def test_the_correction_is_exact_for_a_model_calibrated_on_the_balanced_pixels():
    share = 0.166
    beta = share / (1 - share)
    real = np.linspace(0.001, 0.999, 50)
    # Bayes' rule: with unburned pixels kept at rate beta, the balanced chance is p / (p + beta (1 - p))
    balanced = real / (real + beta * (1 - real))
    assert undo_downsampling(balanced, share) == pytest.approx(real, rel=1e-12)


def test_the_correction_keeps_the_order_and_the_ends():
    probabilities = np.array([0.0, 0.05, 0.3, 0.3, 0.7, 0.99, 1.0])
    corrected = undo_downsampling(probabilities, 0.17)
    # Same ranks (so the same ROC AUC and average precision), ties kept
    assert np.array_equal(rankdata(corrected), rankdata(probabilities))
    assert corrected[0] == 0.0 and corrected[-1] == pytest.approx(1.0)   # 1 up to rounding, no division by zero
    assert np.all(corrected[1:-1] < probabilities[1:-1])     # a rare class: every probability comes down
    # Trained on its real share already (1:1 is the real share): nothing to undo
    assert undo_downsampling(probabilities, 0.5) == pytest.approx(probabilities)
