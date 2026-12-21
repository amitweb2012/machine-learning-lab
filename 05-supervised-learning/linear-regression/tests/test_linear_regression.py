import numpy as np
import pandas as pd
import pytest

from gradient_descent import fit_gradient_descent
from linear_regression import load_data, train_and_evaluate


def test_dataset_has_expected_columns_and_rows():
    frame = load_data()
    assert len(frame) == 12
    assert {"study_hours", "exam_score"}.issubset(frame.columns)


def test_model_learns_positive_relationship():
    frame = load_data()
    model, *_ = train_and_evaluate(frame)
    assert model.coef_[0] > 0


def test_predictions_have_finite_metrics():
    frame = load_data()
    *_, metrics = train_and_evaluate(frame)
    assert all(np.isfinite(value) for value in metrics.values())


def test_gradient_descent_recovers_linear_relationship():
    x = np.arange(1, 11, dtype=float)
    y = 3.0 + 2.0 * x
    intercept, slope, history = fit_gradient_descent(x, y, learning_rate=0.05, epochs=3000)
    assert intercept == pytest.approx(3.0, abs=1e-2)
    assert slope == pytest.approx(2.0, abs=1e-2)
    assert history[-1] < history[0]


def test_gradient_descent_rejects_constant_feature():
    with pytest.raises(ValueError):
        fit_gradient_descent([1, 1, 1], [2, 3, 4])
