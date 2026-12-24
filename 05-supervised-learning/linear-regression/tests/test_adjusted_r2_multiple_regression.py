import numpy as np
import pytest

import adjusted_r2_multiple_regression as adjusted


def test_adjusted_r2_matches_manual_formula():
    result = adjusted.adjusted_r2_score(r2=0.80, n=20, p=2)
    expected = 1 - (1 - 0.80) * (20 - 1) / (20 - 2 - 1)
    assert result == pytest.approx(expected)


def test_adjusted_r2_rejects_too_few_observations():
    with pytest.raises(ValueError, match="n > p"):
        adjusted.adjusted_r2_score(r2=0.8, n=3, p=2)


def test_dataset_contains_expected_model_columns():
    frame = adjusted.load_data()
    assert {"study_hours", "attendance", "average_marks"}.issubset(frame.columns)
    assert len(frame) == 10


def test_simple_and_multiple_models_return_finite_scores():
    results = adjusted.fit_and_compare_models(adjusted.load_data())

    for model_name in ("simple", "multiple"):
        model_result = results[model_name]
        assert np.isfinite(model_result["train_r2"])
        assert np.isfinite(model_result["adjusted_r2"])
        assert all(
            np.isfinite(value)
            for value in model_result["test_metrics"].values()
        )


def test_multiple_model_uses_two_features():
    results = adjusted.fit_and_compare_models(adjusted.load_data())
    assert results["multiple"]["features"] == ["study_hours", "attendance"]
    assert results["multiple"]["model"].coef_.shape == (2,)
