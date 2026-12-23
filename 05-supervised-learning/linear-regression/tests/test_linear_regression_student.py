import numpy as np

import linear_regression_student


def test_dataset_has_expected_columns_and_rows():
    frame = linear_regression_student.load_data()
    assert len(frame) == 10
    assert {"study_hours", "average_marks"}.issubset(frame.columns)


def test_model_learns_positive_relationship():
    results = linear_regression_student.train_and_evaluate(
        linear_regression_student.load_data()
    )
    assert results["model"].coef_[0] > 0


def test_predictions_have_finite_metrics():
    results = linear_regression_student.train_and_evaluate(
        linear_regression_student.load_data()
    )
    assert all(
        np.isfinite(value)
        for value in results["metrics"].values()
    )
