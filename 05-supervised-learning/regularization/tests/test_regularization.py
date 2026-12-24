import numpy as np
import pytest

from sklearn.linear_model import Lasso, Ridge

from regularization_common import build_pipeline, evaluate, load_data, split_data


def test_shared_dataset_has_expected_shape_and_columns():
    X, y = load_data()
    assert len(X) == 10
    assert list(X.columns) == ["study_hours", "attendance"]
    assert len(y) == 10


@pytest.mark.parametrize(
    "estimator",
    [
        Ridge(alpha=1.0),
        Lasso(alpha=0.1, max_iter=100_000),
    ],
)
def test_regularized_pipeline_produces_finite_test_metrics(estimator):
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    results = evaluate(build_pipeline(estimator), X_train, X_test, y_train, y_test)

    assert all(np.isfinite(value) for value in results["train_metrics"].values())
    assert all(np.isfinite(value) for value in results["test_metrics"].values())


def test_pipeline_scales_features_before_regressor():
    pipeline = build_pipeline(Ridge(alpha=1.0))
    assert list(pipeline.named_steps) == ["scaler", "regressor"]


def test_invalid_alpha_is_rejected_by_sklearn_when_fitting():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = build_pipeline(Ridge(alpha=-1.0))
    with pytest.raises(ValueError):
        evaluate(model, X_train, X_test, y_train, y_test)


def test_regularized_models_keep_two_predictors():
    X, y = load_data()
    assert list(X.columns) == ["study_hours", "attendance"]


def test_lasso_exposes_coefficient_vector_for_feature_inspection():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    results = evaluate(
        build_pipeline(Lasso(alpha=0.1, max_iter=100_000)),
        X_train,
        X_test,
        y_train,
        y_test,
    )
    coefficients = results["model"].named_steps["regressor"].coef_
    assert coefficients.shape == (2,)
    assert np.isfinite(coefficients).all()
