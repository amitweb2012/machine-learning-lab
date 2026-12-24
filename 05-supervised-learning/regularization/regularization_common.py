"""
Shared utilities for Ridge and Lasso regression learning examples.

Dataset:
    ../linear-regression/data/student_performance_eda_cleaned.csv

Run examples from this directory:
    python ridge_regression.py
    python lasso_regression.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = (
    BASE_DIR.parent
    / "linear-regression"
    / "data"
    / "student_performance_eda_cleaned.csv"
)
OUTPUT_DIR = BASE_DIR / "outputs"

FEATURES = ["study_hours", "attendance", "math", "science", "english"]
TARGET = "average_marks"
TEST_SIZE = 0.30
RANDOM_STATE = 42
CV_SPLITS = 3


def load_data(path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Load selected numeric features and validate the training data."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    frame = pd.read_csv(path)
    required = set(FEATURES + [TARGET])
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")

    # Do not train on a target-derived input feature. The source data has\n    # an average_marks target calculated from subject marks; using math,\n    # science and english alongside average_marks would leak target inputs.\n    selected = frame[FEATURES + [TARGET]].copy()
    for column in selected.columns:
        selected[column] = pd.to_numeric(selected[column], errors="coerce")

    if selected.isnull().any().any():
        raise ValueError("Selected features and target contain missing or non-numeric values.")
    if not np.isfinite(selected.to_numpy(dtype=float)).all():
        raise ValueError("Selected data contains infinite values.")
    if len(selected) < 6:\n        raise ValueError("At least six observations are required for a 70/30 train/test split and 3-fold CV.")\n    if len(selected) < CV_SPLITS:
        raise ValueError(f"At least {CV_SPLITS} rows are required for cross-validation.")

    return selected[["study_hours", "attendance"]], selected[TARGET]


def build_pipeline(estimator) -> Pipeline:
    """
    Scale each feature using training-fold statistics, then fit estimator.

    Keeping StandardScaler inside Pipeline prevents leakage during CV.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", estimator),
    ])


def evaluate(model, X_train, X_test, y_train, y_test) -> dict:
    """Fit on training data and calculate train and held-out metrics."""
    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    return {
        "model": model,
        "train_predictions": train_predictions,
        "test_predictions": test_predictions,
        "train_metrics": calculate_metrics(y_train, train_predictions),
        "test_metrics": calculate_metrics(y_test, test_predictions),
    }


def calculate_metrics(actual, predicted) -> dict:
    """Calculate common regression metrics."""
    mse = mean_squared_error(actual, predicted)
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(actual, predicted)),
    }


def cross_validate_mae(pipeline: Pipeline, X, y) -> tuple[float, float]:
    """
    Return mean and standard deviation of K-fold validation MAE.

    For this tiny teaching dataset this is only a demonstration;
    results will be noisy and should not be treated as robust model selection.
    """
    cv = KFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(
        pipeline,
        X,
        y,
        cv=cv,
        scoring="neg_mean_absolute_error",
    )
    mae_scores = -scores
    return float(mae_scores.mean()), float(mae_scores.std())


def save_diagnostics(
    name: str,
    results: dict,
    y_train,
    y_test,
) -> None:
    """Save actual-versus-predicted and residual plots."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    actual = np.concatenate([np.asarray(y_train), np.asarray(y_test)])
    predicted = np.concatenate([
        results["train_predictions"],
        results["test_predictions"],
    ])
    labels = (["Train"] * len(y_train)) + (["Test"] * len(y_test))

    fig, ax = plt.subplots(figsize=(8, 6))
    for split in ("Train", "Test"):
        mask = np.array(labels) == split
        ax.scatter(actual[mask], predicted[mask], label=f"{split} observations", s=60)
    lower = float(min(actual.min(), predicted.min()))
    upper = float(max(actual.max(), predicted.max()))
    ax.plot([lower, upper], [lower, upper], linestyle="--", label="Ideal: predicted = actual")
    ax.set(
        title=f"{name}: Actual vs Predicted",
        xlabel="Actual average marks",
        ylabel="Predicted average marks",
    )
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{name.lower()}-actual-vs-predicted.png", dpi=160)
    plt.close(fig)

    residuals = np.asarray(y_test) - np.asarray(results["test_predictions"])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(results["test_predictions"], residuals, s=60)
    ax.axhline(0, linestyle="--", linewidth=1.4)
    ax.set(
        title=f"{name}: Test Residuals",
        xlabel="Predicted average marks",
        ylabel="Residual (actual - predicted)",
    )
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{name.lower()}-residuals.png", dpi=160)
    plt.close(fig)


def save_predictions(name: str, X_test, y_test, results: dict) -> None:
    """Save held-out prediction comparison as CSV."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = X_test.copy()
    output.insert(0, "actual_average_marks", y_test.to_numpy())
    output["predicted_average_marks"] = results["test_predictions"]
    output["residual"] = y_test.to_numpy() - results["test_predictions"]
    output.to_csv(OUTPUT_DIR / f"{name.lower()}-predictions.csv", index=False)


def print_report(name: str, results: dict, cv_mean: float, cv_std: float) -> None:
    """Print train/test metrics and cross-validation results."""
    print(f"\n{name.upper()} REGRESSION")
    print("=" * 64)
    print("Training metrics:")
    for metric, value in results["train_metrics"].items():
        print(f"  {metric.upper():<8}: {value:.4f}")
    print("\nHeld-out test metrics:")
    for metric, value in results["test_metrics"].items():
        print(f"  {metric.upper():<8}: {value:.4f}")
    print(f"\n{CV_SPLITS}-fold CV MAE: {cv_mean:.4f} ± {cv_std:.4f}")


def split_data(X, y):
    """Create reproducible train/test split shared by both examples."""
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
