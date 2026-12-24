"""
Adjusted R-squared with Simple vs Multiple Linear Regression.

Dataset:
    data/student_performance_eda_cleaned.csv

Target:
    average_marks

Models:
    1. Simple: study_hours
    2. Multiple: study_hours + attendance

Run from this directory:
    python adjusted_r2_multiple_regression.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "student_performance_eda_cleaned.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

TARGET = "average_marks"
SIMPLE_FEATURES = ["study_hours"]
MULTIPLE_FEATURES = ["study_hours", "attendance"]

TEST_SIZE = 0.30
RANDOM_STATE = 42


def adjusted_r2_score(r2: float, n: int, p: int) -> float:
    """
    Calculate adjusted R-squared.

    Args:
        r2: Ordinary R-squared calculated on the same observations.
        n: Number of observations used to calculate R-squared.
        p: Number of independent variables in the model.

    Returns:
        Adjusted R-squared.

    The calculation requires n > p + 1.
    """
    if n <= p + 1:
        raise ValueError(
            "Adjusted R-squared requires n > p + 1 "
            "(observations must exceed features + 1)."
        )

    return float(1 - (1 - r2) * (n - 1) / (n - p - 1))


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the student dataset and validate model columns."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    frame = pd.read_csv(path)

    required = set(MULTIPLE_FEATURES + [TARGET])
    missing = required.difference(frame.columns)

    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")

    frame = frame[MULTIPLE_FEATURES + [TARGET]].copy()

    for column in frame.columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    if frame.isnull().any().any():
        raise ValueError("Selected columns contain missing or non-numeric values.")

    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Selected columns contain infinite values.")

    if len(frame) < 6:
        raise ValueError("At least six observations are required.")

    for feature in MULTIPLE_FEATURES:
        if frame[feature].nunique() < 2:
            raise ValueError(f"{feature} must contain at least two distinct values.")

    return frame


def evaluate_predictions(y_true, predictions) -> dict:
    """Calculate metrics on a held-out dataset."""
    mse = mean_squared_error(y_true, predictions)
    return {
        "mae": float(mean_absolute_error(y_true, predictions)),
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, predictions)),
    }


def fit_and_compare_models(frame: pd.DataFrame, random_state: int = RANDOM_STATE):
    """
    Fit simple and multiple regression models using the same split.

    Adjusted R-squared is calculated on training observations only.
    Test metrics are calculated separately on held-out observations.
    """
    y = frame[TARGET]

    X_simple = frame[SIMPLE_FEATURES]
    X_multiple = frame[MULTIPLE_FEATURES]

    X_simple_train, X_simple_test, y_train, y_test = train_test_split(
        X_simple, y, test_size=TEST_SIZE, random_state=random_state
    )

    # Use the same row split for the multiple-feature model.
    X_multiple_train = X_multiple.loc[X_simple_train.index]
    X_multiple_test = X_multiple.loc[X_simple_test.index]

    simple_model = LinearRegression()
    multiple_model = LinearRegression()

    simple_model.fit(X_simple_train, y_train)
    multiple_model.fit(X_multiple_train, y_train)

    simple_train_predictions = simple_model.predict(X_simple_train)
    multiple_train_predictions = multiple_model.predict(X_multiple_train)

    simple_test_predictions = simple_model.predict(X_simple_test)
    multiple_test_predictions = multiple_model.predict(X_multiple_test)

    simple_train_r2 = r2_score(y_train, simple_train_predictions)
    multiple_train_r2 = r2_score(y_train, multiple_train_predictions)

    training_rows = len(y_train)

    results = {
        "simple": {
            "model": simple_model,
            "features": SIMPLE_FEATURES,
            "train_r2": float(simple_train_r2),
            "adjusted_r2": adjusted_r2_score(
                simple_train_r2, training_rows, len(SIMPLE_FEATURES)
            ),
            "test_metrics": evaluate_predictions(y_test, simple_test_predictions),
            "test_predictions": simple_test_predictions,
        },
        "multiple": {
            "model": multiple_model,
            "features": MULTIPLE_FEATURES,
            "train_r2": float(multiple_train_r2),
            "adjusted_r2": adjusted_r2_score(
                multiple_train_r2, training_rows, len(MULTIPLE_FEATURES)
            ),
            "test_metrics": evaluate_predictions(y_test, multiple_test_predictions),
            "test_predictions": multiple_test_predictions,
        },
        "y_train": y_train,
        "y_test": y_test,
        "X_simple_test": X_simple_test,
        "X_multiple_test": X_multiple_test,
    }

    return results


def display_results(results: dict) -> None:
    """Print training fit, adjusted R-squared and test-set metrics."""
    print("\nADJUSTED R-SQUARED: SIMPLE VS MULTIPLE LINEAR REGRESSION")
    print("=" * 76)

    for key, title in [
        ("simple", "SIMPLE LINEAR REGRESSION"),
        ("multiple", "MULTIPLE LINEAR REGRESSION"),
    ]:
        model_result = results[key]
        print(f"\n{title}")
        print("-" * 76)
        print(f"Features                 : {', '.join(model_result['features'])}")
        print(f"Training R-squared       : {model_result['train_r2']:.4f}")
        print(f"Training Adjusted R²     : {model_result['adjusted_r2']:.4f}")
        print(f"Test MAE                 : {model_result['test_metrics']['mae']:.4f}")
        print(f"Test RMSE                : {model_result['test_metrics']['rmse']:.4f}")
        print(f"Test R-squared           : {model_result['test_metrics']['r2']:.4f}")

    print("\nINTERPRETATION")
    print("-" * 76)
    simple_adj = results["simple"]["adjusted_r2"]
    multiple_adj = results["multiple"]["adjusted_r2"]

    if multiple_adj > simple_adj:
        print("The two-feature model has the higher training Adjusted R-squared.")
    elif multiple_adj < simple_adj:
        print("The one-feature model has the higher training Adjusted R-squared.")
    else:
        print("Both models have the same training Adjusted R-squared.")

    print(
        "Use held-out MAE/RMSE/R² and validation results alongside Adjusted R²; "
        "do not select a model from Adjusted R² alone."
    )
    print(
        "Caution: this dataset is very small, so both training fit statistics "
        "and test metrics can be unstable."
    )


def save_comparison_plot(results: dict) -> None:
    """Save a comparison chart for training R-squared and adjusted R-squared."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    labels = ["Simple\n(1 feature)", "Multiple\n(2 features)"]
    r2_values = [
        results["simple"]["train_r2"],
        results["multiple"]["train_r2"],
    ]
    adjusted_values = [
        results["simple"]["adjusted_r2"],
        results["multiple"]["adjusted_r2"],
    ]

    positions = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(positions - width / 2, r2_values, width, label="Training R²")
    ax.bar(positions + width / 2, adjusted_values, width, label="Adjusted R²")

    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score")
    ax.set_title("Training R² vs Adjusted R²")
    ax.axhline(0, linewidth=0.8)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    fig.tight_layout()
    output_path = OUTPUT_DIR / "adjusted-r2-model-comparison.png"
    fig.savefig(output_path, dpi=160)
    plt.close(fig)

    print(f"\nComparison chart saved: {output_path}")


def save_predictions(results: dict) -> None:
    """Save test predictions from both models."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    y_test = results["y_test"]

    comparison = pd.DataFrame({
        "actual_average_marks": y_test.to_numpy(),
        "simple_predicted_marks": results["simple"]["test_predictions"],
        "simple_residual": y_test.to_numpy() - results["simple"]["test_predictions"],
        "multiple_predicted_marks": results["multiple"]["test_predictions"],
        "multiple_residual": y_test.to_numpy() - results["multiple"]["test_predictions"],
    })

    output_path = OUTPUT_DIR / "adjusted-r2-predictions.csv"
    comparison.to_csv(output_path, index=False)
    print(f"Prediction comparison saved: {output_path}")


def main() -> None:
    print("Loading student performance dataset...")
    frame = load_data()

    print(f"Observations: {len(frame)}")
    print(f"Target: {TARGET}")
    print(f"Features compared: {SIMPLE_FEATURES} vs {MULTIPLE_FEATURES}")

    results = fit_and_compare_models(frame)
    display_results(results)
    save_comparison_plot(results)
    save_predictions(results)

    print("\nAdjusted R-squared example completed.")


if __name__ == "__main__":
    main()
