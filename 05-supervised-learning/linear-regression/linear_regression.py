
"""
Train and evaluate a Simple Linear Regression model.

Dataset:
    data/study_hours_scores.csv

Feature:
    study_hours

Target:
    exam_score

Run from this directory:
    python linear_regression.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import (
    LeaveOneOut,
    cross_val_score,
    train_test_split,
)


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "study_hours_scores.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

FEATURE = "study_hours"
TARGET = "exam_score"

TEST_SIZE = 0.25
RANDOM_STATE = 42


# --------------------------------------------------
# 2. LOAD AND VALIDATE DATA
# --------------------------------------------------

def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """
    Load the dataset and validate its structure and values.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    frame = pd.read_csv(path)

    required_columns = {FEATURE, TARGET}

    missing_columns = required_columns.difference(
        frame.columns
    )

    if missing_columns:
        raise ValueError(
            f"Missing required columns: "
            f"{sorted(missing_columns)}"
        )

    # Keep only the columns used by this model.
    frame = frame[[FEATURE, TARGET]].copy()

    # Convert values to numeric.
    for column in [FEATURE, TARGET]:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce",
        )

    # Check missing or invalid numeric values.
    if frame.isnull().any().any():
        raise ValueError(
            "Dataset contains missing or non-numeric values."
        )

    # Check infinity values.
    if not np.isfinite(
        frame[[FEATURE, TARGET]].to_numpy()
    ).all():
        raise ValueError(
            "Dataset contains infinite values."
        )

    if len(frame) < 5:
        raise ValueError(
            "At least five observations are required."
        )

    if frame[FEATURE].nunique() < 2:
        raise ValueError(
            "Feature must contain at least two distinct values."
        )

    if frame[TARGET].nunique() < 2:
        raise ValueError(
            "Target must contain at least two distinct values."
        )

    return frame


# --------------------------------------------------
# 3. TRAIN AND EVALUATE MODEL
# --------------------------------------------------

def train_and_evaluate(
    frame: pd.DataFrame,
    random_state: int = RANDOM_STATE,
):
    """
    Split the data, train Linear Regression,
    and evaluate using held-out observations.
    """

    X = frame[[FEATURE]]
    y = frame[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=random_state,
    )

    # Train Linear Regression model.
    model = LinearRegression()

    model.fit(X_train, y_train)

    # Predict test observations.
    predictions = model.predict(X_test)

    # Calculate regression metrics.
    mse = mean_squared_error(
        y_test,
        predictions,
    )

    metrics = {
        "mae": mean_absolute_error(
            y_test,
            predictions,
        ),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": r2_score(
            y_test,
            predictions,
        ),
    }

    return (
        model,
        X_train,
        X_test,
        y_train,
        y_test,
        predictions,
        metrics,
    )


# --------------------------------------------------
# 4. BASELINE MODEL
# --------------------------------------------------

def calculate_baseline(y_train, y_test):
    """
    Compare Linear Regression with a simple baseline.

    The baseline predicts the mean of the training target
    for every test observation.
    """

    baseline_predictions = np.full(
        shape=len(y_test),
        fill_value=y_train.mean(),
    )

    baseline_mae = mean_absolute_error(
        y_test,
        baseline_predictions,
    )

    baseline_mse = mean_squared_error(
        y_test,
        baseline_predictions,
    )

    return {
        "mae": baseline_mae,
        "mse": baseline_mse,
    }


# --------------------------------------------------
# 5. LEAVE-ONE-OUT CROSS-VALIDATION
# --------------------------------------------------

def perform_cross_validation(frame):
    """
    Evaluate the model using Leave-One-Out Cross-Validation.

    Each observation is used once as the validation sample.
    """

    X = frame[[FEATURE]]
    y = frame[TARGET]

    loo = LeaveOneOut()

    model = LinearRegression()

    scores = cross_val_score(
        model,
        X,
        y,
        cv=loo,
        scoring="neg_mean_absolute_error",
    )

    # sklearn returns negative MAE for this scorer.
    mae_scores = -scores

    return {
        "mean_mae": mae_scores.mean(),
        "std_mae": mae_scores.std(),
    }


# --------------------------------------------------
# 6. DISPLAY MODEL RESULTS
# --------------------------------------------------

def display_results(
    model,
    X_train,
    X_test,
    y_train,
    y_test,
    predictions,
    metrics,
    baseline,
    cv_results,
):
    """
    Display model coefficients, metrics,
    baseline comparison and predictions.
    """

    print("\nSIMPLE LINEAR REGRESSION")
    print("=" * 60)

    print(f"Training observations : {len(X_train)}")
    print(f"Testing observations  : {len(X_test)}")

    print("\nMODEL PARAMETERS")
    print("-" * 60)

    print(f"Intercept : {model.intercept_:.4f}")
    print(f"Slope     : {model.coef_[0]:.4f}")

    print(
        "\nRegression equation:"
        f"\nPredicted exam score = "
        f"{model.intercept_:.3f} + "
        f"{model.coef_[0]:.3f} × study hours"
    )

    print("\nHELD-OUT TEST METRICS")
    print("-" * 60)

    for name, value in metrics.items():
        print(f"{name.upper():<10}: {value:.4f}")

    print("\nBASELINE COMPARISON")
    print("-" * 60)

    print(f"Baseline MAE : {baseline['mae']:.4f}")
    print(f"Model MAE    : {metrics['mae']:.4f}")

    if metrics["mae"] < baseline["mae"]:
        print("Result: Linear Regression beats the baseline.")
    elif metrics["mae"] > baseline["mae"]:
        print("Result: Baseline performs better on this test split.")
    else:
        print("Result: Both have the same MAE.")

    print("\nLEAVE-ONE-OUT CROSS-VALIDATION")
    print("-" * 60)

    print(
        f"Mean MAE : {cv_results['mean_mae']:.4f}"
    )

    print(
        f"Std MAE  : {cv_results['std_mae']:.4f}"
    )

    # Create prediction comparison table.
    comparison = pd.DataFrame({
        FEATURE: X_test[FEATURE].to_numpy(),
        "actual_score": y_test.to_numpy(),
        "predicted_score": predictions,
        "residual": y_test.to_numpy() - predictions,
    })

    comparison = comparison.sort_values(FEATURE)

    print("\nPREDICTION COMPARISON")
    print("-" * 60)

    print(
        comparison.to_string(
            index=False,
            float_format=lambda value: f"{value:.2f}",
        )
    )

    return comparison


# --------------------------------------------------
# 7. SAVE REGRESSION PLOT
# --------------------------------------------------

def save_regression_plot(
    frame,
    model,
    X_train,
    X_test,
    y_train,
    y_test,
):
    """
    Plot training observations, test observations
    and the fitted regression line.
    """

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    x_values = frame[FEATURE].to_numpy()

    x_line = np.linspace(
        x_values.min(),
        x_values.max(),
        200,
    )

    x_line_frame = pd.DataFrame({
        FEATURE: x_line
    })

    y_line = model.predict(x_line_frame)

    fig, ax = plt.subplots(
        figsize=(9, 5.5)
    )

    # Training observations.
    ax.scatter(
        X_train[FEATURE],
        y_train,
        label="Training data",
        s=65,
    )

    # Testing observations.
    ax.scatter(
        X_test[FEATURE],
        y_test,
        label="Testing data",
        s=65,
        marker="s",
    )

    # Regression line.
    ax.plot(
        x_line,
        y_line,
        label="Fitted regression line",
        linewidth=2.5,
    )

    ax.set_title(
        "Study Hours vs Exam Score"
    )

    ax.set_xlabel("Study hours")
    ax.set_ylabel("Exam score")

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    output_path = OUTPUT_DIR / "linear-regression-fit.png"

    fig.savefig(
        output_path,
        dpi=160,
    )

    plt.close(fig)

    print(f"\nRegression plot saved: {output_path}")


# --------------------------------------------------
# 8. SAVE RESIDUAL PLOT
# --------------------------------------------------

def save_residual_plot(
    y_test,
    predictions,
):
    """
    Plot residuals against predicted scores.

    Residual = Actual value - Predicted value
    """

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    residuals = (
        np.asarray(y_test)
        - np.asarray(predictions)
    )

    fig, ax = plt.subplots(
        figsize=(9, 5.5)
    )

    ax.scatter(
        predictions,
        residuals,
        s=65,
    )

    ax.axhline(
        y=0,
        linestyle="--",
        linewidth=1.5,
    )

    ax.set_title(
        "Residuals vs Predicted Scores"
    )

    ax.set_xlabel("Predicted exam score")
    ax.set_ylabel("Residual (actual - predicted)")

    ax.grid(alpha=0.25)

    fig.tight_layout()

    output_path = OUTPUT_DIR / "residuals.png"

    fig.savefig(
        output_path,
        dpi=160,
    )

    plt.close(fig)

    print(f"Residual plot saved: {output_path}")


# --------------------------------------------------
# 9. SAVE PREDICTIONS CSV
# --------------------------------------------------

def save_predictions(comparison):
    """
    Save actual values, predictions and residuals.
    """

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = OUTPUT_DIR / "predictions.csv"

    comparison.to_csv(
        output_path,
        index=False,
    )

    print(f"Prediction report saved: {output_path}")


# --------------------------------------------------
# 10. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("\nLoading dataset...")

    frame = load_data()

    print("\nDataset loaded successfully.")
    print(f"Total observations: {len(frame)}")

    print("\nDataset preview:")
    print(frame.head().to_string(index=False))

    # Train and evaluate.
    (
        model,
        X_train,
        X_test,
        y_train,
        y_test,
        predictions,
        metrics,
    ) = train_and_evaluate(frame)

    # Baseline evaluation.
    baseline = calculate_baseline(
        y_train,
        y_test,
    )

    # Cross-validation.
    cv_results = perform_cross_validation(frame)

    # Display results.
    comparison = display_results(
        model,
        X_train,
        X_test,
        y_train,
        y_test,
        predictions,
        metrics,
        baseline,
        cv_results,
    )

    # Save charts.
    save_regression_plot(
        frame,
        model,
        X_train,
        X_test,
        y_train,
        y_test,
    )

    save_residual_plot(
        y_test,
        predictions,
    )

    # Save prediction report.
    save_predictions(comparison)

    print("\n" + "=" * 60)
    print("LINEAR REGRESSION EXECUTION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
