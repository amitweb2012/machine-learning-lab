
"""
Simple Linear Regression: Student Performance

Features:
1. Load and validate CSV data
2. Split data into training and testing sets
3. Train a Linear Regression model
4. Compare against a mean-prediction baseline
5. Evaluate using MAE, MSE, RMSE and R2
6. Perform Leave-One-Out Cross-Validation
7. Display actual vs predicted values
8. Generate regression and residual plots

Run:
    python linear_regression_student.py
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

DATA_PATH = (
    BASE_DIR
    / "data"
    / "student_performance_eda_cleaned.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs"

FEATURE = "study_hours"
TARGET = "average_marks"

TEST_SIZE = 0.25 # 25% of data for testing, 75% for training
RANDOM_STATE = 42 # Random seed for reproducibility


# --------------------------------------------------
# 2. LOAD AND VALIDATE DATA
# --------------------------------------------------

def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """
    Load the CSV dataset and validate required columns,
    missing values, numeric values and infinite values.
    """

    print("\n[1] Loading dataset...")

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    frame = pd.read_csv(path)

    required_columns = [FEATURE, TARGET]

    missing_columns = [
        column
        for column in required_columns
        if column not in frame.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Convert selected columns to numeric values.
    for column in required_columns:
        frame[column] = pd.to_numeric(
            frame[column],
            errors="raise"
        )

    # Check missing values.
    if frame[required_columns].isnull().any().any():
        raise ValueError(
            "Dataset contains missing values "
            "in the selected columns."
        )

    # Check infinite values.
    values = frame[required_columns].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Dataset contains infinite or invalid values."
        )

    # Minimum observations.
    if len(frame) < 5:
        raise ValueError(
            "At least five observations are required."
        )

    # A regression model needs variation in its feature.
    if frame[FEATURE].nunique() < 2:
        raise ValueError(
            f"{FEATURE} must contain at least two distinct values."
        )

    print("Dataset loaded successfully.")

    print(f"Total observations : {len(frame)}")
    print(f"Feature            : {FEATURE}")
    print(f"Target             : {TARGET}")

    return frame


# --------------------------------------------------
# 3. TRAIN AND EVALUATE MODEL
# --------------------------------------------------

def train_and_evaluate(
    frame: pd.DataFrame,
    random_state: int = RANDOM_STATE
):
    """
    Split data, train Linear Regression,
    generate predictions and calculate metrics.
    """

    print("\n[2] Preparing training and testing data...")

    X = frame[[FEATURE]]
    y = frame[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=random_state
    )

    print(f"Training observations : {len(X_train)}")
    print(f"Testing observations  : {len(X_test)}")

    # Train model.
    print("\n[3] Training Linear Regression model...")

    model = LinearRegression()

    model.fit(X_train, y_train)

    # Predict test data.
    predictions = model.predict(X_test)

    # --------------------------------------------------
    # Linear Regression Metrics
    # mse: mean squared error
    # rmse: root mean squared error
    # mae: mean absolute error
    # r2: coefficient of determination
    # --------------------------------------------------

    mse = mean_squared_error(
        y_test,
        predictions
    )

    metrics = {
        "mae": mean_absolute_error(
            y_test,
            predictions
        ),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": r2_score(
            y_test,
            predictions
        ),
    }

    # --------------------------------------------------
    # Baseline Model
    # --------------------------------------------------

    # Predict the mean of the training target
    # for every test observation.

    baseline_predictions = np.full(
        len(y_test),
        y_train.mean()
    )

    baseline_metrics = {
        "mae": mean_absolute_error(
            y_test,
            baseline_predictions
        ),
        "mse": mean_squared_error(
            y_test,
            baseline_predictions
        ),
        "rmse": float(np.sqrt(mean_squared_error(
            y_test,
            baseline_predictions
        ))),
        "r2": r2_score(
            y_test,
            baseline_predictions
        ),
    }

    # --------------------------------------------------
    # Return Model Results
    # --------------------------------------------------

    return {
        "model": model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "predictions": predictions,
        "metrics": metrics,
        "baseline_metrics": baseline_metrics,
    }


# --------------------------------------------------
# 4. CROSS-VALIDATION
# --------------------------------------------------

def perform_cross_validation(frame: pd.DataFrame):
    """
    Perform Leave-One-Out Cross-Validation (LOOCV).

    Each observation is used once as a validation
    observation while the remaining observations
    are used for training.
    """

    print("\n[4] Performing Leave-One-Out Cross-Validation...")

    X = frame[[FEATURE]]
    y = frame[TARGET]

    loo = LeaveOneOut()

    scores = cross_val_score(
        LinearRegression(),
        X,
        y,
        cv=loo,
        scoring="neg_mean_absolute_error"
    )

    cv_mae = -scores.mean()

    print(f"LOOCV MAE: {cv_mae:.4f}")

    return cv_mae


# --------------------------------------------------
# 5. DISPLAY MODEL RESULTS
# --------------------------------------------------

def display_results(results: dict, cv_mae: float):
    """
    Print model coefficients, metrics,
    baseline comparison and predictions.
    """

    model = results["model"]

    X_test = results["X_test"]
    y_test = results["y_test"]

    predictions = results["predictions"]

    metrics = results["metrics"]
    baseline = results["baseline_metrics"]

    print("\n" + "=" * 60)
    print("LINEAR REGRESSION - STUDENT PERFORMANCE")
    print("=" * 60)

    print("\nMODEL COEFFICIENTS")

    print(f"Intercept : {model.intercept_:.4f}")
    print(f"Slope     : {model.coef_[0]:.4f}")

    print("\nREGRESSION EQUATION")

    print(
        f"Predicted {TARGET} = "
        f"{model.intercept_:.4f} + "
        f"{model.coef_[0]:.4f} × {FEATURE}"
    )

    print("\nMODEL EVALUATION")

    for name, value in metrics.items():
        print(f"{name.upper():<10}: {value:.4f}")

    print("\nBASELINE COMPARISON")

    print(f"{'Metric':<12}{'Baseline':<15}{'Regression'}")

    print(
        f"{'MAE':<12}"
        f"{baseline['mae']:<15.4f}"
        f"{metrics['mae']:.4f}"
    )

    print(
        f"{'MSE':<12}"
        f"{baseline['mse']:<15.4f}"
        f"{metrics['mse']:.4f}"
    )

    print("\nCROSS-VALIDATION")

    print(f"LOOCV MAE: {cv_mae:.4f}")

    # Prediction comparison.
    comparison = pd.DataFrame({
        FEATURE: X_test[FEATURE].to_numpy(),
        "actual_marks": y_test.to_numpy(),
        "predicted_marks": predictions,
        "residual": y_test.to_numpy() - predictions,
    })

    comparison = comparison.sort_values(FEATURE)

    print("\nACTUAL VS PREDICTED VALUES")

    print(comparison.to_string(index=False))

    print("\n" + "=" * 60)

    if metrics["mae"] < baseline["mae"]:
        print("Linear Regression has lower MAE than the baseline.")
    else:
        print("Baseline MAE is equal to or better than the model.")

    print("=" * 60)


# --------------------------------------------------
# 6. DRAW REGRESSION LINE
# --------------------------------------------------

def save_regression_plot(results: dict):
    """
    Draw training observations, testing observations
    and the fitted regression line.
    """

    print("\n[5] Generating regression plot...")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model = results["model"]

    X_train = results["X_train"]
    X_test = results["X_test"]

    y_train = results["y_train"]
    y_test = results["y_test"]

    # Generate points for a smooth regression line.
    x_min = X_train[FEATURE].min()
    x_max = X_train[FEATURE].max()

    x_line = np.linspace(
        x_min,
        x_max,
        200
    )

    x_line_frame = pd.DataFrame({
        FEATURE: x_line
    })

    y_line = model.predict(x_line_frame)

    fig, ax = plt.subplots(figsize=(10, 6))

    # Training observations.
    ax.scatter(
        X_train[FEATURE],
        y_train,
        label="Training observations",
        s=65
    )

    # Testing observations.
    ax.scatter(
        X_test[FEATURE],
        y_test,
        label="Testing observations",
        marker="x",
        s=80
    )

    # Fitted line.
    ax.plot(
        x_line,
        y_line,
        label="Fitted regression line",
        linewidth=2.5
    )

    ax.set_title(
        "Study Hours vs Average Marks"
    )

    ax.set_xlabel("Study Hours")
    ax.set_ylabel("Average Marks")

    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "linear-regression-student-fit.png"
    )

    fig.savefig(
        output_path,
        dpi=160
    )

    plt.close(fig)

    print(f"Regression plot saved: {output_path}")


# --------------------------------------------------
# 7. RESIDUAL PLOT
# --------------------------------------------------

def save_residual_plot(results: dict):
    """
    Draw residuals against predicted values.

    Residual = Actual value - Predicted value
    """

    print("\n[6] Generating residual plot...")

    y_test = results["y_test"]
    predictions = results["predictions"]

    residuals = (
        np.asarray(y_test)
        - np.asarray(predictions)
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(
        predictions,
        residuals,
        s=65
    )

    # Zero-residual reference line.
    ax.axhline(
        y=0,
        linestyle="--",
        linewidth=1.5
    )

    ax.set_title(
        "Residuals vs Predicted Average Marks"
    )

    ax.set_xlabel("Predicted Average Marks")
    ax.set_ylabel("Residual (Actual - Predicted)")

    ax.grid(alpha=0.25)

    fig.tight_layout()

    output_path = (
        OUTPUT_DIR
        / "residuals_student.png"
    )

    fig.savefig(
        output_path,
        dpi=160
    )

    plt.close(fig)

    print(f"Residual plot saved: {output_path}")


# --------------------------------------------------
# 8. SAVE PREDICTIONS
# --------------------------------------------------

def save_predictions(results: dict):
    """
    Save test observations, predictions and residuals
    into a CSV file.
    """

    y_test = results["y_test"]
    X_test = results["X_test"]

    predictions = results["predictions"]

    comparison = pd.DataFrame({
        FEATURE: X_test[FEATURE].to_numpy(),
        "actual_marks": y_test.to_numpy(),
        "predicted_marks": predictions,
        "residual": (
            y_test.to_numpy() - predictions
        ),
    })

    comparison = comparison.sort_values(FEATURE)

    output_path = (
        OUTPUT_DIR
        / "predictions.csv"
    )

    comparison.to_csv(
        output_path,
        index=False
    )

    print(f"Predictions saved: {output_path}")


# --------------------------------------------------
# 9. MAIN FUNCTION
# --------------------------------------------------

def main():

    print("\nSTARTING LINEAR REGRESSION PROJECT")

    # Step 1: Load data.
    frame = load_data()

    # Step 2: Train and evaluate.
    results = train_and_evaluate(frame)

    # Step 3: Cross-validation.
    cv_mae = perform_cross_validation(frame)

    # Step 4: Display results.
    display_results(
        results,
        cv_mae
    )

    # Step 5: Generate regression plot.
    save_regression_plot(results)

    # Step 6: Generate residual plot.
    save_residual_plot(results)

    # Step 7: Save predictions.
    save_predictions(results)

    print("\nPROJECT COMPLETED SUCCESSFULLY.")
    print(f"Check generated files in: {OUTPUT_DIR}")


# --------------------------------------------------
# 10. EXECUTION ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()
