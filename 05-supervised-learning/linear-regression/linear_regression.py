"""Train and evaluate a simple linear regression model.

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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "study_hours_scores.csv"
OUTPUT_DIR = BASE_DIR / "outputs"


def load_data(path: Path = DATA_PATH):
    """Load and validate the example dataset."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    frame = pd.read_csv(path)
    required = {"study_hours", "exam_score"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if frame[list(required)].isnull().any().any():
        raise ValueError("Dataset contains missing values.")
    if len(frame) < 5:
        raise ValueError("At least five observations are required.")
    return frame


def train_and_evaluate(frame: pd.DataFrame, random_state: int = 42):
    """Fit on training observations and evaluate on held-out observations."""
    X = frame[["study_hours"]]
    y = frame["exam_score"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, predictions)
    metrics = {
        "mae": mean_absolute_error(y_test, predictions),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": r2_score(y_test, predictions),
    }
    return model, X_train, X_test, y_train, y_test, predictions, metrics


def save_plots(frame, model, y_test, predictions):
    """Save a fitted-line chart and held-out residual chart."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    x_values = frame[["study_hours"]].to_numpy()
    x_line = np.linspace(x_values.min(), x_values.max(), 200).reshape(-1, 1)
    y_line = model.predict(x_line)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.scatter(frame["study_hours"], frame["exam_score"], label="Observed data", s=55)
    ax.plot(x_line, y_line, label="Fitted regression line", linewidth=2.5)
    ax.set(title="Study Hours vs Exam Score", xlabel="Study hours", ylabel="Exam score")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "linear-regression-fit.png", dpi=160)
    plt.close(fig)

    residuals = np.asarray(y_test) - np.asarray(predictions)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.scatter(predictions, residuals, s=60)
    ax.axhline(0, linestyle="--", linewidth=1.5)
    ax.set(title="Residuals vs Predicted Scores", xlabel="Predicted score", ylabel="Residual (actual - predicted)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "residuals.png", dpi=160)
    plt.close(fig)


def main():
    frame = load_data()
    model, X_train, X_test, y_train, y_test, predictions, metrics = train_and_evaluate(frame)

    print("\nLINEAR REGRESSION — STUDY HOURS / EXAM SCORE")
    print("-" * 52)
    print(f"Training rows : {len(X_train)}")
    print(f"Test rows     : {len(X_test)}")
    print(f"Intercept     : {model.intercept_:.4f}")
    print(f"Slope         : {model.coef_[0]:.4f}")
    print(f"Equation      : predicted_score = {model.intercept_:.3f} + {model.coef_[0]:.3f} × study_hours")
    print("\nHeld-out metrics")
    for name, value in metrics.items():
        print(f"{name.upper():<8}: {value:.4f}")

    comparison = pd.DataFrame({
        "study_hours": X_test["study_hours"].to_numpy(),
        "actual_score": y_test.to_numpy(),
        "predicted_score": predictions,
        "residual": y_test.to_numpy() - predictions,
    }).sort_values("study_hours")
    print("\nPredictions")
    print(comparison.to_string(index=False))

    save_plots(frame, model, y_test, predictions)
    print(f"\nCharts saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
