from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from scipy.stats import chi2_contingency, pearsonr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "insurance.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

NUMERICAL_COLUMNS = ["age", "bmi", "children", "charges"]
REQUIRED_COLUMNS = {
    "age",
    "sex",
    "bmi",
    "children",
    "smoker",
    "region",
    "charges",
}
RANDOM_STATE = 42


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    frame = pd.read_csv(path)
    missing_columns = REQUIRED_COLUMNS.difference(frame.columns)
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    frame = frame[list(REQUIRED_COLUMNS)].copy()
    if frame.isnull().any().any():
        raise ValueError("Dataset contains missing values.")

    numeric_columns = ["age", "bmi", "children", "charges"]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="raise")

    if not np.isfinite(frame[numeric_columns].to_numpy()).all():
        raise ValueError("Dataset contains infinite numeric values.")

    return frame.drop_duplicates()


def preprocess(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = frame.copy()
    cleaned["sex"] = cleaned["sex"].map({"male": 0, "female": 1})
    cleaned["smoker"] = cleaned["smoker"].map({"no": 0, "yes": 1})

    if cleaned[["sex", "smoker"]].isnull().any().any():
        raise ValueError("Unexpected category in sex or smoker.")

    cleaned.rename(
        columns={"sex": "is_female", "smoker": "is_smoker"},
        inplace=True,
    )
    cleaned = pd.get_dummies(
        cleaned,
        columns=["region"],
        drop_first=True,
        dtype=int,
    )

    cleaned["bmi_category"] = pd.cut(
        cleaned["bmi"],
        bins=[0, 18.5, 24.9, 29.9, float("inf")],
        labels=["Underweight", "Normal", "Overweight", "Obese"],
    )
    cleaned = pd.get_dummies(
        cleaned,
        columns=["bmi_category"],
        drop_first=True,
        dtype=int,
    )

    scaler = StandardScaler()
    cleaned[["age", "bmi", "children"]] = scaler.fit_transform(
        cleaned[["age", "bmi", "children"]]
    )
    return cleaned


def save_and_show(fig: Figure, filename: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=160)
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def create_eda_plots(frame: pd.DataFrame) -> None:
    for column in NUMERICAL_COLUMNS:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(x=frame[column], kde=True, bins=30, ax=ax)
        ax.set_title(f"Distribution of {column}")
        ax.set_xlabel(column)
        ax.set_ylabel("Frequency")
        save_and_show(fig, f"{column}_distribution.png")

    for column in ["children", "sex", "smoker"]:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(x=frame[column], ax=ax)
        ax.set_title(f"Count of {column}")
        save_and_show(fig, f"{column}_counts.png")

    for column in NUMERICAL_COLUMNS:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(x=frame[column], ax=ax)
        ax.set_title(f"Boxplot of {column}")
        save_and_show(fig, f"{column}_boxplot.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        frame.corr(numeric_only=True),
        annot=True,
        cmap="coolwarm",
        ax=ax,
    )
    ax.set_title("Correlation Heatmap")
    save_and_show(fig, "correlation_heatmap.png")


def analyze_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected_features = [
        "age",
        "bmi",
        "children",
        "is_female",
        "is_smoker",
        "region_northwest",
        "region_southeast",
        "region_southwest",
        "bmi_category_Normal",
        "bmi_category_Overweight",
        "bmi_category_Obese",
    ]

    correlations = {
        feature: pearsonr(frame[feature], frame["charges"])[0]
        for feature in selected_features
    }
    correlation_df = pd.DataFrame(
        correlations.items(),
        columns=["Feature", "Pearson Correlation"],
    ).sort_values("Pearson Correlation", ascending=False)

    categorical_features = [
        "is_female",
        "is_smoker",
        "region_northwest",
        "region_southeast",
        "region_southwest",
        "bmi_category_Normal",
        "bmi_category_Overweight",
        "bmi_category_Obese",
    ]
    frame = frame.copy()
    frame["charges_bin"] = pd.qcut(
        frame["charges"],
        q=4,
        labels=False,
    )

    chi2_results = {}
    for feature in categorical_features:
        contingency = pd.crosstab(frame[feature], frame["charges_bin"])
        chi2_stat, p_value, _, _ = chi2_contingency(contingency)
        chi2_results[feature] = {
            "chi2_statistic": chi2_stat,
            "p_value": float(p_value),  # pyright: ignore[reportArgumentType]
        }

    chi2_df = pd.DataFrame(chi2_results).T.sort_values("p_value")
    return correlation_df, chi2_df


def train_and_evaluate(frame: pd.DataFrame) -> dict[str, float]:
    feature_columns = [
        "age",
        "is_female",
        "bmi",
        "children",
        "is_smoker",
        "region_southeast",
        "bmi_category_Obese",
        "region_northwest",
    ]
    X = frame[feature_columns]
    y = frame["charges"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=RANDOM_STATE,
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    sample_count = len(y_test)
    feature_count = X_test.shape[1]
    denominator = sample_count - feature_count - 1
    if denominator <= 0:
        raise ValueError(
            "Adjusted R² requires more test observations than features."
        )
    adjusted_r2 = 1 - (1 - r2) * (sample_count - 1) / denominator

    return {
        "mae": mean_absolute_error(y_test, predictions),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": r2,
        "adjusted_r2": adjusted_r2,
    }


def main() -> None:
    frame = load_data()
    create_eda_plots(frame)

    cleaned = preprocess(frame)
    correlation_df, chi2_df = analyze_features(cleaned)
    print("\nPearson correlations:")
    print(correlation_df.to_string(index=False))
    print("\nChi-square results:")
    print(chi2_df.to_string())

    metrics = train_and_evaluate(cleaned)
    print("\nLinear regression metrics:")
    for name, value in metrics.items():
        print(f"{name.upper():<5}: {value:.4f}")


if __name__ == "__main__":
    main()
