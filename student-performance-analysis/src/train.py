"""
Student Performance: supervised ML baseline + honest evaluation.

Input : data/student_performance.csv (relative to the project root)
Target: performance band derived from the average of math/science/english.
Features: study_hours, attendance, gender (subject marks are deliberately excluded).

IMPORTANT: The supplied CSV has only 10 rows. Leave-One-Out CV is used to
demonstrate evaluation, but its accuracy is highly uncertain and is not
production evidence. Collect substantially more representative rows before
trusting or deploying a model.
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix
)
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "data" / "student_performance.csv"
OUTPUT_DIR = BASE_DIR / "model_outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(CSV_PATH)

required = {
    "gender", "study_hours", "attendance", "math", "science", "english"
}
missing_columns = required - set(df.columns)
if missing_columns:
    raise ValueError(f"CSV is missing required columns: {sorted(missing_columns)}")

# Validate ranges. Invalid values are treated as missing; imputation happens
# inside each CV training fold to avoid leaking validation-fold information.
df = df.copy()
for col, (low, high) in {
    "study_hours": (0, 24),
    "attendance": (0, 100),
    "math": (0, 100),
    "science": (0, 100),
    "english": (0, 100),
}.items():
    df[col] = pd.to_numeric(df[col], errors="coerce")
    invalid_mask = df[col].notna() & ~df[col].between(low, high)
    # Replace out-of-range values with the median of valid observations.
    # This mirrors the cleaning intent of the EDA script, but uses median
    # rather than mean to reduce sensitivity to extreme values.
    valid_values = df.loc[df[col].between(low, high), col]
    if invalid_mask.any():
        if valid_values.empty:
            raise ValueError(f"No valid values available to repair {col}.")
        df.loc[invalid_mask, col] = valid_values.median()

# A row without all three subject marks cannot receive the defined target.
df = df.dropna(subset=["math", "science", "english"]).reset_index(drop=True)
if len(df) < 5:
    raise ValueError("At least 5 complete rows are required for this demo.")

df["average_marks"] = df[["math", "science", "english"]].mean(axis=1)
df["performance"] = pd.cut(
    df["average_marks"],
    bins=[-np.inf, 70, 80, 90, np.inf],
    labels=["Needs Improvement", "Average", "Good", "Excellent"],
    right=False,
).astype(str)

# Do not include math/science/english/average_marks in X: they define y.
feature_columns = ["study_hours", "attendance", "gender"]
X = df[feature_columns]
y = df["performance"]

numeric_features = ["study_hours", "attendance"]
categorical_features = ["gender"]

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", SimpleImputer(strategy="median"), numeric_features),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical_features),
    ]
)

model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
    )),
])

# LOOCV makes one out-of-fold prediction for every row. With just 10 rows,
# even this estimate will have very high variance.
cv = LeaveOneOut()
predictions = cross_val_predict(model, X, y, cv=cv)

labels = ["Needs Improvement", "Average", "Good", "Excellent"]
accuracy = accuracy_score(y, predictions)
balanced_accuracy = balanced_accuracy_score(y, predictions)
majority_class_reference = y.value_counts(normalize=True).max()

print("\n=== DATASET ===")
print(f"Rows evaluated: {len(df)}")
print("\nTarget class counts:")
print(y.value_counts().reindex(labels, fill_value=0))

print("\n=== LEAVE-ONE-OUT CROSS-VALIDATION ===")
print(f"Model accuracy:          {accuracy:.3f} ({accuracy:.1%})")
print(f"Balanced accuracy:       {balanced_accuracy:.3f} ({balanced_accuracy:.1%})")
print(f"Majority-class reference: {majority_class_reference:.3f} ({majority_class_reference:.1%})")
print("\nClassification report:")
print(classification_report(
    y, predictions, labels=labels, zero_division=0
))
print("Confusion matrix (rows=actual, columns=predicted):")
print(pd.DataFrame(
    confusion_matrix(y, predictions, labels=labels),
    index=[f"actual_{x}" for x in labels],
    columns=[f"pred_{x}" for x in labels],
))

results = df[["name"]].copy() if "name" in df.columns else pd.DataFrame(index=df.index)
results["actual_performance"] = y
results["predicted_performance"] = predictions
results["correct"] = results["actual_performance"] == results["predicted_performance"]
results.to_csv(OUTPUT_DIR / "loocv_predictions.csv", index=False)

# Fit a final model on all available rows for later experimentation.
model.fit(X, y)
import joblib
joblib.dump(model, OUTPUT_DIR / "student_performance_model.joblib")

print(f"\nSaved predictions: {OUTPUT_DIR / 'loocv_predictions.csv'}")
print(f"Saved fitted model: {OUTPUT_DIR / 'student_performance_model.joblib'}")
print("\nCAUTION:")
print("- This dataset contains only 10 students; one row changes accuracy by 10 points.")
print("- The target is a rule-based band derived from exam marks, not an independent outcome.")
print("- This model estimates the band from study hours, attendance and gender only.")
print("- Do not interpret feature relationships as causal or deploy this model.")
print("- For a meaningful estimate, gather hundreds/thousands of representative records,")
print("  then use a stratified train/test split and cross-validation.")
