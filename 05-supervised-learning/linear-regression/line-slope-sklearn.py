"""
Sklearn linear regression workflow:

1. Define the feature and target.
2. Validate the input arrays.
3. Split the data into training and test sets.
4. Fit sklearn LinearRegression.
5. Generate test-set predictions.
6. Calculate regression metrics.
7. Interpret the model.
8. Predict a score for a new study-hours value.
9. Calculate confidence and prediction intervals.
10. Run leave-one-out cross-validation.
11. Check linearity and residual assumptions.
12. Plot the best-fit line and test-set residuals.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, shapiro, t
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import LeaveOneOut, cross_val_score, train_test_split


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

# --------------------------------------------------
# 1. DEFINE THE FEATURE AND TARGET
# --------------------------------------------------

X = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([35, 40, 50, 55, 65], dtype=float)

# --------------------------------------------------
# 2. VALIDATE THE INPUT ARRAYS
# --------------------------------------------------

if X.shape != y.shape:
    raise ValueError("X and y must have the same shape.")
if X.size < 2:
    raise ValueError("X and y must contain at least two observations.")
if not np.isfinite(X).all() or not np.isfinite(y).all():
    raise ValueError("X and y must contain only finite values.")
if np.var(X) == 0:
    raise ValueError("X must contain at least two distinct values.")

# --------------------------------------------------
# 3. SPLIT THE DATA INTO TRAINING AND TEST SETS
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.4,
    random_state=42,
)

# --------------------------------------------------
# 4. FIT SKLEARN LINEAR REGRESSION
# --------------------------------------------------

model = LinearRegression()
model.fit(X_train.reshape(-1, 1), y_train)
slope = model.coef_[0]
intercept = model.intercept_

# --------------------------------------------------
# 5. GENERATE TEST-SET PREDICTIONS
# --------------------------------------------------

predictions = model.predict(X_test.reshape(-1, 1))

# --------------------------------------------------
# 6. CALCULATE REGRESSION METRICS
# --------------------------------------------------

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r_squared = r2_score(y_test, predictions)

train_predictions = model.predict(X_train.reshape(-1, 1))
train_residuals = y_train - train_predictions
train_ss_residual = np.sum(train_residuals ** 2)
train_ss_total = np.sum((y_train - np.mean(y_train)) ** 2)
train_r_squared = 1 - train_ss_residual / train_ss_total

sample_count = len(y_train)
denominator = sample_count - 2
if denominator <= 0:
    raise ValueError("Adjusted R-squared requires at least three training rows.")
adjusted_r_squared = (
    1 - (1 - train_r_squared) * (sample_count - 1) / denominator
)

print("Training observations:", X_train)
print("Test observations:", X_test)
print("Slope:", slope)
print("Intercept:", intercept)
print("Predictions:", predictions)
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R-squared:", r_squared)
print("Training adjusted R-squared:", adjusted_r_squared)

# --------------------------------------------------
# 7. INTERPRET THE MODEL
# --------------------------------------------------

print("\nModel interpretation:")
print(
    f"Each additional study hour changes the predicted score "
    f"by about {slope:.2f} points."
)
print(
    f"The test R-squared of {r_squared:.4f} means the model "
    f"explains about {r_squared * 100:.2f}% of test-score variation."
)

# --------------------------------------------------
# 8. PREDICT A SCORE FOR A NEW VALUE
# --------------------------------------------------

new_study_hours = 6
new_prediction = model.predict(np.array([[new_study_hours]], dtype=float))[0]
print("\nPrediction for", new_study_hours, "study hours:")
print("Sklearn prediction:", new_prediction)

# --------------------------------------------------
# 9. CALCULATE CONFIDENCE AND PREDICTION INTERVALS
# --------------------------------------------------

x_mean = np.mean(X_train)
degrees_of_freedom = len(X_train) - 2
residual_std = np.sqrt(
    np.sum(train_residuals ** 2) / degrees_of_freedom
)
sum_squared_x = np.sum((X_train - x_mean) ** 2)
distance_from_mean = (new_study_hours - x_mean) ** 2
mean_se = residual_std * np.sqrt(
    1 / len(X_train) + distance_from_mean / sum_squared_x
)
prediction_se = residual_std * np.sqrt(
    1 + 1 / len(X_train) + distance_from_mean / sum_squared_x
)
t_value = t.ppf(0.975, degrees_of_freedom)

confidence_interval = (
    new_prediction - t_value * mean_se,
    new_prediction + t_value * mean_se,
)
prediction_interval = (
    new_prediction - t_value * prediction_se,
    new_prediction + t_value * prediction_se,
)

print("95% confidence interval:", confidence_interval)
print("95% prediction interval:", prediction_interval)

# --------------------------------------------------
# 10. RUN LEAVE-ONE-OUT CROSS-VALIDATION
# --------------------------------------------------

loo = LeaveOneOut()
mae_scores = -cross_val_score(
    LinearRegression(),
    X.reshape(-1, 1),
    y,
    cv=loo,
    scoring="neg_mean_absolute_error",
)
print("\nLeave-one-out cross-validation:")
print("Mean MAE:", mae_scores.mean())

# --------------------------------------------------
# 11. CHECK LINEARITY AND RESIDUAL ASSUMPTIONS
# --------------------------------------------------

linearity_r, linearity_p = pearsonr(X_train, y_train)
normality_stat, normality_p = shapiro(train_residuals)
durbin_watson = (
    np.sum(np.diff(train_residuals) ** 2)
    / np.sum(train_residuals ** 2)
)

print("\nAssumption checks:")
print("Linearity Pearson r:", linearity_r)
print("Linearity p-value:", linearity_p)
print("Residual normality Shapiro p-value:", normality_p)
print("Durbin-Watson statistic:", durbin_watson)
print("Homoscedasticity: inspect the residual plot.")
print("These checks are indicative because the dataset is very small.")

# --------------------------------------------------
# 12. PLOT THE BEST-FIT LINE AND TEST-SET RESIDUALS
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.scatter(X, y, color="blue", label="Observed scores")
line_x = np.linspace(X.min(), X.max(), 100)
line_y = intercept + slope * line_x
plt.plot(line_x, line_y, color="red", linewidth=2, label="Best-fit line")
plt.xlabel("Study hours")
plt.ylabel("Student score")
plt.title("Sklearn Best-Fit Line")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "sklearn-best-fit-line.png", dpi=160)
plt.show()

residuals = y_test - predictions
plt.scatter(predictions, residuals, color="purple", label="Residuals")
plt.axhline(y=0, color="black", linestyle="--", linewidth=1.5)
plt.xlabel("Predicted student score")
plt.ylabel("Residual (actual - predicted)")
plt.title("Sklearn Residual Plot")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "sklearn-residuals.png", dpi=160)
plt.show()
