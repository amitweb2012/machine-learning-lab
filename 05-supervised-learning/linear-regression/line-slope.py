"""
Manual linear regression workflow:

1. Define the feature and target.
2. Validate the input arrays.
3. Split the data into training and test sets.
4. Calculate the slope and intercept manually.
5. Generate test-set predictions.
6. Calculate regression metrics.
7. Interpret the model.
8. Predict a score for a new study-hours value.
9. Calculate confidence and prediction intervals.
10. Run manual leave-one-out cross-validation.
11. Check linearity and residual assumptions.
12. Plot the best-fit line and test-set residuals.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, shapiro, t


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

indices = np.arange(X.size)
train_indices = np.array([0, 2, 3])
test_indices = np.array([1, 4])

X_train, X_test = X[train_indices], X[test_indices]
y_train, y_test = y[train_indices], y[test_indices]

# --------------------------------------------------
# 4. CALCULATE THE SLOPE AND INTERCEPT MANUALLY
# --------------------------------------------------

x_mean = np.mean(X_train)
y_mean = np.mean(y_train)
numerator = np.sum((X_train - x_mean) * (y_train - y_mean))
denominator = np.sum((X_train - x_mean) ** 2)
slope = numerator / denominator
intercept = y_mean - slope * x_mean

# --------------------------------------------------
# 5. GENERATE TEST-SET PREDICTIONS
# --------------------------------------------------

predictions = intercept + slope * X_test

# --------------------------------------------------
# 6. CALCULATE REGRESSION METRICS
# --------------------------------------------------

residuals = y_test - predictions
mse = np.mean(residuals ** 2)
mae = np.mean(np.abs(residuals))
rmse = np.sqrt(mse)
ss_residual = np.sum(residuals ** 2)
ss_total = np.sum((y_test - np.mean(y_test)) ** 2)
r_squared = 1 - ss_residual / ss_total

train_predictions = intercept + slope * X_train
train_residuals = y_train - train_predictions
train_ss_residual = np.sum(train_residuals ** 2)
train_ss_total = np.sum((y_train - y_mean) ** 2)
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
new_prediction = intercept + slope * new_study_hours
print("\nPrediction for", new_study_hours, "study hours:")
print("Manual prediction:", new_prediction)

# --------------------------------------------------
# 9. CALCULATE CONFIDENCE AND PREDICTION INTERVALS
# --------------------------------------------------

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
# 10. RUN MANUAL LEAVE-ONE-OUT CROSS-VALIDATION
# --------------------------------------------------

loo_mae_scores = []
for validation_index in indices:
    fold_train = indices[indices != validation_index]
    fold_x = X[fold_train]
    fold_y = y[fold_train]
    fold_x_mean = np.mean(fold_x)
    fold_y_mean = np.mean(fold_y)
    fold_slope = np.sum(
        (fold_x - fold_x_mean) * (fold_y - fold_y_mean)
    ) / np.sum((fold_x - fold_x_mean) ** 2)
    fold_intercept = fold_y_mean - fold_slope * fold_x_mean
    fold_prediction = fold_intercept + fold_slope * X[validation_index]
    loo_mae_scores.append(abs(y[validation_index] - fold_prediction))

print("\nManual leave-one-out cross-validation:")
print("Mean MAE:", np.mean(loo_mae_scores))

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
plt.title("Manual Best-Fit Line")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "manual-best-fit-line.png", dpi=160)
plt.show()

plt.scatter(predictions, residuals, color="purple", label="Residuals")
plt.axhline(y=0, color="black", linestyle="--", linewidth=1.5)
plt.xlabel("Predicted student score")
plt.ylabel("Residual (actual - predicted)")
plt.title("Manual Residual Plot")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "manual-residuals.png", dpi=160)
plt.show()
