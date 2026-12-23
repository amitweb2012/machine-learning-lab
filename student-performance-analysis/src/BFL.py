
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. CREATE DATASET
# ==========================================

# Independent variable: Age
X = np.array([22, 25, 28, 30, 35, 40, 45, 50],
             dtype=float)

# Dependent variable: Salary
y = np.array([25000, 30000, 35000, 40000,
              50000, 60000, 65000, 75000],
             dtype=float)

# ==========================================
# 2. FEATURE SCALING
# ==========================================

# Scale age to improve gradient descent stability
X_mean = X.mean()
X_std = X.std()

X_scaled = (X - X_mean) / X_std

# ==========================================
# 3. INITIALIZE PARAMETERS
# ==========================================

m = 0.0  # Slope
b = 0.0  # Intercept

learning_rate = 0.01
epochs = 2000

n = len(X)

# Store cost history
cost_history = []

# ==========================================
# 4. PREDICTION FUNCTION
# ==========================================

def predict(X, m, b):
    return m * X + b


# ==========================================
# 5. COST FUNCTION (MSE)
# ==========================================

def cost_function(y_actual, y_predicted):

    errors = y_predicted - y_actual

    mse = np.mean(errors ** 2)

    return mse


# ==========================================
# 6. GRADIENT DESCENT
# ==========================================

for epoch in range(epochs):

    # Step 1: Predictions
    y_predicted = predict(X_scaled, m, b) # Predicted values

    # Step 2: Calculate cost
    cost = cost_function(y, y_predicted) # Mean Squared Error

    cost_history.append(cost)

    # Step 3: Calculate errors
    errors = y_predicted - y

    # Step 4: Calculate gradients
    dm = (2 / n) * np.sum(errors * X_scaled) # Gradient for the slope

    db = (2 / n) * np.sum(errors) # Gradient for the intercept

    # Step 5: Update parameters
    m = m - learning_rate * dm # Update slope

    b = b - learning_rate * db # Update intercept

    # Display progress
    if epoch % 200 == 0:
        print(
            f"Epoch: {epoch}, "
            f"Cost: {cost:.2f}, "
            f"Slope: {m:.2f}, "
            f"Intercept: {b:.2f}"
        )

print("\nGradient Descent completed.")
print(f"Final Cost: {cost:.2f}, Final Slope: {m:.2f}, Final Intercept: {b:.2f}")

# ==========================================
# 7. FINAL MODEL
# ==========================================

print("\n========== FINAL MODEL ==========")

print("Scaled slope:", m)
print("Intercept:", b)

# Convert scaled slope to original age units
original_slope = m / X_std
original_intercept = b - (m * X_mean / X_std)

print("Original slope:", original_slope)
print("Original intercept:", original_intercept)

print(
    f"\nRegression Equation: "
    f"Salary = {original_slope:.2f} * Age "
    f"+ ({original_intercept:.2f})"
)


# ==========================================
# 8. PREDICTION
# ==========================================

age = 32

scaled_age = (age - X_mean) / X_std

predicted_salary = predict(
    scaled_age, m, b
)

print(f"\nPredicted salary for age {age}: "
      f"₹{predicted_salary:.2f}")


# ==========================================
# 9. MODEL EVALUATION
# ==========================================

y_predicted = predict(X_scaled, m, b)

mae = np.mean(np.abs(y - y_predicted))  # Mean Absolute Error

mse = np.mean((y - y_predicted) ** 2) # Mean Squared Error

rmse = np.sqrt(mse) # Root Mean Squared Error

ss_total = np.sum((y - y.mean()) ** 2) # Total Sum of Squares

ss_residual = np.sum((y - y_predicted) ** 2) # Residual Sum of Squares

r2 = 1 - (ss_residual / ss_total) # R-squared Score

print("\n========== MODEL EVALUATION ==========")

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)


# ==========================================
# 10. VISUALIZE BEST FIT LINE
# ==========================================

plt.figure(figsize=(10, 6))

plt.scatter(
    X, y,
    color="blue",
    label="Actual Salary"
)

# Generate smooth line
X_line = np.linspace(X.min(), X.max(), 100)

X_line_scaled = (X_line - X_mean) / X_std

y_line = predict(X_line_scaled, m, b)

plt.plot(
    X_line,
    y_line,
    color="red",
    label="Best Fit Line"
)

plt.xlabel("Age")
plt.ylabel("Salary")

plt.title("Linear Regression using Gradient Descent")

plt.legend()
plt.grid(True)

plt.show()


# ==========================================
# 11. VISUALIZE COST REDUCTION
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(cost_history)

plt.xlabel("Epochs")
plt.ylabel("Mean Squared Error")

plt.title("Cost Function Optimization")

plt.grid(True)

plt.show()

# ==========================================
# 12. MATHEMATICS BEHIND THE CODE
# ==========================================

# Prediction:
#   y_hat = m * x + b
#
# Mean squared error:
#   J(m, b) = (1 / n) * sum((m * x_i + b - y_i) ** 2)
#
# Gradient for the slope:
#   dJ/dm = (2 / n) * sum((m * x_i + b - y_i) * x_i)
#
# Gradient for the intercept:
#   dJ/db = (2 / n) * sum(m * x_i + b - y_i)
#
# Parameter updates, where alpha is the learning rate:
#   m = m - alpha * dJ/dm
#   b = b - alpha * dJ/db

