# 📈 Linear Regression — From Intuition to Implementation

<p align="center">
  <strong>Understand the line. Learn the math. Train your first regression model.</strong><br/>
  A practical, visual, beginner-friendly walkthrough of simple linear regression with Python.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Topic-Supervised%20Learning-2563eb?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Algorithm-Linear%20Regression-0f766e?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Level-Beginner%20%E2%86%92%20Intermediate-f59e0b?style=for-the-badge" />
</p>

---

## 🎯 What you'll learn

By the end of this lesson, you will be able to:

- Explain supervised learning, regression, features, and targets.
- Understand the straight-line equation and interpret slope and intercept.
- Fit a line by minimizing the sum of squared errors.
- Build a model with **scikit-learn** and make predictions.
- Evaluate predictions with MAE, MSE, RMSE, and R².
- Read residual plots and identify common regression assumptions.
- Understand gradient descent and the role of the learning rate.
- Run a complete, reproducible example using the included CSV dataset.

## 🧭 Contents

1. [What is linear regression?](#1-what-is-linear-regression)
2. [A visual intuition](#2-a-visual-intuition)
3. [The mathematical model](#3-the-mathematical-model)
4. [Example data](#4-example-data)
5. [How does the best-fit line work?](#5-how-does-the-best-fit-line-work)
6. [Cost function: mean squared error](#6-cost-function-mean-squared-error)
7. [Gradient descent](#7-gradient-descent)
8. [Global minimum](#8-global-minimum)
9. [Learning rate: why it matters and how to choose it](#9-learning-rate-why-it-matters-and-how-to-choose-it)
10. [Convergence theorem and repeated updates](#10-convergence-theorem-and-repeated-updates)
11. [Build the model with Python](#11-build-the-model-with-python)
12. [Evaluate the model](#12-evaluate-the-model)
13. [Residual analysis and assumptions](#13-residual-analysis-and-assumptions)
14. [Simple vs. multiple linear regression](#14-simple-vs-multiple-linear-regression)
15. [Common mistakes](#15-common-mistakes)
16. [Practice exercises](#16-practice-exercises)
17. [Run locally](#17-run-locally)
18. [Project examples and Adjusted R-squared](#18-project-examples-and-adjusted-r-squared)

---

## 1. What is linear regression?

**Linear Regression** is a supervised machine-learning algorithm used to predict a continuous numerical value from one or more input variables.

Examples:

| Problem | Input feature(s) | Continuous target |
|---|---|---|
| Salary estimation | Years of experience | Annual salary |
| House-price estimation | Area, bedrooms, location features | House price |
| Sales forecasting | Advertising spend | Sales revenue |
| Energy prediction | Temperature, building features | Energy usage |

The training data contains examples with known answers (labels). The algorithm learns a relationship between inputs and the target, then uses that relationship to predict targets for new inputs.

> **Regression predicts a quantity.** Classification predicts a category.

## 2. A visual intuition

Imagine that we have observations of study hours and exam scores. The points do not lie perfectly on one line, but they show an upward trend. Linear regression finds a line that describes that trend.

![Study hours versus exam score with fitted regression line](assets/linear-regression-fit.png)

*The points are observed examples; the line is the model's prediction across the range of study hours.*

The line does not need to pass through every point. It aims to minimize a defined measure of prediction error.

## 3. The mathematical model

For one input feature, linear regression predicts a value using this equation:

<p align="center">
  <img src="assets/formulas/linear-model.svg" alt="Predicted y equals beta zero plus beta one times x" />
</p>

| Symbol | Meaning |
|---|---|
| `x` | Input feature (for example, study hours) |
| `y` | Actual target value |
| `ŷ` | Predicted target value |
| `β₀` | Intercept: predicted value when x = 0 |
| `β₁` | Slope: expected change in prediction for a one-unit increase in x |

### A small numerical example

Suppose a fitted model is:

<p align="center">
  <img src="assets/formulas/prediction-example.svg" alt="Predicted score equals 42 plus 5.2 times 6, which equals 73.2" />
</p>

The model predicts a score of **73.2**. This is a prediction, not a guarantee or a causal claim.

### How to interpret the coefficients

- A positive slope means the predicted target increases as the feature increases.
- A negative slope means the predicted target decreases as the feature increases.
- A slope close to zero means the fitted linear relationship is weak in magnitude.
- The intercept is the model's prediction at zero input; it may not have a useful real-world interpretation if zero is outside the observed range.


## 4. Example data

This lesson includes a small, synthetic dataset:

**File:** `data/study_hours_scores.csv`

| Study hours | Exam score |
|---:|---:|
| 1.0 | 47 |
| 2.0 | 52 |
| 2.5 | 57 |
| 3.0 | 60 |
| 4.0 | 65 |
| 4.5 | 68 |
| 5.0 | 72 |
| 6.0 | 76 |
| 6.5 | 78 |
| 7.0 | 84 |
| 8.0 | 87 |
| 9.0 | 94 |

- **Feature (X):** study hours
- **Target (y):** exam score
- **Rows:** 12

The values are illustrative and created for learning. They do not represent real students or prove that studying alone causes a particular score.

## 5. How does the best-fit line work?


### Step-by-step: how to draw the best-fit line

A **best-fit line** is a straight line that represents the overall trend in a scatter plot. In ordinary least-squares linear regression, it is the line that minimizes the sum of squared vertical residuals.

#### Step 1 — Collect paired observations

You need two numerical columns:

- **X (independent variable):** the input or feature.
- **Y (dependent variable):** the actual outcome or target.

For a small worked example, use these five observations:

| X | Y |
|---:|---:|
| 1 | 2 |
| 2 | 3 |
| 3 | 5 |
| 4 | 4 |
| 5 | 6 |

Each row is one point: (1, 2), (2, 3), and so on.

#### Step 2 — Draw the scatter plot

1. Draw a horizontal X-axis and a vertical Y-axis.
2. Choose a sensible scale for each axis. Here, both axes can run from 0 to 7.
3. Plot each pair as a dot. Do not connect the dots.
4. Look for the overall pattern. These observations show a positive trend: larger X values generally go with larger Y values.

#### Step 3 — Calculate the mean of X and Y

The least-squares line with an intercept passes through the point (mean X, mean Y).

```text
Mean X = (1 + 2 + 3 + 4 + 5) / 5 = 3
Mean Y = (2 + 3 + 5 + 4 + 6) / 5 = 4
```

So the line must pass through **(3, 4)**.

#### Step 4 — Calculate the slope (β₁)

The slope tells us how much the predicted Y changes when X increases by one unit.

Use the least-squares formula:

```text
β₁ = Σ[(xᵢ − x̄)(yᵢ − ȳ)] / Σ[(xᵢ − x̄)²]
```

Calculate the columns:

| X | Y | X − 3 | Y − 4 | (X − 3)(Y − 4) | (X − 3)² |
|---:|---:|---:|---:|---:|---:|
| 1 | 2 | -2 | -2 | 4 | 4 |
| 2 | 3 | -1 | -1 | 1 | 1 |
| 3 | 5 | 0 | 1 | 0 | 0 |
| 4 | 4 | 1 | 0 | 0 | 1 |
| 5 | 6 | 2 | 2 | 4 | 4 |
| **Sum** | | | | **9** | **10** |

Therefore:

```text
β₁ = 9 / 10 = 0.9
```

The fitted line rises by 0.9 Y units for every one-unit increase in X.

#### Step 5 — Calculate the intercept (β₀)

Use the mean point and the slope:

```text
β₀ = ȳ − β₁x̄
   = 4 − (0.9 × 3)
   = 1.3
```

#### Step 6 — Write the best-fit line equation

Substitute the intercept and slope into the linear model:

```text
Predicted Y = β₀ + β₁X
Predicted Y = 1.3 + 0.9X
```

This is the least-squares best-fit line for the five example points.

#### Step 7 — Calculate predicted values and residuals

Put each X value into the equation. A residual is actual Y minus predicted Y.

| X | Actual Y | Predicted Y = 1.3 + 0.9X | Residual = actual − predicted |
|---:|---:|---:|---:|
| 1 | 2 | 2.2 | -0.2 |
| 2 | 3 | 3.1 | -0.1 |
| 3 | 5 | 4.0 | 1.0 |
| 4 | 4 | 4.9 | -0.9 |
| 5 | 6 | 5.8 | 0.2 |

A positive residual means the point is above the line; a negative residual means it is below the line.

#### Step 8 — Check the squared error

Square each residual and add the results:

```text
SSE = (-0.2)² + (-0.1)² + (1.0)² + (-0.9)² + (0.2)²
    = 0.04 + 0.01 + 1.00 + 0.81 + 0.04
    = 1.90
```

The least-squares method selects the slope and intercept that make this sum as small as possible. Do not choose a line just because it looks visually close.

#### Step 9 — Draw the line on the scatter plot

To draw the line by hand, calculate two predicted points at the ends of the X range. For example:

- At X = 1, predicted Y = 2.2.
- At X = 5, predicted Y = 5.8.

Mark (1, 2.2) and (5, 5.8), then draw a straight line through them. The line should also pass through the mean point (3, 4). Keep the original observed dots visible so you can compare them with the fitted line.

#### Mermaid diagram — best-fit line workflow

The following diagram summarizes the full process from raw observations to the fitted line:

```mermaid
flowchart TD
    A([Start: paired X and Y data]) --> B[Plot observations on a scatter plot]
    B --> C[Calculate mean X and mean Y]
    C --> D[Calculate slope beta 1]
    D --> E[Calculate intercept beta 0]
    E --> F[Build equation: predicted Y = beta 0 + beta 1 X]
    F --> G[Calculate predicted Y for each X]
    G --> H[Calculate residuals: actual Y - predicted Y]
    H --> I[Square residuals and calculate SSE]
    I --> J{Is SSE minimized?}
    J -- No --> K[Adjust slope and intercept]
    K --> F
    J -- Yes --> L[Draw and inspect the best-fit line]
    L --> M([End])
```

#### Python example — draw the best-fit line

This example calculates the coefficients with the formulas above, plots the observed points, and draws the fitted line. Install the dependencies with `pip install numpy matplotlib`.

```python
import numpy as np
import matplotlib.pyplot as plt

# Step 1: observed data
x = np.array([1, 2, 3, 4, 5], dtype=float)
y = np.array([2, 3, 5, 4, 6], dtype=float)

# Step 2: calculate means
x_mean = np.mean(x)
y_mean = np.mean(y)

# Step 3: calculate slope and intercept
slope = np.sum((x - x_mean) * (y - y_mean)) / np.sum((x - x_mean) ** 2)
intercept = y_mean - slope * x_mean

# Step 4: calculate predictions and sum of squared errors
y_pred = intercept + slope * x
residuals = y - y_pred
sse = np.sum(residuals ** 2)

print(f"Slope: {slope:.2f}")
print(f"Intercept: {intercept:.2f}")
print(f"Best-fit equation: y = {intercept:.2f} + {slope:.2f}x")
print(f"Sum of squared errors: {sse:.2f}")

# Step 5: create points along the line for a smooth plot
x_line = np.linspace(x.min(), x.max(), 100)
y_line = intercept + slope * x_line

# Step 6: plot observations and fitted line
plt.scatter(x, y, label="Observed data")
plt.plot(x_line, y_line, label="Best-fit line")
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Drawing the Least-Squares Best-Fit Line")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
```

Expected coefficient output:

```text
Slope: 0.90
Intercept: 1.30
Best-fit equation: y = 1.30 + 0.90x
Sum of squared errors: 1.90
```

**Remember:** a best-fit line does not have to pass through every observation. It balances the vertical errors so that their squared total is minimized. The fitted line describes the trend in the data; it does not by itself prove that X causes Y.

For every observation, the model produces a prediction. The vertical difference between the actual value and predicted value is called a **residual**:

<p align="center">
  <img src="assets/formulas/residual.svg" alt="Residual e sub i equals actual y sub i minus predicted y sub i" />
</p>

The least-squares method chooses the intercept and slope that minimize the sum of squared residuals:

<p align="center">
  <img src="assets/formulas/sse.svg" alt="Sum of squared errors equals the sum of squared actual minus predicted values" />
</p>

Squaring makes negative and positive errors contribute positively and penalizes larger errors more strongly.

![Best-fit line showing observed points, predictions, and vertical residuals](assets/least-squares-residuals.svg)

*Each vertical dashed segment is a residual: actual value minus the line's predicted value. Least squares chooses the line that minimizes the sum of squared residuals.*

For simple linear regression with an intercept, the ordinary least-squares estimates are:

**Slope:**

<p align="center">
  <img src="assets/formulas/slope.svg" alt="Beta one equals covariance numerator divided by sum of squared deviations of x" />
</p>

**Intercept:**

<p align="center">
  <img src="assets/formulas/intercept.svg" alt="Beta zero equals mean y minus beta one times mean x" />
</p>

Here, x-bar and y-bar are the sample means.


## 6. Cost function: mean squared error

A common objective is **Mean Squared Error (MSE)**:

<p align="center">
  <img src="assets/formulas/mse.svg" alt="Mean squared error is one over n times the sum of squared residuals" />
</p>

For the linear model, the cost as a function of the intercept and slope is:

<p align="center">
  <img src="assets/formulas/cost-function.svg" alt="Mean squared error cost function for beta zero and beta one" />
</p>

The training process seeks coefficient values that make this cost small.

**Why square the errors?** Squaring gives a smooth, differentiable objective, prevents positive and negative errors from cancelling, and gives greater weight to large errors. A limitation is that outliers can have a strong influence.


## 7. Gradient descent

Gradient descent is an iterative optimization method. It starts with initial coefficient values and repeatedly moves them in the direction that decreases the cost.

For MSE with one feature, the two partial derivatives are:

**Gradient for the intercept:**

<p align="center">
  <img src="assets/formulas/gradient-beta0.svg" alt="Partial derivative of cost with respect to beta zero" />
</p>

**Gradient for the slope:**

<p align="center">
  <img src="assets/formulas/gradient-beta1.svg" alt="Partial derivative of cost with respect to beta one" />
</p>

Update both coefficients:

<p align="center">
  <img src="assets/formulas/gradient-update.svg" alt="Gradient descent update rules for beta zero and beta one" />
</p>

Here, **α (alpha)** is the learning rate.

- Too small: learning can be very slow.
- Too large: updates can overshoot or diverge.
- A sensible value: cost generally decreases and eventually stabilizes.

The runnable script includes a from-scratch gradient-descent implementation so you can compare it with scikit-learn's fitted model.


## 8. Global minimum

A **minimum** is a point where a function has a low value compared with nearby points. A **global minimum** is the lowest value the function can attain over its entire allowed parameter space. A **local minimum** is only the lowest point within a nearby region.

For linear regression trained with mean squared error (MSE), the cost function is a convex quadratic function of the coefficients. Its surface is bowl-shaped (or flat in some directions). Therefore, any local minimum is also a global minimum.

<details>
<summary>Why is the MSE objective convex?</summary>

For a design matrix X and coefficient vector β, the MSE is a quadratic function of β. Its Hessian matrix is proportional to XᵀX. For any vector v:

`vᵀ Xᵀ X v = ||Xv||² ≥ 0`

So the Hessian is positive semidefinite, which means the cost is convex. If the features are linearly independent (full column rank), the Hessian is positive definite and the minimizer is unique. If not, multiple coefficient vectors can produce the same minimum predictions and cost.

</details>

**Important distinction:** the global minimum is a property of the objective function and the training data. Gradient descent is an algorithm that attempts to reach it; choosing a suitable learning rate and meeting the convergence conditions matter.

## 9. Learning rate: why it matters and how to choose it

The **learning rate**, written as `α` (alpha), controls the size of each coefficient update in gradient descent.

Think of walking downhill toward the bottom of a bowl:

- A very small step makes progress, but it may take many iterations.
- A very large step can jump over the bottom, bounce from side to side, or move farther uphill.
- A suitable step makes the cost decrease steadily and reach a stable value.

The update rule is shown above. We subtract a scaled gradient to move in the direction that reduces the cost.

### Why use a learning rate?

The gradient tells us the direction of steepest increase. We subtract a scaled gradient to move in the direction that reduces the cost. The learning rate scales that movement. Without it, we would not control how aggressively the parameters change on each iteration.

### What happens when the value is too small or too large?

| Learning-rate choice | Typical behaviour | What you may observe |
|---|---|---|
| Too small | Tiny parameter updates | Cost decreases very slowly; many iterations are needed |
| Reasonable | Controlled updates | Cost usually decreases and settles |
| Too large | Oversized updates | Cost may oscillate, increase, or become `NaN` / infinite |

### How should you choose the value?

There is no single best learning rate for every dataset. It depends on feature scales, the shape of the cost function, and the optimization method.

1. **Scale your features.** Standardize or normalize features when their numeric ranges differ greatly. This often makes optimization easier.
2. **Try a small range of values.** For example, experiment with `0.1`, `0.01`, `0.001`, and `0.0001`. These are starting points, not universal recommendations.
3. **Track the cost.** Record MSE after each iteration. A stable decrease is a useful sign; repeated increases or oscillation suggest the rate may be too high.
4. **Use a stopping rule.** Stop after a maximum number of iterations or when the cost improvement becomes smaller than a chosen tolerance.
5. **Keep the best validated setting.** Compare convergence speed and final cost; do not select a rate only because it is numerically small.

For a quadratic MSE objective with Hessian H, a standard sufficient condition for fixed-step gradient descent convergence is:

`0 < α < 2 / L`

where `L` is the largest eigenvalue of H (the gradient's Lipschitz constant). The exact scaling of H depends on how the cost is defined. This bound is theoretical; in practice, feature scaling and monitoring the cost are still important.

## 10. Convergence theorem and repeated updates

The phrase **convergence** means that repeated updates approach a stable solution. In gradient descent, we repeatedly calculate the gradient and update the coefficients:

1. Choose initial values for the intercept and slope.
2. Calculate predictions and the current cost.
3. Calculate the gradient of the cost.
4. Update the coefficients using the learning rate.
5. Repeat until the stopping condition is met.

### Gradient descent convergence result (convex, smooth case)

For a differentiable convex cost function whose gradient is `L`-Lipschitz continuous, gradient descent with a constant learning rate satisfying `0 < α < 2/L` converges in objective value to the global minimum. With a suitable step size such as `α ≤ 1/L`, the objective values do not increase, and the gradient approaches zero under the standard assumptions.

For linear regression with MSE, the cost is convex and quadratic, so this result applies. If the design matrix is rank-deficient, the minimum cost is still reachable, but the coefficient vector may not be unique.

**What this theorem does not promise:**

- It does not say every arbitrary learning rate will converge.
- It does not guarantee a fixed number of iterations is enough for a desired accuracy.
- It does not remove the need to scale features or check numerical stability.
- It does not imply that the model is accurate on unseen data; convergence only concerns minimizing the training objective.

### Practical convergence checks

- Plot cost against iteration. It should generally move downward for a suitable fixed learning rate.
- Check whether the absolute change in cost is below a tolerance for several consecutive iterations.
- Check that coefficients and cost remain finite.
- Set a maximum iteration count so training cannot run forever.

A small cost change can mean the algorithm has converged, but it can also mean the learning rate is too small. Consider both cost progress and gradient size.

## 11. Build the model with Python

The main implementation is in `linear_regression.py`. It:

1. Loads the CSV with pandas.
2. Splits rows into training and test sets.
3. Fits `LinearRegression` on training data only.
4. Predicts scores for held-out rows.
5. Prints coefficients and evaluation metrics.
6. Saves a fitted-line plot and a residual plot to `outputs/`.

Core idea:

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Intercept:", model.intercept_)
print("Slope:", model.coef_[0])
```

See the complete script for data validation, plotting, reproducibility, and metric calculations.

## 12. Evaluate the model

Do not rely on a plot or a single metric. Use multiple metrics and inspect the errors.

| Metric | Interpretation | Better value |
|---|---|---|
| MAE | Mean absolute prediction error | Lower |
| MSE | Mean squared prediction error | Lower |
| RMSE | Square root of MSE; same unit as target | Lower |
| R² | Relative fit compared with predicting the target mean | Usually closer to 1, but context matters |

The three common regression metrics are summarized below:

<p align="center">
  <img src="assets/formulas/metrics.svg" alt="Formulas for mean absolute error, root mean squared error, and R squared" />
</p>

**Important:** R² can be negative on test data when the model performs worse than the baseline that predicts the training-target mean. A high R² does not prove causality, fairness, or that the model will generalize to every population.


## 13. Residual analysis and assumptions

A residual plot shows residuals against fitted values. Ideally, residuals are scattered around zero without a clear curve or funnel shape.

![Residual plot example](assets/residuals.png)

Check these conditions when interpreting ordinary least squares:

| Assumption / concern | What to look for |
|---|---|
| Linearity | The mean relationship is reasonably linear |
| Independent errors | Residuals are not systematically dependent |
| Constant variance | Residual spread is roughly stable across fitted values |
| Residual normality | Relevant mainly for classical confidence intervals and hypothesis tests |
| Outliers and influence | A few observations do not dominate the fitted line |
| Multicollinearity | In multiple regression, predictors are not excessively redundant |

These are modelling assumptions and diagnostics, not automatic guarantees. For prediction, validate on data representative of the future use case.

## 14. Simple vs. multiple linear regression

**Simple linear regression** uses one feature. Its equation is shown in the mathematical model above.

**Multiple linear regression** uses two or more features:

<p align="center">
  <img src="assets/formulas/multiple-regression.svg" alt="Predicted y equals beta zero plus beta one x one plus beta two x two through beta p x p" />
</p>

Example house-price features could include floor area, number of bedrooms, and building age. Coefficients describe the model's conditional linear relationship while holding other included features fixed; they should not automatically be interpreted causally.


## 15. Common mistakes

- **Data leakage:** fitting preprocessing or selecting features using test data.
- **Evaluating only on training data:** training performance does not estimate performance on unseen data.
- **Extrapolating far beyond observed inputs:** a straight line may not remain plausible outside the data range.
- **Ignoring outliers:** squared-error objectives are sensitive to extreme observations.
- **Confusing correlation with causation:** a predictive relationship does not establish cause.
- **Using R² alone:** always inspect error size, residuals, and the use-case baseline.
- **Assuming every relationship is linear:** use residuals and domain knowledge to check this.

## 16. Practice exercises

### Beginner

1. Identify the feature and target in the included dataset.
2. Explain the slope and intercept in plain language.
3. Calculate the prediction for 5.5 study hours using a fitted model.
4. Find one positive and one negative residual from the model output.
5. Explain why the line does not need to pass through every point.

### Intermediate

1. Implement MSE using only Python and NumPy.
2. Change the train/test split seed. What changes and what stays similar?
3. Train with and without one unusually large target value. Compare the coefficients.
4. Implement gradient descent and plot cost against iteration.
5. Compare MAE and RMSE. Create an example where RMSE is affected more by one large error.
6. Add a second feature and fit multiple linear regression.

### Challenge

Use a house-price dataset. Create a reproducible train/test split, inspect missing values, build a baseline, train a multiple linear regression model, analyze residuals, and explain limitations in a short report.

## 17. Run locally

### Requirements

- Python 3.10 or newer
- pip
- A terminal (macOS, Linux, or Windows)

### Setup

From the repository root:

```bash
cd 05-supervised-learning/linear-regression

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Train the model and generate plots

```bash
python linear_regression.py
```

### Run the tests

```bash
pip install pytest
pytest -q
```

Generated charts and the model summary are written to `outputs/`. The committed charts in `assets/` are static reference images so the README renders immediately on GitHub.

## 📁 Project structure

```text
linear-regression/
├── README.md
├── requirements.txt
├── linear_regression.py
├── gradient_descent.py
├── data/
│   └── study_hours_scores.csv
├── assets/
│   ├── linear-regression-fit.png
│   └── residuals.png
├── outputs/                 # generated locally; ignored by Git
└── tests/
    └── test_linear_regression.py
```

## 🧠 Key takeaways

- Linear regression models a linear relationship between input features and a continuous target.
- Ordinary least squares estimates coefficients by minimizing squared residuals.
- Gradient descent is one optimization method; it is not the only way to fit a linear model.
- A train/test split and appropriate metrics help estimate generalization.
- Residual analysis, data quality, and domain context are essential to responsible interpretation.

---

<p align="center">
  <strong>Keep learning. Keep experimenting. Build intuition one model at a time. 🚀</strong>
</p>


## 18. Project examples and Adjusted R-squared

This directory contains a set of related exercises. Each script focuses on a different part of the linear-regression learning path.

### Project catalogue

| Script | Learning objective | Dataset / input | Main concepts |
|---|---|---|---|
| `linear_regression.py` | Predict exam scores from study hours | `data/study_hours_scores.csv` | Simple Linear Regression, train/test split, MAE, MSE, RMSE, R², baseline, LOOCV, residuals |
| `linear_regression_student.py` | Predict average student marks from study hours | `data/student_performance_eda_cleaned.csv` | Simple Linear Regression, baseline comparison, LOOCV, prediction and residual plots |
| `gradient_descent.py` | Fit a straight line without scikit-learn | Arrays supplied to `fit_gradient_descent()` | Standardization, gradients, learning rate, iterative optimization, cost history |
| `adjusted_r2_multiple_regression.py` | Compare one-feature and two-feature regression | `data/student_performance_eda_cleaned.csv` | Multiple Linear Regression, R², Adjusted R², feature-count penalty, held-out metrics |

### Adjusted R-squared: why and when?

Ordinary R-squared measures the proportion of target variation explained by a fitted regression model. When predictors are added, ordinary R² cannot decrease on the same training observations, even if the new predictor contributes little useful information.

Adjusted R-squared accounts for the number of predictors relative to the number of observations. It can increase or decrease when a feature is added.

```text
Adjusted R² = 1 - (1 - R²) × (n - 1) / (n - p - 1)
```

Where:

- `R²` is the ordinary coefficient of determination.
- `n` is the number of observations used to calculate R².
- `p` is the number of independent variables (predictors), excluding the intercept.

The calculation requires `n > p + 1`.

### How the new example compares models

The new script fits two models on the same training rows:

**Model A — Simple Linear Regression**

```text
average_marks = intercept + b1 × study_hours
```

**Model B — Multiple Linear Regression**

```text
average_marks = intercept
              + b1 × study_hours
              + b2 × attendance
```

The script reports training R² and training Adjusted R² for both models. It separately reports test-set MAE, RMSE and R².

**Important evaluation rule:** calculate Adjusted R² using the same training observations used to fit the model. Do not calculate it from the three-row test set in this small example. Test-set metrics estimate performance on held-out observations and should remain separate from the in-sample adjusted-fit statistic.

### Why the dataset is deliberately small

The included student dataset has only 10 observations. It is useful for learning the mechanics of the formula, but the results are not a reliable basis for choosing a real-world model. With so few rows, the train/test split and adjusted-fit estimates can vary substantially. Use a larger representative dataset and cross-validation for meaningful model comparison.

### Run the Adjusted R-squared example

From this directory:

```bash
python adjusted_r2_multiple_regression.py
```

The script creates:

```text
outputs/
├── adjusted-r2-model-comparison.png
└── adjusted-r2-predictions.csv
```

### Run all regression tests

```bash
pytest -q
```

The new tests check the Adjusted R² formula, invalid sample-size handling, dataset columns, finite model metrics, and the two-feature model.

### Choosing evaluation metrics

| Metric | Main purpose | Best use in these projects |
|---|---|---|
| MAE | Average absolute prediction error, in target units | Compare prediction errors |
| MSE | Average squared error; larger errors receive more weight | Analyze squared-error cost |
| RMSE | Square root of MSE, in target units | Interpret error magnitude |
| R² | In-sample or held-out explained-variation score | Describe model fit; distinguish train and test |
| Adjusted R² | R² adjusted for predictor count and sample size | Compare training fit of regression models with different numbers of predictors |
| LOOCV MAE | Average absolute validation error across leave-one-out folds | Additional validation on small datasets, with caution |

**Practical recommendation:** for the original one-feature example, MAE, RMSE and held-out R² are sufficient. Adjusted R² becomes more instructive in the multiple-regression comparison, where the number of predictors differs. It does not replace held-out evaluation or cross-validation.

### Updated directory structure

```text
linear-regression/
├── README.md
├── requirements.txt
├── .gitignore
├── linear_regression.py
├── linear_regression_student.py
├── gradient_descent.py
├── adjusted_r2_multiple_regression.py
├── data/
│   ├── study_hours_scores.csv
│   └── student_performance_eda_cleaned.csv
├── assets/
│   ├── formulas/
│   ├── least-squares-residuals.svg
│   ├── linear-regression-fit.png
│   └── residuals.png
├── outputs/                 # generated locally; ignored by Git
└── tests/
    ├── test_linear_regression.py
    ├── test_linear_regression_student.py
    └── test_adjusted_r2_multiple_regression.py
```
