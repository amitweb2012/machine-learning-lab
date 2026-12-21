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
8. [Build the model with Python](#8-build-the-model-with-python)
9. [Evaluate the model](#9-evaluate-the-model)
10. [Residual analysis and assumptions](#10-residual-analysis-and-assumptions)
11. [Simple vs. multiple linear regression](#11-simple-vs-multiple-linear-regression)
12. [Common mistakes](#12-common-mistakes)
13. [Practice exercises](#13-practice-exercises)
14. [Run locally](#14-run-locally)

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

For one input feature, the model is:

$

\boxed{\hat{y} = \beta_0 + \beta_1 x}

$

| Symbol | Meaning |
|---|---|
| $x$ | Input feature (for example, study hours) |
| $y$ | Actual target value |
| $\hat{y}$ | Predicted target value |
| $\beta_0$ | Intercept: predicted value when $x=0$ |
| $\beta_1$ | Slope: expected change in prediction for a one-unit increase in $x$ |

### A small numerical example

Suppose a fitted model is:

$

\hat{y} = 42 + 5.2x

$

For a student who studies for 6 hours:

$

\hat{y} = 42 + 5.2(6) = 73.2

$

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

For every observation, the model produces a prediction. The vertical difference between the actual value and predicted value is called a **residual**:

$

e_i = y_i - \hat{y}_i

$

The least-squares method chooses the intercept and slope that minimize the sum of squared residuals:

$

\boxed{SSE = \sum_{i=1}^{n}(y_i - \hat{y}_i)^2}

$

Squaring makes negative and positive errors contribute positively and penalizes larger errors more strongly.

![Best-fit line showing observed points, predictions, and vertical residuals](assets/least-squares-residuals.svg)

*Each vertical dashed segment is a residual: actual value minus the line's predicted value. Least squares chooses the line that minimizes the sum of squared residuals.*

For simple linear regression with an intercept, the ordinary least-squares estimates can be written as:

$

\beta_1 = \frac{\sum_i(x_i-\bar{x})(y_i-\bar{y})}{\sum_i(x_i-\bar{x})^2}

$

$

\beta_0 = \bar{y} - \beta_1\bar{x}

$

Here, $\bar{x}$ and $\bar{y}$ are the sample means.

## 6. Cost function: mean squared error

A common objective is **Mean Squared Error (MSE)**:

$

\boxed{MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}

$

For the model $\hat{y}=\beta_0+\beta_1x$:

$

J(\beta_0,\beta_1)=\frac{1}{n}\sum_{i=1}^{n}
\left(y_i-(\beta_0+\beta_1x_i)\right)^2

$

The training process seeks coefficient values that make this cost small.

**Why square the errors?** Squaring gives a smooth, differentiable objective, prevents positive and negative errors from cancelling, and gives greater weight to large errors. A limitation is that outliers can have a strong influence.

## 7. Gradient descent

Gradient descent is an iterative optimization method. It starts with initial coefficient values and repeatedly moves them in the direction that decreases the cost.

For MSE with one feature:

$

\frac{\partial J}{\partial \beta_0}
= -\frac{2}{n}\sum_i(y_i-\hat{y}_i)

$

$

\frac{\partial J}{\partial \beta_1}
= -\frac{2}{n}\sum_i x_i(y_i-\hat{y}_i)

$

Update both coefficients:

$

\beta_0 \leftarrow \beta_0 - \alpha\frac{\partial J}{\partial\beta_0}
\qquad
\beta_1 \leftarrow \beta_1 - \alpha\frac{\partial J}{\partial\beta_1}

$

$\alpha$ is the **learning rate**.

- Too small: learning can be very slow.
- Too large: updates can overshoot or diverge.
- A sensible value: cost generally decreases and eventually stabilizes.

The runnable script includes a from-scratch gradient-descent implementation so you can compare it with scikit-learn's fitted model.

## 8. Build the model with Python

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

## 9. Evaluate the model

Do not rely on a plot or a single metric. Use multiple metrics and inspect the errors.

| Metric | Formula / interpretation | Better value |
|---|---|---|
| MAE | Mean absolute prediction error | Lower |
| MSE | Mean squared prediction error | Lower |
| RMSE | Square root of MSE; same unit as target | Lower |
| R² | Relative fit compared with predicting the target mean | Usually closer to 1, but context matters |

$

MAE=\frac{1}{n}\sum_i|y_i-\hat y_i|

$

$

RMSE=\sqrt{\frac{1}{n}\sum_i(y_i-\hat y_i)^2}

$

$

R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}
{\sum_i(y_i-\bar y)^2}

$

**Important:** R² can be negative on test data when the model performs worse than the baseline that predicts the training-target mean. A high R² does not prove causality, fairness, or that the model will generalize to every population.

## 10. Residual analysis and assumptions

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

## 11. Simple vs. multiple linear regression

**Simple linear regression** uses one feature:

$

\hat y=\beta_0+\beta_1x_1

$

**Multiple linear regression** uses two or more features:

$

\hat y=\beta_0+\beta_1x_1+\beta_2x_2+\cdots+\beta_px_p

$

Example house-price features could include floor area, number of bedrooms, and building age. Coefficients describe the model's conditional linear relationship while holding other included features fixed; they should not automatically be interpreted causally.

## 12. Common mistakes

- **Data leakage:** fitting preprocessing or selecting features using test data.
- **Evaluating only on training data:** training performance does not estimate performance on unseen data.
- **Extrapolating far beyond observed inputs:** a straight line may not remain plausible outside the data range.
- **Ignoring outliers:** squared-error objectives are sensitive to extreme observations.
- **Confusing correlation with causation:** a predictive relationship does not establish cause.
- **Using R² alone:** always inspect error size, residuals, and the use-case baseline.
- **Assuming every relationship is linear:** use residuals and domain knowledge to check this.

## 13. Practice exercises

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

## 14. Run locally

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
