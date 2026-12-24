# Supervised Learning

Algorithms for prediction using labeled data.

## Regression

| Topic | Project | Concepts |
|---|---|---|
| Linear Regression | [Linear Regression](linear-regression/README.md) | Ordinary least squares, simple and multiple regression, gradient descent, residuals, MAE/MSE/RMSE/R², Adjusted R² |
| Ridge Regression | [Ridge and Lasso Regularization](regularization/README.md#2-ridge-regression--l2-penalty) | L2 regularization, coefficient shrinkage, alpha |
| Lasso Regression | [Ridge and Lasso Regularization](regularization/README.md#3-lasso-regression--l1-penalty) | L1 regularization, coefficient shrinkage, zero coefficients, feature selection |

### Recommended learning order

1. Start with ordinary Linear Regression to understand the baseline model and least-squares objective.
2. Learn Ridge to understand how an L2 penalty shrinks coefficient magnitudes.
3. Learn Lasso to understand how an L1 penalty can set coefficients to zero.

### Run the regularization examples

See the [Ridge and Lasso project README](regularization/README.md) for setup, dataset details, scripts, tests, output charts, and experiments.

## Classification

- Logistic Regression
- KNN
- Naive Bayes
- Decision Trees
- Random Forest
- SVM
