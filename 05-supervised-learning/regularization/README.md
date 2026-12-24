# Ridge and Lasso Regression — Regularization

A practical, learner-friendly comparison of **Ridge (L2)** and **Lasso (L1)** regression using Python and scikit-learn.

## Learning objectives

After completing these examples, you should be able to:

- Explain overfitting and why regularization is useful.
- Understand the difference between L1 and L2 penalties.
- Explain the role of the regularization parameter `alpha` (also commonly written as λ).
- Understand why feature scaling matters for regularized regression.
- Train Ridge and Lasso models with a reproducible train/test split.
- Compare training metrics, held-out metrics and cross-validation MAE.
- Interpret coefficient shrinkage and Lasso's zero coefficients.

## Dataset

Both examples use the existing student dataset:

`../linear-regression/data/student_performance_eda_cleaned.csv`

Predictors:

- `study_hours`
- `attendance`

Target: `average_marks`.

**Leakage note:** the source dataset's `average_marks` is calculated from subject marks. This example intentionally does not use `math`, `science`, or `english` as predictors, because those columns are inputs to the target calculation and would leak target information.

The dataset contains only 10 observations. It is suitable for demonstrating the APIs and concepts, not for drawing reliable conclusions about student performance or selecting a production model. Small samples make train/test and cross-validation scores unstable.

## 1. Why regularization?

Ordinary least squares estimates coefficients by minimizing the residual sum of squares (or its scaled equivalent). With many, correlated, or noisy predictors, coefficient values can become large and the model may fit training noise.

Regularization adds a penalty on coefficient size to the objective. The intercept is not penalized by the standard Ridge and Lasso implementations.

## 2. Ridge Regression — L2 penalty

Ridge minimizes the residual sum of squares plus the sum of squared coefficients:

```text
Objective = RSS + alpha × Σ(coefficient_j²)
```

- The penalty discourages large coefficients.
- Coefficients are generally shrunk toward zero.
- Ridge generally does not set coefficients exactly to zero.
- It can be useful when predictors are correlated and many contribute small amounts of signal.

## 3. Lasso Regression — L1 penalty

Lasso minimizes the residual sum of squares plus the sum of absolute coefficient values:

```text
Objective = RSS + alpha × Σ|coefficient_j|
```

- The penalty discourages large coefficients.
- Some coefficients can become exactly zero.
- Zero coefficients can make the fitted model more compact and act as a form of feature selection.
- Which features remain depends on the data, scaling, and alpha.

## 4. Ridge vs Lasso

| Property | Ridge | Lasso |
|---|---|---|
| Penalty | L2: squared coefficients | L1: absolute coefficients |
| Shrinks coefficient magnitude | Yes | Yes |
| Can set coefficients to exactly zero | Usually no | Yes |
| Feature selection | Not usually | Can perform embedded feature selection |
| Correlated predictors | Often shares weight across them | May select one or a subset; selection can be unstable |
| Main scikit-learn estimator | `Ridge` | `Lasso` |

## 5. What does alpha do?

`alpha` controls regularization strength.

| Alpha | Typical effect |
|---|---|
| 0 | No regularization (for Ridge, equivalent to ordinary least squares in the ideal numerical case; use LinearRegression for OLS) |
| Small positive value | Mild coefficient penalty |
| Larger value | Stronger shrinkage |
| Extremely large value | Coefficients can be driven close to zero |

Do not assume that a larger alpha is always better. Tune alpha using cross-validation on a sufficiently large dataset, and evaluate the selected model on held-out data.

## 6. Why StandardScaler is inside a Pipeline

Regularization penalizes coefficient values. If one feature is measured in hours and another on a 0–100 scale, their raw coefficients are not directly comparable and the penalty can affect features unevenly.

The examples therefore use:

```python
Pipeline([
    ("scaler", StandardScaler()),
    ("regressor", Ridge(...)),  # or Lasso(...)
])
```

The scaler is fitted only on the training portion of each fold. This is important: scaling the entire dataset before splitting or cross-validation leaks information from validation/test observations into preprocessing.

The coefficients printed by the scripts are coefficients on the standardized feature scale, not the original units.

## 7. Run locally

From the repository root:

```bash
cd 05-supervised-learning/regularization

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run Ridge:

```bash
python ridge_regression.py
```

Run Lasso:

```bash
python lasso_regression.py
```

Run tests:

```bash
pytest -q
```

## 8. Outputs

Both scripts save their results under `outputs/`:

- `ridge-actual-vs-predicted.png`
- `ridge-residuals.png`
- `ridge-predictions.csv`
- `lasso-actual-vs-predicted.png`
- `lasso-residuals.png`
- `lasso-predictions.csv`

## 9. How to interpret the reports

Each script prints:

- Training MAE, MSE, RMSE and R².
- Held-out test MAE, MSE, RMSE and R².
- K-fold cross-validation MAE (mean and standard deviation).
- Coefficients learned after scaling.

Use the training results to understand fit, but prioritize held-out and cross-validation performance when estimating generalization. With this tiny dataset, those estimates remain noisy.

A lower training error does not automatically mean better generalization. Regularization deliberately accepts some training bias to potentially reduce variance on unseen data.

## 10. Suggested experiments

1. Run Ridge with `alpha=0.01`, `1.0`, and `100.0`. Observe how coefficient magnitudes change.
2. Run Lasso with `alpha=0.001`, `0.1`, and `10.0`. Observe when coefficients become zero.
3. Compare Ridge and Lasso with the same data split.
4. Change the random seed and observe the variability of scores.
5. Use a larger dataset and tune alpha with `GridSearchCV` or `RidgeCV` / `LassoCV`.
6. Compare the regularized models with ordinary Linear Regression.

## Project structure

```text
regularization/
├── README.md
├── requirements.txt
├── regularization_common.py
├── ridge_regression.py
├── lasso_regression.py
├── outputs/                 # generated locally; ignored by Git
└── tests/
    └── test_regularization.py
```

## Key takeaway

**Ridge reduces coefficient magnitudes. Lasso can reduce coefficient magnitudes and set some to zero.** Both require thoughtful alpha selection, appropriate feature scaling, and honest validation.
