"""
Lasso Regression example: L1 regularization.

Lasso can shrink some coefficients exactly to zero, which can act
as a form of feature selection. Scaling is performed inside a Pipeline.
"""

import numpy as np
from sklearn.linear_model import Lasso

from regularization_common import (
    build_pipeline,
    cross_validate_mae,
    evaluate,
    load_data,
    print_report,
    save_diagnostics,
    save_predictions,
    split_data,
)

ALPHA = 0.1
MAX_ITER = 100_000


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    model = build_pipeline(Lasso(alpha=ALPHA, max_iter=MAX_ITER))
    results = evaluate(model, X_train, X_test, y_train, y_test)
    cv_mean, cv_std = cross_validate_mae(
        build_pipeline(Lasso(alpha=ALPHA, max_iter=MAX_ITER)), X, y
    )

    print(f"Lasso alpha (lambda): {ALPHA}")
    print_report("Lasso (L1)", results, cv_mean, cv_std)

    coefficients = results["model"].named_steps["regressor"].coef_
    print("\nCoefficients (after standardization):")
    for feature, coefficient in zip(X.columns, coefficients):
        selected = "SELECTED" if not np.isclose(coefficient, 0.0) else "ZEROED"
        print(f"  {feature:<16}: {coefficient: .6f}  [{selected}]")

    print("\nIntercept:", f"{results['model'].named_steps['regressor'].intercept_:.6f}")
    print("\nA zero coefficient means Lasso removed that feature from this fitted linear equation.")
    save_diagnostics("Lasso", results, y_train, y_test)
    save_predictions("Lasso", X_test, y_test, results)
    print("\nLasso example completed. See the outputs/ directory.")


if __name__ == "__main__":
    main()
