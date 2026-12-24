"""
Ridge Regression example: L2 regularization.

Ridge shrinks coefficients toward zero but usually does not make them
exactly zero. Scaling is performed inside a Pipeline.
"""

import numpy as np
from sklearn.linear_model import Ridge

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

ALPHA = 1.0


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    model = build_pipeline(Ridge(alpha=ALPHA))
    results = evaluate(model, X_train, X_test, y_train, y_test)
    cv_mean, cv_std = cross_validate_mae(build_pipeline(Ridge(alpha=ALPHA)), X, y)

    print(f"Ridge alpha (lambda): {ALPHA}")
    print_report("Ridge (L2)", results, cv_mean, cv_std)

    coefficients = results["model"].named_steps["regressor"].coef_
    print("\nCoefficients (after standardization):")
    for feature, coefficient in zip(X.columns, coefficients):
        print(f"  {feature:<16}: {coefficient:.6f}")

    print("\nIntercept:", f"{results['model'].named_steps['regressor'].intercept_:.6f}")
    save_diagnostics("Ridge", results, y_train, y_test)
    save_predictions("Ridge", X_test, y_test, results)
    print("\nRidge example completed. See the outputs/ directory.")


if __name__ == "__main__":
    main()
