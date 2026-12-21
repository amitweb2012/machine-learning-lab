"""A from-scratch batch gradient-descent implementation for simple regression."""
import numpy as np


def fit_gradient_descent(x, y, learning_rate=0.01, epochs=5_000):
    """Return intercept, slope, and MSE history.

    Features are standardized internally for stable optimization; returned
    coefficients are converted back to the original x scale.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    if x.size != y.size or x.size < 2:
        raise ValueError("x and y must have the same length (at least 2).")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("x and y must contain only finite values.")
    if learning_rate <= 0 or epochs <= 0:
        raise ValueError("learning_rate and epochs must be positive.")
    scale = x.std()
    if scale == 0:
        raise ValueError("x must contain more than one distinct value.")

    mean = x.mean()
    z = (x - mean) / scale
    intercept_z = 0.0
    slope_z = 0.0
    history = []
    n = len(x)

    for _ in range(epochs):
        prediction = intercept_z + slope_z * z
        error = prediction - y
        history.append(float(np.mean(error ** 2)))
        intercept_gradient = (2 / n) * np.sum(error)
        slope_gradient = (2 / n) * np.sum(error * z)
        intercept_z -= learning_rate * intercept_gradient
        slope_z -= learning_rate * slope_gradient

    slope = slope_z / scale
    intercept = intercept_z - slope * mean
    return float(intercept), float(slope), history
