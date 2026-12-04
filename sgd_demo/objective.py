import numpy as np


class Objective:
    """Hold the loss R(w), which is the mean of 0.5 * (x_i.w - y_i)^2, with its exact minimizer w* and minimum F*."""

    def __init__(self, X, y):
        n = len(y)
        self.A = X.T @ X / n
        self.w_star = np.linalg.lstsq(X, y, rcond=None)[0]
        residual = X @ self.w_star - y
        self.f_star = float(residual @ residual / (2 * n))

    def gap(self, W):
        """Return R(w) - F* for each row of W. It is computed exactly as 0.5 * (w - w*)^T A (w - w*)."""
        D = np.atleast_2d(W) - self.w_star
        return 0.5 * np.einsum("ij,jk,ik->i", D, self.A, D)
