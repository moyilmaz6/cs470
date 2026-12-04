import numpy as np

from sgd_demo.algorithms import error, gd, sgd
from sgd_demo.objective import Objective


def problem(n=2_000, seed=0):
    rng = np.random.default_rng(seed)
    X = np.column_stack([np.ones(n), rng.normal(size=(n, 2))])
    y = X @ np.array([3.0, -2.0, 0.5]) + 0.1 * rng.normal(size=n)
    return X, y


def test_gradient_matches_finite_difference():
    # Both algorithms step along error * x_i. This checks that it is the gradient of the loss for example i.
    X, y = problem()
    w, i, h = np.array([0.3, -0.7, 1.1]), 5, 1e-6
    f = lambda v: 0.5 * (X[i] @ v - y[i]) ** 2
    numeric = np.array([(f(w + h * e) - f(w - h * e)) / (2 * h) for e in np.eye(3)])
    np.testing.assert_allclose(error(w, X, y, i) * X[i], numeric, rtol=1e-6)


def test_sgd_and_gd_reach_the_exact_minimum():
    # On a convex problem both algorithms must end near the least-squares solution w*.
    X, y = problem()
    objective = Objective(X, y)
    w_sgd = sgd(X, y, 0.05, 2_000.0, 200_000, 200_000, 0)[-1]
    w_gd = gd(X, y, 0.5, 200)[-1]
    np.testing.assert_allclose(w_gd, objective.w_star, atol=1e-8)
    np.testing.assert_allclose(w_sgd, objective.w_star, atol=0.02)
