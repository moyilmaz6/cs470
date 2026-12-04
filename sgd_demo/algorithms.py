import numpy as np
from numba import njit


@njit(cache=True)
def error(w, X, y, i):
    """Return the prediction error x_i.w - y_i for example i. The gradient of 0.5 * (x_i.w - y_i)^2 is this error times x_i."""
    e = -y[i]
    for j in range(w.shape[0]):
        e += X[i, j] * w[j]
    return e


@njit(cache=True)
def sgd(X, y, lr0, tau, steps, save_every, seed):
    """Run SGD. Each step uses one random example and the step size alpha_k = lr0 / (1 + k / tau)."""
    np.random.seed(seed)
    n, d = X.shape
    w = np.zeros(d)
    path = np.empty((steps // save_every + 1, d))
    path[0] = w
    for k in range(steps):
        i = np.random.randint(0, n)                # pick one random example
        e = error(w, X, y, i)
        alpha = lr0 / (1.0 + k / tau)
        for j in range(d):
            w[j] -= alpha * e * X[i, j]            # w = w - alpha_k * grad f_i(w)
        if (k + 1) % save_every == 0:
            path[(k + 1) // save_every] = w
    return path


@njit(cache=True)
def gd(X, y, lr, steps):
    """Run full-batch gradient descent. Each step uses all n examples."""
    n, d = X.shape
    w = np.zeros(d)
    path = np.empty((steps + 1, d))
    path[0] = w
    for k in range(steps):
        g = np.zeros(d)
        for i in range(n):                         # use every example in every step
            e = error(w, X, y, i)
            for j in range(d):
                g[j] += e * X[i, j]
        for j in range(d):
            w[j] -= lr * g[j] / n                  # w = w - lr * grad R(w)
        path[k + 1] = w
    return path
