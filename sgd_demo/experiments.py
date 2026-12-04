import time
from dataclasses import dataclass

import numpy as np

from .algorithms import gd, sgd
from .data import FareData, distance_only
from .objective import Objective

SGD_LR0, SGD_TAU = 0.05, 3e4
GD_LR = 1.0
TARGET = 0.01          # within 1% of the optimal loss F*
MEDIAN_STEPS = 50_000  # SGD reaches the target when the median of its last 50,000 steps is within it


def warm_up():
    """Compile the Numba functions once so later timings measure only the algorithms."""
    X, y = np.ones((4, 2)), np.ones(4)
    sgd(X, y, 0.1, 1.0, 2, 1, 0)
    gd(X, y, 0.1, 1)


def timed(fn, *args):
    start = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - start


@dataclass
class BowlResult:
    objective: Objective
    n: int
    sgd_path: np.ndarray
    sgd_save_every: int
    gd_path: np.ndarray


def bowl(data: FareData, sgd_steps=200_000, save_every=50, sgd_lr0=0.0005, sgd_tau=2e4, gd_lr=0.06, gd_steps=200):
    """Test case 1 fits fare = b + w * miles in dollars and miles."""
    X, y = distance_only(data.train)
    objective = Objective(X, y)
    sgd_path = sgd(X, y, sgd_lr0, sgd_tau, sgd_steps, save_every, 0)
    gd_path = gd(X, y, gd_lr, gd_steps)
    return BowlResult(objective, len(y), sgd_path, save_every, gd_path)


@dataclass
class TradeoffResult:
    objective: Objective
    n: int
    sgd_passes: np.ndarray
    sgd_gap: np.ndarray
    sgd_w: np.ndarray
    gd_passes: np.ndarray
    gd_gap: np.ndarray
    gd_w: np.ndarray
    sgd_passes_to_target: float
    gd_passes_to_target: int


def tradeoff(data: FareData, sgd_passes=3, gd_steps=40, save_every=1_000):
    """Test case 2 fits fare = b + w1 * distance + w2 * duration and records the error as training goes on."""
    X, y = data.X_train, data.y_train
    n = len(y)
    objective = Objective(X, y)
    sgd_path = sgd(X, y, SGD_LR0, SGD_TAU, sgd_passes * n, save_every, 0)
    gd_path = gd(X, y, GD_LR, gd_steps)
    sgd_gap = objective.gap(sgd_path) / objective.f_star
    gd_gap = objective.gap(gd_path) / objective.f_star
    sgd_passes = np.arange(len(sgd_path)) * save_every / n
    return TradeoffResult(
        objective, n,
        sgd_passes, sgd_gap, sgd_path[-1],
        np.arange(len(gd_path), dtype=float), gd_gap, gd_path[-1],
        float(sgd_passes[settled(sgd_gap, TARGET, MEDIAN_STEPS // save_every)]), first_hit(gd_gap, TARGET),
    )


def first_hit(gaps, target):
    hits = np.flatnonzero(gaps <= target)
    return int(hits[0]) if len(hits) else None


def settled(gaps, target, window):
    """Return the first snapshot at which the median of the previous `window` snapshots is within target."""
    medians = np.median(np.lib.stride_tricks.sliding_window_view(gaps, window), axis=1)
    hits = np.flatnonzero(medians <= target)
    return int(hits[0]) + window - 1 if len(hits) else None


def scaling(data: FareData, sizes=(10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000, None), seeds=5,
            sgd_max_steps=3_000_000, gd_max_steps=60, save_every=1_000):
    """Measure the time each algorithm needs to get within 1% of F* on growing subsets of the training data.

    SGD reaches the target when the median of its last 50,000 steps is within it. GD reaches it at its first step within it.
    """
    order = np.random.default_rng(0).permutation(len(data.y_train))
    rows = []
    for size in sizes:
        if size is None:
            X, y = data.X_train, data.y_train
        else:
            X, y = np.ascontiguousarray(data.X_train[order[:size]]), data.y_train[order[:size]]
        objective = Objective(X, y)
        target = TARGET * objective.f_star

        sgd_steps, sgd_seconds = [], []
        for seed in range(seeds):
            path = sgd(X, y, SGD_LR0, SGD_TAU, sgd_max_steps, save_every, seed)
            s = settled(objective.gap(path), target, MEDIAN_STEPS // save_every)
            if s is None:
                raise RuntimeError(f"SGD did not reach the target within {sgd_max_steps:,} steps on {len(y):,} trips")
            k = s * save_every
            sgd_steps.append(k)
            sgd_seconds.append(timed(sgd, X, y, SGD_LR0, SGD_TAU, k, k, seed)[1])

        k_gd = first_hit(objective.gap(gd(X, y, GD_LR, gd_max_steps)), target)
        gd_seconds = np.median([timed(gd, X, y, GD_LR, k_gd)[1] for _ in range(3)])

        rows.append(dict(n=len(y), sgd_steps=int(np.median(sgd_steps)), sgd_seconds=float(np.median(sgd_seconds)),
                         gd_steps=k_gd, gd_seconds=float(gd_seconds)))
    return rows


@dataclass
class FareResult:
    predicted: np.ndarray
    actual: np.ndarray
    mae: float
    baseline_mae: float


def fares(data: FareData, w):
    """Predict April 2024 fares in dollars from the weights w."""
    predicted = data.X_test @ w
    return FareResult(
        predicted, data.y_test,
        float(np.mean(np.abs(predicted - data.y_test))),
        float(np.mean(np.abs(data.y_train.mean() - data.y_test))),
    )
