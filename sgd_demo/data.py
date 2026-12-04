from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

DATA = Path(__file__).resolve().parent.parent / "data"
TRAIN_MONTHS = ("2024-01", "2024-02", "2024-03")
TEST_MONTH = "2024-04"
COLUMNS = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "trip_distance", "RatecodeID", "fare_amount"]

# The 2024 meter charges $3.00 plus $0.70 per 1/5 mile when moving or per minute when slow or stopped
BASE, PER_MILE, PER_MINUTE, SLACK = 3.0, 3.5, 0.7, 1.0


@dataclass
class Trips:
    distance: np.ndarray  # miles
    duration: np.ndarray  # minutes
    fare: np.ndarray      # dollars
    raw_count: int

    def __len__(self):
        return len(self.fare)


def _clean_month(month):
    table = pq.read_table(DATA / f"yellow_tripdata_{month}.parquet", columns=COLUMNS)
    pickup = table["tpep_pickup_datetime"].to_numpy()
    dropoff = table["tpep_dropoff_datetime"].to_numpy()
    distance = table["trip_distance"].to_numpy()
    rate = table["RatecodeID"].to_numpy(zero_copy_only=False)
    fare = table["fare_amount"].to_numpy()
    duration = (dropoff - pickup) / np.timedelta64(1, "m")
    speed = 60 * distance / np.maximum(duration, 1e-9)
    meter_max = BASE + PER_MILE * distance + PER_MINUTE * duration
    meter_min = BASE + np.minimum(PER_MILE * distance, PER_MINUTE * duration)
    keep = (
        (rate == 1)                                          # standard metered fare
        & (pickup.astype("datetime64[M]") == np.datetime64(month))
        & (fare >= 3) & (fare <= 200)
        & (distance >= 0.1) & (distance <= 50)
        & (duration >= 1) & (duration <= 120)
        & (speed >= 1) & (speed <= 70)
        & (fare >= meter_min - SLACK) & (fare <= meter_max + SLACK)  # the meter could produce this fare
    )
    return distance[keep], duration[keep], fare[keep], len(fare)


def load_month(month):
    """Load one cleaned month and cache it as data/trips_<month>.npz."""
    cache = DATA / f"trips_{month}.npz"
    if not cache.exists():
        distance, duration, fare, raw = _clean_month(month)
        np.savez(cache, distance=distance, duration=duration, fare=fare, raw=raw)
    z = np.load(cache)
    return Trips(z["distance"], z["duration"], z["fare"], int(z["raw"]))


def load_trips(months):
    parts = [load_month(m) for m in months]
    return Trips(
        np.concatenate([p.distance for p in parts]),
        np.concatenate([p.duration for p in parts]),
        np.concatenate([p.fare for p in parts]),
        sum(p.raw_count for p in parts),
    )


@dataclass
class Scaler:
    """Standardizes features and adds an intercept column of ones."""
    names: tuple
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, trips, names):
        raw = np.column_stack([getattr(trips, n) for n in names])
        return cls(tuple(names), raw.mean(axis=0), raw.std(axis=0))

    def design(self, trips):
        raw = np.column_stack([getattr(trips, n) for n in self.names])
        return np.ascontiguousarray(np.column_stack([np.ones(len(raw)), (raw - self.mean) / self.std]))


@dataclass
class FareData:
    train: Trips
    test: Trips
    scaler: Scaler
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


def load_fares(features=("distance", "duration")):
    """Train on January to March 2024 and test on April 2024. Features are standardized with the training data."""
    train, test = load_trips(TRAIN_MONTHS), load_month(TEST_MONTH)
    scaler = Scaler.fit(train, features)
    return FareData(train, test, scaler, scaler.design(train), train.fare.copy(),
                    scaler.design(test), test.fare.copy())


def distance_only(trips):
    """Return the unscaled matrix [1, miles] and the fares for the model fare = b + w * miles."""
    return np.ascontiguousarray(np.column_stack([np.ones(len(trips)), trips.distance])), trips.fare.copy()
