"""Survival data loading and splits for the pTNAS survival adaptation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).resolve().parent / "data" / "gbsg2.csv"


class FeatureEncoder:
    def __init__(self, frame: pd.DataFrame, features: list[str]):
        self.features = features
        self.numeric = [c for c in features if is_numeric_dtype(frame[c])]
        self.categorical = [c for c in features if c not in self.numeric]
        transformers = []
        if self.numeric:
            transformers.append((
                "num",
                Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]),
                self.numeric,
            ))
        if self.categorical:
            transformers.append((
                "cat",
                Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore",
                                                   sparse_output=False))]),
                self.categorical,
            ))
        if not transformers:
            raise ValueError("no usable feature columns")
        self.pipeline = ColumnTransformer(transformers)

    def fit_transform(self, frame: pd.DataFrame) -> np.ndarray:
        return self.pipeline.fit_transform(frame[self.features]).astype(np.float32)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        return self.pipeline.transform(frame[self.features]).astype(np.float32)


@dataclass
class SurvivalData:
    x_train: np.ndarray
    time_train: np.ndarray
    event_train: np.ndarray
    x_val: np.ndarray
    time_val: np.ndarray
    event_val: np.ndarray
    x_test: np.ndarray
    time_test: np.ndarray
    event_test: np.ndarray
    bin_edges: np.ndarray
    grid: np.ndarray
    horizons: np.ndarray
    d_in: int
    seed: int = 42

    @property
    def n_bins(self) -> int:
        return len(self.bin_edges) - 1

    def combined(self):
        return (
            np.vstack([self.x_train, self.x_val]),
            np.concatenate([self.time_train, self.time_val]),
            np.concatenate([self.event_train, self.event_val]),
        )

    def folds(self, n_splits: int = 3):
        x, time, event = self.combined()
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
        for tr, va in splitter.split(x, event):
            yield x[tr], time[tr], event[tr], x[va], time[va], event[va]


def prepare(frame: pd.DataFrame, *, n_bins: int = 15, grid_size: int = 21,
            seed: int = 42, duration: str = "duration", event: str = "event",
            features: list[str] | None = None) -> SurvivalData:
    if duration not in frame or event not in frame:
        raise ValueError(f"columns {duration!r} and {event!r} are required")
    time = pd.to_numeric(frame[duration], errors="raise").to_numpy(float)
    ev = pd.to_numeric(frame[event], errors="raise").to_numpy(float)
    if np.any(~np.isfinite(time) | (time < 0)) or not np.isin(ev, [0, 1]).all():
        raise ValueError("duration must be non-negative and event must be 0/1")
    # Some public datasets (e.g. METABRIC) contain zero durations after rounding.
    time = np.maximum(time, 1e-3)
    if ev.sum() < 10:
        raise ValueError("at least 10 observed events are required")
    if features is None:
        features = [c for c in frame.columns if c not in (duration, event)]
    if not features:
        raise ValueError("no feature columns")
    idx = np.arange(len(frame))
    train, test = train_test_split(idx, test_size=0.2, stratify=ev, random_state=seed)
    train, val = train_test_split(train, test_size=0.2, stratify=ev[train], random_state=seed)
    enc = FeatureEncoder(frame.iloc[train], features)
    x_train = enc.fit_transform(frame.iloc[train])
    x_val = enc.transform(frame.iloc[val])
    x_test = enc.transform(frame.iloc[test])
    if not np.isfinite(x_train).all() or not np.isfinite(x_val).all():
        raise ValueError("features must be finite after preprocessing")

    edges = np.unique(np.quantile(time[train], np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        edges = np.linspace(time[train].min(), time[train].max(), n_bins + 1)
    edges[0] = min(edges[0], time[train].min())
    edges[-1] = max(edges[-1], time[train].max())
    grid = np.linspace(edges[0], edges[-1], grid_size)
    horizons = np.array([grid[grid_size // 4], grid[grid_size // 2],
                         grid[(3 * grid_size) // 4]])
    return SurvivalData(
        x_train, time[train], ev[train].astype(bool),
        x_val, time[val], ev[val].astype(bool),
        x_test, time[test], ev[test].astype(bool),
        edges.astype(float), grid.astype(float), horizons.astype(float),
        int(x_train.shape[1]), seed,
    )


def load_default(**kwargs) -> SurvivalData:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"missing {DATA_PATH}")
    return prepare(pd.read_csv(DATA_PATH), **kwargs)


def from_indices(frame: pd.DataFrame, train, val, test, *, n_bins: int = 15,
                 grid_size: int = 21) -> SurvivalData:
    """Build SurvivalData from explicit row indices (for nested CV)."""
    train = np.asarray(train); val = np.asarray(val); test = np.asarray(test)
    time = pd.to_numeric(frame["duration"], errors="raise").to_numpy(float)
    ev = pd.to_numeric(frame["event"], errors="raise").to_numpy(float)
    time = np.maximum(time, 1e-3)
    if not np.isin(ev, [0, 1]).all():
        raise ValueError("event must be 0/1")
    if ev[train].sum() < 10:
        raise ValueError("not enough events in outer train")
    features = [c for c in frame.columns if c not in ("duration", "event")]
    enc = FeatureEncoder(frame.iloc[train], features)
    x_train = enc.fit_transform(frame.iloc[train])
    x_val = enc.transform(frame.iloc[val])
    x_test = enc.transform(frame.iloc[test])
    edges = np.unique(np.quantile(time[train], np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        edges = np.linspace(time[train].min(), time[train].max(), n_bins + 1)
    edges[0] = min(edges[0], time[train].min())
    edges[-1] = max(edges[-1], time[train].max())
    grid = np.linspace(edges[0], edges[-1], grid_size)
    horizons = np.array([grid[grid_size // 4], grid[grid_size // 2],
                         grid[(3 * grid_size) // 4]])
    return SurvivalData(x_train, time[train], ev[train].astype(bool),
                        x_val, time[val], ev[val].astype(bool),
                        x_test, time[test], ev[test].astype(bool),
                        edges.astype(float), grid.astype(float), horizons.astype(float),
                        int(x_train.shape[1]), 42)
