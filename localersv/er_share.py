"""Forecasts of the share of ER visits that are for this virus (the hub's optional second target).

Works like the admissions forecast, on the ER shares alone (since October 2022): the average, quantile by quantile, of a ridge regression that
starts from weights learned on all places and of LightGBM quantile trees, both predicting the growth of log(share + 0.0001) from the newest week.
The newest shares are first raised to their expected final values (er_revisions.py). Lab positivity, wastewater, admissions and the other
viruses' ER visits were tried as further inputs in December 2026 and did not reliably help with the numbers as known at the deadline.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import holiday
from .data import Snapshot
from .locales import CODES
from .model import ridge, weighted_quantiles
from .scoring import LEVELS

TINY = 1e-4      # added before taking logs, so that shares near zero do not swing wildly
TREES = dict(objective="quantile", learning_rate=0.06, num_leaves=15, min_data_in_leaf=60, feature_fraction=0.7,
             bagging_fraction=0.7, bagging_freq=1, lambda_l2=5, seed=1, deterministic=True, force_row_wise=True,
             num_threads=1, verbose=-1)
ROUNDS = 120
NEEDED = 5       # the first five clues must be known


@dataclass
class ErShare:
    seasonal: bool = True          # season waves as clues, and the level against all known weeks (otherwise against the past 52)
    summer_weight: float = 1.0     # June to August weeks count this much in training
    pull: float = 300.0            # how strongly a place's regression is held to the weights learned on all places
    first_week: str = "2022-10-01"
    min_weeks: int = 15
    widen: list = field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0])   # stretch the ranges around the middle by this much, for horizons 0 to 3

    def clues(self, s: pd.Series, us: pd.Series) -> tuple[np.ndarray, int]:
        """One row per week, one column per clue, and how many of them the regression sees. s, us: log shares."""
        d, n, year = s.diff(), us.diff(), 2 * np.pi * np.asarray(s.index.day_of_year) / 365.25
        level = lambda x: x - (x.mean() if self.seasonal else x.rolling(52, min_periods=10).mean())
        columns = [d, d.shift(), s - s.rolling(4, min_periods=2).mean(), n, n.shift(), level(s), level(us)]
        if self.seasonal:
            columns += [f(k * year) for k in (1, 2) for f in (np.sin, np.cos)]
        extra = [d.abs().rolling(20, min_periods=3).mean(), s, *holiday.clues(s.index).T]   # only for the trees
        return np.column_stack([np.asarray(c, float) for c in columns + extra]), len(columns)

    def forecast(self, snap: Snapshot, horizons=(0, 1, 2, 3)) -> dict[str, np.ndarray]:
        """{location: (horizons, 23 quantiles) of the share}, for every place whose newest share is known."""
        table = snap.er.loc[self.first_week:]
        to_reference = (snap.reference_date - table.index[-1]).days // 7
        us, places = np.log(table["US"] + TINY), {}
        for location in CODES.values():
            if location in table:
                s = np.log(table[location] + TINY)
                X, seen = self.clues(s, us)
                places[location] = s, X
        out = {}
        for h in horizons:
            for location, q in self.step(places, seen, h + to_reference).items():
                middle = q[len(LEVELS) // 2]
                out.setdefault(location, []).append(np.clip(np.exp(middle + self.widen[h] * (q - middle)) - TINY, 0, 1))
        return {k: np.array(v) for k, v in out.items()}

    def step(self, places: dict, seen: int, step: int) -> dict[str, np.ndarray]:
        """{location: quantiles of the log share} `step` weeks after the newest week."""
        rows, now = {}, {}
        for location, (s, X) in places.items():
            y, x, month = s.to_numpy()[step:] - s.to_numpy()[:-step], X[:-step], s.index.month[:-step]
            ok = np.isfinite(y) & np.isfinite(x[:, :NEEDED]).all(axis=1)
            if ok.sum() < self.min_weeks:
                continue
            rows[location] = x[ok], y[ok], np.where((month >= 9) | (month <= 5), 1.0, self.summer_weight)[ok]
            if np.isfinite(s.iloc[-1]) and np.isfinite(X[-1, :NEEDED]).all():
                now[location] = X[-1], s.iloc[-1]
        if not now:
            raise ValueError("no place has ER visit data for the newest week")
        F, y, w = (np.concatenate([r[i] for r in rows.values()]) for i in range(3))
        data = lgb.Dataset(F, y, weight=w, params=TREES, free_raw_data=False).construct()
        newest = np.array([x for x, _ in now.values()])
        trees = np.sort(np.column_stack([lgb.train({**TREES, "alpha": float(a)}, data, ROUNDS).predict(newest) for a in LEVELS]), axis=1)
        XX = Xy = 0.0
        for x, y, w in rows.values():   # compare each place with itself
            x = np.nan_to_num(x[:, :seen])
            x, y = x - np.average(x, axis=0, weights=w), y - np.average(y, weights=w)
            XX, Xy = XX + (x * w[:, None]).T @ x, Xy + (x * w[:, None]).T @ y
        shared = np.r_[0.0, np.linalg.solve(XX + np.diag(100 * (np.nanstd(F[:, :seen], axis=0) + 1e-9) ** 2), Xy)]
        out = {}
        for (location, (x_now, last)), by_trees in zip(now.items(), trees):
            x, y, w = rows[location]
            Z, z = np.c_[np.ones(len(y)), np.nan_to_num(x[:, :seen])], np.r_[1.0, np.nan_to_num(x_now[:seen])]
            b = shared + ridge(Z, y - Z @ shared, w, self.pull)
            regression = z @ b + weighted_quantiles(y - Z @ b, w, LEVELS)
            share = lambda q: np.maximum(np.exp(last + q) - TINY, 0)
            out[location] = np.log((share(regression) + share(by_trees)) / 2 + TINY)
        return out
