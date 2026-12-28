"""The forecast: how much will admissions grow from the newest week? Everything is on a log scale.

The average, quantile by quantile, of two models that see the same clues:
  regression: ridge regression that starts from weights learned on all places together and moves away from them only as far as the
              place's own past supports; its range comes from the place's own past misses.
  trees:      LightGBM trees, one set per quantile, trained on all places together.
One model per number of weeks ahead, trained anew every week. The US total is treated as one more place.
"""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import holiday
from .data import Snapshot
from .locales import CODES
from .scoring import LEVELS

SETTINGS = dict(objective="quantile", learning_rate=0.06, num_leaves=15, min_data_in_leaf=60, feature_fraction=0.7,
                bagging_fraction=0.7, bagging_freq=1, lambda_l2=5, seed=1, deterministic=True, force_row_wise=True,
                num_threads=1, verbose=-1)
ROUNDS = 120
CLUES = ["growth", "growth, week before", "level vs the last 4 weeks", "US growth", "US growth, week before",
         "ER growth", "ER growth, week before", "US ER growth", "ER level vs its average", "ER vs admissions",
         "season 1", "season 2", "season 3", "season 4",                                      # the regression stops here
         "typical weekly change", "size", "weeks around Christmas", "weeks around Thanksgiving"]
REGRESSION = 14
NEEDED = [0, 1, 3, 4]   # clues a week must have; the others may be missing (Puerto Rico has no ER data)


def log_share(x):
    return np.log(x + 1e-4)


def clues(admissions: pd.Series, us: pd.Series, er: pd.Series | None, us_er: pd.Series) -> np.ndarray:
    """One row per week, one column per clue. admissions, us: log(1 + admissions); er, us_er: log share of ER visits."""
    weeks, s = admissions.index, admissions
    missing = pd.Series(np.nan, weeks)
    e = missing if er is None else er
    d, n, gap = s.diff(), us.diff(), e - s
    level = s - s.mean() if er is None else e - e.mean()   # ER data go back to 2022, but only weeks with admissions are used here
    year = 2 * np.pi * np.asarray(weeks.day_of_year) / 365.25
    columns = [d, d.shift(), s - s.rolling(4, min_periods=2).mean(), n, n.shift(), e.diff(), e.diff().shift(), us_er.diff(), level, gap - gap.mean(),
               *[f(k * year) for k in (1, 2) for f in (np.sin, np.cos)], d.abs().rolling(20, min_periods=3).mean(), s, *holiday.clues(weeks).T]
    return np.column_stack([np.asarray(c, float) for c in columns])


def weighted_quantiles(x: np.ndarray, w: np.ndarray, levels: np.ndarray) -> np.ndarray:
    o = np.argsort(x)
    return np.interp(levels, (np.cumsum(w[o]) - 0.5 * w[o]) / w.sum(), x[o])


def ridge(X: np.ndarray, y: np.ndarray, w: np.ndarray, penalty: float) -> np.ndarray:
    """The first column (the fixed start) is almost unpenalized."""
    P = np.diag([1e-6] + [penalty] * (X.shape[1] - 1))
    return np.linalg.solve((X * w[:, None]).T @ X + P, (X * w[:, None]).T @ y)


@dataclass
class Model:
    first_week: str
    summer_weight: float = 0.3
    pull: float = 300.0
    min_weeks: int = 15

    def places(self, snap: Snapshot) -> dict:
        """{location: (log admissions, clues)}. Worked out once per deadline, like the training below."""
        if "places" not in snap.cache:
            a, out = snap.admissions[snap.admissions.index >= pd.Timestamp(self.first_week)], {}
            log = lambda location: np.log1p(a[location].clip(lower=0))
            er = lambda location: log_share(snap.er[location]).reindex(a.index)
            for location in CODES.values():
                if location in a:
                    out[location] = log(location), clues(log(location), log("US"), er(location) if location in snap.er else None, er("US"))
            snap.cache["places"] = out
        return snap.cache["places"]

    def train(self, snap: Snapshot, step: int):
        """(each place's past weeks, the shared regression weights, the trees) for `step` weeks ahead."""
        if step not in snap.cache:
            rows = {}
            for location, (s, X) in self.places(snap).items():
                y, x, month = s.to_numpy()[step:] - s.to_numpy()[:-step], X[:-step], s.index.month[:-step]
                ok = np.isfinite(y) & np.isfinite(x[:, NEEDED]).all(axis=1)
                if ok.sum() >= self.min_weeks:
                    rows[location] = x[ok], y[ok], np.where((month >= 9) | (month <= 5), 1.0, self.summer_weight)[ok]
            if not rows:
                raise ValueError("no place has enough past weeks to learn from")
            XX = Xy = 0.0
            for x, y, w in rows.values():   # compare each place with itself
                x = np.nan_to_num(x[:, :REGRESSION])
                x, y = x - np.average(x, axis=0, weights=w), y - np.average(y, weights=w)
                XX, Xy = XX + (x * w[:, None]).T @ x, Xy + (x * w[:, None]).T @ y
            shared = np.r_[0.0, np.linalg.solve(XX + np.eye(REGRESSION), Xy)]
            F, y, w = (np.concatenate([r[i] for r in rows.values()]) for i in range(3))
            data = lgb.Dataset(F, y, weight=w, params=SETTINGS, free_raw_data=False).construct()
            snap.cache[step] = rows, shared, [lgb.train({**SETTINGS, "alpha": float(a)}, data, ROUNDS) for a in LEVELS]
        return snap.cache[step]

    def parts(self, snap: Snapshot, location: str, step: int) -> tuple[np.ndarray, np.ndarray]:
        """The regression's and the trees' quantiles, in weekly admissions."""
        places = self.places(snap)
        if location not in places:
            raise ValueError(f"{location}: no admissions data")
        s, X = places[location]
        now, last = X[-1], s.iloc[-1]
        if not (np.isfinite(last) and np.isfinite(now[NEEDED]).all()):
            raise ValueError(f"{location}: missing data in the latest weeks")
        rows, shared, trees = self.train(snap, step)
        if location not in rows:
            raise ValueError(f"{location}: too few past weeks to learn from")
        x, y, w = rows[location]
        Z, z = np.c_[np.ones(len(y)), np.nan_to_num(x[:, :REGRESSION])], np.r_[1.0, np.nan_to_num(now[:REGRESSION])]
        b = shared + ridge(Z, y - Z @ shared, w, self.pull)
        regression = z @ b + weighted_quantiles(y - Z @ b, w, LEVELS)
        quantiles = np.sort([t.predict(now[None])[0] for t in trees])
        return tuple(np.maximum(np.expm1(last + g), 0) for g in (regression, quantiles))

    def forecast(self, snap: Snapshot, location: str, horizons=(0, 1, 2, 3)) -> np.ndarray:
        return np.array([np.mean(self.parts(snap, location, h + snap.weeks_to_reference), axis=0) for h in horizons])
