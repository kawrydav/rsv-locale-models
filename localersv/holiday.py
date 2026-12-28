"""Holiday clues: how far a week is from Thanksgiving and from Christmas, and nothing (0) outside those weeks, so that they cannot act as a season.
The weeks before a holiday count too, because forecasts reach up to four weeks past the latest data."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _week_of(day: pd.Timestamp) -> pd.Timestamp:
    return day + pd.Timedelta(days=(5 - day.weekday()) % 7)   # the Saturday that ends the day's week


def christmas(year: int) -> pd.Timestamp:
    return _week_of(pd.Timestamp(year, 12, 25))


def thanksgiving(year: int) -> pd.Timestamp:
    first = pd.Timestamp(year, 11, 1)
    return _week_of(first + pd.Timedelta(days=(3 - first.weekday()) % 7 + 21))   # the fourth Thursday of November


def _window(weeks, holiday, before: int, after: int) -> np.ndarray:
    """1, 2, 3, ... from `before` weeks before the holiday's week to `after` weeks after it, 0 elsewhere."""
    k = np.array([min(((w - holiday(w.year + i)).days // 7 for i in (-1, 0, 1)), key=abs) for w in pd.DatetimeIndex(weeks)])
    return np.where((k >= -before) & (k <= after), k + before + 1, 0).astype(float)


def clues(weeks) -> np.ndarray:
    return np.c_[_window(weeks, christmas, 4, 3), _window(weeks, thanksgiving, 4, 1)]
