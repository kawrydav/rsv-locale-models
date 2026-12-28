"""Reads settings.toml and puts the forecasts for all places into one hub submission."""
from __future__ import annotations

import tomllib
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .corrections import NewestWeek
from .data import ADMISSIONS, WEEK, Snapshot
from .locales import CODES
from .model import Model
from .scoring import LEVELS

ROOT = Path(__file__).resolve().parents[1]
EASTERN = ZoneInfo("America/New_York")


def load_config(path: Path = ROOT / "settings.toml") -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def deadline_day(config: dict, saturday) -> date:
    """The day forecasts for this reference date are due, at 11 PM Eastern: the Wednesday before, unless the CDC moved it
    (`[deadlines]` in settings.toml)."""
    saturday = pd.Timestamp(saturday).date()
    moved = config.get("deadlines", {}).get(str(saturday))
    if moved is None:
        return saturday - timedelta(days=3)
    return moved if isinstance(moved, date) else date.fromisoformat(moved)


def due(config: dict, saturday) -> datetime:
    d = deadline_day(config, saturday)
    return datetime(d.year, d.month, d.day, 23, tzinfo=EASTERN)


def current_round(config: dict, now: datetime) -> date:
    """The reference date being forecast at `now`: the coming Saturday, or the one just past if its deadline was moved
    later and is still ahead."""
    now = now.astimezone(EASTERN)
    saturday = now.date() + timedelta(days=(5 - now.weekday()) % 7)
    previous = saturday - timedelta(days=7)
    return previous if now < due(config, previous) else saturday


def file_name(config: dict, reference_date) -> str:
    return f"{reference_date}-{config['submission']['team']}-{config['submission']['model']}.csv"


def correction(config: dict) -> NewestWeek | None:
    """How to estimate the final value of the newest week, or None to use the CDC's first number as it is."""
    settings = dict(config.get("correction", {}))
    return NewestWeek(**settings) if settings.pop("newest_week", False) else None


def rows(snap: Snapshot, name: str, q: np.ndarray, horizons) -> pd.DataFrame:
    return pd.concat([pd.DataFrame({
        "reference_date": snap.reference_date.date(), "target": ADMISSIONS, "horizon": h, "location": CODES[name],
        "target_end_date": (snap.reference_date + h * WEEK).date(), "output_type": "quantile", "output_type_id": LEVELS,
        "value": np.round(row)}) for h, row in zip(horizons, q)], ignore_index=True)


def build(config: dict, snap: Snapshot, horizons=(0, 1, 2, 3)) -> pd.DataFrame:
    """Every place's admissions forecast, as the hub's submission table."""
    parts, model = [], Model(**config["model"])
    for name in CODES:
        try:
            parts.append(rows(snap, name, model.forecast(snap, CODES[name], horizons), horizons))
        except ValueError as e:  # one state's data problem must not stop the others
            print(f"WARNING: {name} left out of the submission: {e}")
    if not parts:
        raise ValueError("No place could be forecast")
    table = pd.concat(parts, ignore_index=True)
    check(table)
    return table.astype({"value": "int64"})


def check(t: pd.DataFrame) -> None:
    v = t["value"].to_numpy(dtype=float).reshape(-1, len(LEVELS))
    if not np.isfinite(v).all() or (v < 0).any():
        raise ValueError("Forecast has missing or negative values")
    if (np.diff(v, axis=1) < 0).any():
        raise ValueError("Quantiles are not in increasing order")
