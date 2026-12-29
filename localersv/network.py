"""A small neural network that learns from this virus and, first, from the other respiratory viruses too. Mixed into the forecasts in submission.py.

It sees the same clues as the trees plus the last seven weeks in more detail (own series, the other measure, the US total), and predicts all 23
quantiles of the growth for the four horizons at once, trained on the weighted interval score of the log values. First it learns from all viruses
together, then from this one alone. The average of several networks that differ only in their random start.

The other viruses: the newest release from the CDC's other forecast hubs (downloaded by `update`), and, for admissions, flu-history.csv: the share of
doctor visits for flu-like illness times the share of flu tests that are positive, by state, 2010-2023 (CDC FluView, public domain).

Needs PyTorch. Without it, or without the other viruses' data, it raises Unavailable, and the forecast is made without it.
"""
from __future__ import annotations

import io
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from .data import VIRUS, Snapshot
from .locales import CODES
from .scoring import LEVELS

HUBS = {"flu": "cdcepi/FluSight", "covid": "CDCgov/covid19", "rsv": "CDCgov/rsv"}
URL = "https://raw.githubusercontent.com/{}-forecast-hub/main/target-data/time-series.parquet"
FILE = "other-viruses.parquet"
FLU = Path(__file__).resolve().parents[1] / "flu-history.csv"
RSV_FROM, ER_FROM = "2024-11-09", "2022-10-01"   # before, few hospitals reported RSV; first ER shares
SUMMER = {"covid": 1.0, "rsv": 0.3, "flu": 0.1}  # how much June to August weeks count in training
BACK, HORIZONS, LIMIT, TINY = 7, 4, 5.0, 1e-4
LEAST = 500   # past weeks of all places together needed to train
WEEK = np.timedelta64(7, "D")
PLACES = list(CODES.values())


class Unavailable(ValueError):
    """The network cannot be used now."""


def update(folder: Path, tries: int = 4) -> None:
    out = []
    for virus in HUBS:
        if virus == VIRUS:
            continue
        for i in range(tries):
            try:
                with urllib.request.urlopen(URL.format(HUBS[virus]), timeout=60) as r:
                    out.append(newest(pd.read_parquet(io.BytesIO(r.read())), virus))
                break
            except OSError:
                if i == tries - 1:
                    raise
                time.sleep(2 ** i)
    pd.concat(out).to_parquet(folder / FILE, index=False)


def newest(table: pd.DataFrame, virus: str) -> pd.DataFrame:
    """The newest release of a hub's admissions ("adm") and ER shares ("er") in one long table."""
    out = []
    for kind, target in (("adm", f"wk inc {virus} hosp"), ("er", f"wk inc {virus} prop ed visits")):
        t = table[table["target"] == target]
        t = t[pd.to_datetime(t["as_of"]) == pd.to_datetime(t["as_of"]).max()]
        if t.empty:
            raise ValueError(f"no {target} in the {virus} hub's data")
        out.append(pd.DataFrame({"virus": virus, "kind": kind, "week": pd.to_datetime(t["target_end_date"]).to_numpy(),
                                 "location": t["location"].to_numpy(), "value": t["observation"].to_numpy(float)}))
    return pd.concat(out)


def load(folder: Path) -> dict | None:
    """{(virus, kind): weeks x places}, or None if the download is missing."""
    if not (folder / FILE).exists():
        return None
    t = pd.read_parquet(folder / FILE)
    out = {k: g.pivot_table(index="week", columns="location", values="value").asfreq("7D") for k, g in t.groupby(["virus", "kind"])}
    return out | {("flu", "history"): pd.read_csv(FLU, index_col="week", parse_dates=True).asfreq("7D")}


def pair(kind: str, admissions: pd.DataFrame, er: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(the series to forecast, the other measure), on the log scale."""
    a, e = np.log1p(admissions), np.log(er + TINY)
    return (a, e.reindex(a.index)) if kind == "adm" else (e, a.reindex(e.index))


def lags(a: np.ndarray) -> np.ndarray:
    return np.stack([np.r_[np.full(k, np.nan), a[:-k]] - a for k in range(1, BACK + 1)], axis=1)


def level(a: np.ndarray, weeks) -> np.ndarray:
    """COVID has fallen from year to year, so its level is compared with the past 52 weeks; otherwise with all known weeks."""
    s = pd.Series(a, weeks)
    return (s - (s.rolling(52, min_periods=10).mean() if VIRUS == "covid" else s.mean())).to_numpy()


def history(own: np.ndarray, other: np.ndarray, us: np.ndarray, weeks) -> np.ndarray:
    """The inputs that every virus has, one row per week: 7 own lags, own value, 7 lags of the other measure, 7 US lags, US level,
    own level, whether the other measure is known, season."""
    o, day = lags(other), np.asarray(weeks.day_of_year) * 2 * np.pi / 365.25
    return np.c_[lags(own), own, o, lags(us), level(us, weeks), level(own, weeks), np.isfinite(o).all(axis=1),
                 np.stack([f(k * day) for k in (1, 2) for f in (np.sin, np.cos)], axis=1)]


def ahead(a: np.ndarray, steps) -> np.ndarray:
    return np.stack([np.r_[a[k:], np.full(k, np.nan)] - a for k in steps], axis=1)


def weights(weeks, summer: float) -> np.ndarray:
    return np.where((weeks.month >= 9) | (weeks.month <= 5), 1.0, summer)


def lessons(other: dict, kind: str) -> dict[str, np.ndarray]:
    """Past weeks of the other viruses. y: growth over the next 1 to 7 weeks."""
    sources = []
    for virus in HUBS:
        if virus != VIRUS:
            a = other[virus, "adm"].loc[RSV_FROM:] if virus == "rsv" else other[virus, "adm"]
            sources.append((virus, *pair(kind, a, other[virus, "er"].loc[ER_FROM:])))
    if kind == "adm":
        old = other["flu", "history"]
        old = old * 300 / old.quantile(0.95)   # to the size of a typical state's admissions
        sources.append(("old flu", np.log1p(old.assign(US=old.mean(axis=1))), None))
    parts = []
    for i, (virus, A, E) in enumerate(sources):
        for place in A.columns.drop("US"):
            if A[place].notna().sum() < 40:
                continue
            a = A[place].to_numpy(float)
            e = E[place].to_numpy(float) if E is not None and place in E else np.full(len(a), np.nan)
            X, y = history(a, e, A["US"].to_numpy(float), A.index), ahead(a, range(1, BACK + 1))
            ok = np.isfinite(X[:, :8]).all(axis=1) & np.isfinite(X[:, 15:23]).all(axis=1) & np.isfinite(y).any(axis=1)
            parts.append((X[ok], np.clip(y[ok], -3, 3), weights(A.index, SUMMER.get(virus, 0.1))[ok], np.full(ok.sum(), i), A.index.to_numpy()[ok]))
    return dict(zip(("X", "y", "weight", "source", "week"), (np.concatenate(p) for p in zip(*parts))))


@dataclass
class Network:
    seeds: int = 8             # networks averaged
    width: int = 64
    dropout: float = 0.15
    blur: float = 0.2          # random noise added to the inputs in training, so that it does not memorize them
    decay: float = 0.01
    rate: float = 0.004
    batch: int = 512
    passes_all: int = 14       # over all viruses
    passes_own: int = 6        # then over this virus only, at a quarter of the learning rate
    others_per_row: float = 3.0

    def forecast(self, snap: Snapshot, other: dict | None, kind: str, clues) -> dict[str, np.ndarray]:
        """{location: horizons x quantiles}. kind: "adm" or "er". clues(location): (weeks, the trees' inputs, one row per week)."""
        try:
            import torch
        except ImportError as e:
            raise Unavailable("PyTorch is not installed") from e
        if other is None:
            raise Unavailable("no data on the other viruses")
        torch.set_num_threads(1)
        admissions = snap.admissions.loc[RSV_FROM:] if VIRUS == "rsv" else snap.admissions
        A, E = pair(kind, admissions, snap.er.loc[ER_FROM:])
        gap, parts = (snap.reference_date - A.index[-1]).days // 7, []
        if gap > 4:
            raise Unavailable("the data is more than a month old")
        for i, place in enumerate(PLACES):
            if place not in A:
                continue
            a = A[place].to_numpy(float)
            e = E[place].to_numpy(float) if place in E else np.full(len(a), np.nan)
            weeks, F = clues(place)
            F = pd.DataFrame(np.asarray(F, float), weeks).reindex(A.index).to_numpy()
            X, y = history(a, e, A["US"].to_numpy(float), A.index), ahead(a, range(gap, gap + HORIZONS))
            now = np.arange(len(a)) == len(a) - 1
            ok = np.isfinite(X[:, [0, 1, 7, 15]]).all(axis=1) & (np.isfinite(y).any(axis=1) | now)
            w = weights(A.index, SUMMER[VIRUS] if kind == "adm" else 1.0)
            parts.append((F[ok], X[ok], y[ok], w[ok], np.full(ok.sum(), i), now[ok]))
        F, H, y, w, place, now = (np.concatenate(p) for p in zip(*parts))
        past, n = np.isfinite(y).any(axis=1), F.shape[1]
        if past.sum() < LEAST or not now.any():
            raise Unavailable("too few past weeks to learn from")
        X = np.c_[F, H]
        middle, spread = np.nan_to_num(pd.DataFrame(X[past]).mean().to_numpy()), np.nan_to_num(pd.DataFrame(X[past]).std(ddof=0).to_numpy()) + 1e-6
        tensor = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)
        scaled = lambda x, m, s: np.clip(np.nan_to_num((x - m) / s), -LIMIT, LIMIT)
        tags = np.eye(4)   # which virus a row is from; the last one is this virus
        own = tensor(np.c_[scaled(X, middle, spread), np.tile(tags[3], (len(X), 1))])
        o, last = lessons(other, kind), A.index[-1].to_datetime64()
        # the other viruses: only outcomes known a week before our newest week
        y2 = o["y"][:, gap - 1:gap - 1 + HORIZONS].copy()
        for h in range(HORIZONS):
            y2[o["week"] + (gap + h) * WEEK > last - WEEK, h] = np.nan
        keep = (o["week"] <= last - 2 * WEEK) & np.isfinite(y2).any(axis=1)
        o, y2 = {k: v[keep] for k, v in o.items()}, y2[keep]
        others = tensor(np.c_[np.zeros((len(y2), n)), scaled(o["X"], middle[n:], spread[n:]), tags[o["source"]]]), tensor(y2)
        chance = o["weight"] / np.bincount(o["source"], o["weight"])[o["source"]]   # every source equally often
        size = np.nanstd(y[past], axis=0)
        growth = 0
        for seed in range(self.seeds):
            net = self.train(torch, seed, (own[past], tensor(y[past]), tensor(w[past] / w[past].mean())), others, chance / chance.sum(), tensor(size))
            with torch.no_grad():
                growth = growth + net(own[now]).view(-1, HORIZONS, len(LEVELS)).numpy() * size[None, :, None] / self.seeds
        z = np.sort(growth, axis=-1) + H[now][:, BACK][:, None, None]
        values = np.maximum(np.expm1(z), 0) if kind == "adm" else np.clip(np.exp(z) - TINY, 0, 1)
        return {PLACES[i]: q for i, q in zip(place[now], values)}

    def train(self, torch, seed: int, own, others, chance, size):
        nn, levels = torch.nn, torch.tensor(np.asarray(LEVELS), dtype=torch.float32)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = nn.Sequential(nn.Linear(own[0].shape[1], self.width), nn.SiLU(), nn.Dropout(self.dropout), nn.Linear(self.width, self.width), nn.SiLU(),
                            nn.Dropout(self.dropout), nn.Linear(self.width, HORIZONS * len(LEVELS)))
        nn.init.zeros_(net[-1].weight)
        with torch.no_grad():   # start from a plain bell curve around "no change"
            net[-1].bias.copy_((torch.tensor([NormalDist().inv_cdf(float(q)) for q in LEVELS], dtype=torch.float32) * 0.8).repeat(HORIZONS))
        for passes, rate, extra in ((self.passes_all, self.rate, int(self.others_per_row * len(own[0]))), (self.passes_own, self.rate / 4, 0)):
            optimizer = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=self.decay)
            schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, rate, total_steps=passes * -(-(len(own[0]) + extra) // self.batch))
            for _ in range(passes):
                X, y, w = own
                if extra:
                    i = torch.tensor(rng.choice(len(chance), extra, p=chance))
                    X, y, w = torch.cat([X, others[0][i]]), torch.cat([y, others[1][i]]), torch.cat([w, torch.ones(extra)])
                for i in torch.randperm(len(X)).split(self.batch):
                    known = torch.isfinite(y[i])
                    miss = torch.nan_to_num(y[i])[..., None] - net(X[i] + self.blur * torch.randn_like(X[i])).view(-1, HORIZONS, len(LEVELS)) * size[None, :, None]
                    loss = (torch.maximum(levels * miss, (levels - 1) * miss).mean(-1) * known * w[i][:, None]).sum() / known.sum()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    schedule.step()
        return net.eval()
