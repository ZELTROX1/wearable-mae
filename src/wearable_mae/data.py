"""Load OpenMHC daily_hourly_hf and build 7-day windows of hourly tokens.

On-disk schema (daily_hourly_hf): values (19, 24) zero-filled, mask (19, 24) with 1 = missing,
user_id, date (YYYY-MM-DD), n_valid_hours.
"""

from __future__ import annotations

import json
from datetime import date as _date
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

N_CH, HOURS = 19, 24
CONT = list(range(7))  # channels 0-6 are non-negative rates, 7-18 are binary
LOG = [
    0,
    1,
    2,
    3,
    4,
    6,
]  # heavy-tailed counts; channel 5 (heart rate, ~1.2 beats/s) is z-scored as is


def load_days(root: str | Path):
    """Return values (N,24,19) with 0 at missing, mask (N,24,19) 1=missing, users, dates (sorted by user, date)."""
    import datasets as hf

    ds = hf.load_from_disk(str(Path(root) / "processed" / "daily_hourly_hf"))
    if isinstance(ds, hf.DatasetDict):
        ds = hf.concatenate_datasets(list(ds.values()))
    vals = np.asarray(ds["values"], dtype=np.float32).transpose(0, 2, 1)
    mask = np.asarray(ds["mask"], dtype=np.float32).transpose(0, 2, 1)
    users = np.asarray(ds["user_id"])
    dates = np.asarray([d[:10] for d in ds["date"]])
    order = np.lexsort((dates, users))
    vals, mask, users, dates = vals[order], mask[order], users[order], dates[order]
    vals = np.where(mask > 0.5, 0.0, vals).astype(np.float32)
    return np.ascontiguousarray(vals), np.ascontiguousarray(mask), users, dates


def load_split(root: str | Path) -> dict[str, set[str]]:
    f = next((Path(root) / "splits").glob("sharable_users_seed42_2026*.json"))
    d = json.loads(f.read_text())
    return {
        ("val" if k == "validation" else k): {str(u) for u in v} for k, v in d.items()
    }


def _tf(x: np.ndarray, c: int) -> np.ndarray:
    return np.log1p(np.clip(x, 0, None)) if c in LOG else x


def fit_norm(vals: np.ndarray, mask: np.ndarray) -> dict:
    """Mean/std of log1p(continuous channels) over observed train values only."""
    mean, std = np.zeros(N_CH, np.float32), np.ones(N_CH, np.float32)
    for c in CONT:
        x = _tf(vals[..., c], c)[mask[..., c] < 0.5]
        mean[c], std[c] = x.mean(), max(x.std(), 1e-3)
    return {"mean": mean, "std": std}


def normalize(vals: np.ndarray, mask: np.ndarray, norm: dict) -> np.ndarray:
    x = vals.copy()
    for c in CONT:
        x[..., c] = (_tf(x[..., c], c) - norm["mean"][c]) / norm["std"][c]
    return np.where(mask > 0.5, 0.0, x).astype(np.float32)


def window_starts(users: np.ndarray, dates: np.ndarray, n_days: int) -> np.ndarray:
    """Row indices i where rows i..i+n_days-1 are the same user on consecutive calendar days."""
    ordinal = np.asarray([_date.fromisoformat(d).toordinal() for d in dates])
    ok = np.zeros(len(users), bool)
    for i in range(len(users) - n_days + 1):
        ok[i] = (
            users[i] == users[i + n_days - 1]
            and ordinal[i + n_days - 1] - ordinal[i] == n_days - 1
        )
    return np.flatnonzero(ok)


class WindowDataset(Dataset):
    """Item: x (T,19) normalised, miss (T,19) 1=missing, dow (T,) day of week, with T = n_days*24 hourly tokens."""

    def __init__(self, x, miss, dates, starts, n_days: int, users=None):
        self.x, self.miss, self.starts, self.n = x, miss, starts, n_days
        self.dates = dates
        self.users = None if users is None else users[starts]
        self.dow = np.asarray(
            [_date.fromisoformat(d).weekday() for d in dates], dtype=np.int64
        )

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, k):
        i, n = int(self.starts[k]), self.n
        x = torch.from_numpy(self.x[i : i + n].reshape(n * HOURS, N_CH))
        m = torch.from_numpy(self.miss[i : i + n].reshape(n * HOURS, N_CH))
        dow = torch.from_numpy(np.repeat(self.dow[i : i + n], HOURS))
        return x, m, dow


def build_datasets(root: str | Path, n_days: int = 7):
    """Official participant split; normalisation stats from train users only."""
    vals, mask, users, dates = load_days(root)
    split = load_split(root)
    norm = fit_norm(
        vals[np.isin(users, list(split["train"]))],
        mask[np.isin(users, list(split["train"]))],
    )
    x = normalize(vals, mask, norm)
    starts = window_starts(users, dates, n_days)
    out = {}
    for name, ids in split.items():
        s = starts[np.isin(users[starts], list(ids))]
        out[name] = WindowDataset(x, mask, dates, s, n_days, users)
    return out, norm
