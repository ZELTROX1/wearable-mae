"""Basic demo: deviation from a person's own norm, from frozen embeddings.

Usage: uv run python -m wearable_mae.score --data data/raw/xs/data --ckpt runs/mid/best.pt [--user ID] [--inject]
Each 7-day window is embedded; its deviation is the RMS z-score of the embedding against the same
person's earlier windows (ending at least 7 days before, so windows never overlap the history).
--inject simulates an illness pattern in the last 3 days (heart rate up, activity down) as a self-check.
This is a deviation-from-norm indicator for research, not a medical measure.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .bench import load_model
from .data import WindowDataset, load_days, normalize, window_starts

MIN_HISTORY = 14  # windows needed before a deviation is reported


@torch.no_grad()
def embed_windows(model, ds, dev, bs=128):
    model.eval()
    out = []
    for x, m, dow in torch.utils.data.DataLoader(ds, bs):
        z, _ = model(x.to(dev), m.to(dev), dow.to(dev))
        out.append(z.mean(1).float().cpu())
    return torch.cat(out).numpy()


def deviation_series(emb: np.ndarray, gap: int = 7) -> np.ndarray:
    """Deviation of window i vs windows 0..i-gap of the same person (NaN until MIN_HISTORY)."""
    dev = np.full(len(emb), np.nan)
    for i in range(len(emb)):
        hist = emb[: i - gap + 1]
        if len(hist) >= MIN_HISTORY:
            mu, sd = hist.mean(0), hist.std(0) + 1e-6
            dev[i] = np.sqrt((((emb[i] - mu) / sd) ** 2).mean())
    return dev


def daily_z(x: np.ndarray, miss: np.ndarray, base: int = 28) -> np.ndarray:
    """(days, 3) z-scores of [heart rate, activity, sleep hours] vs the previous `base` days of the same person."""
    obs = miss < 0.5
    with np.errstate(all="ignore"):
        hr = np.nanmean(np.where(obs[..., 5], x[..., 5], np.nan), 1)
        act = np.nanmean(np.where(obs[..., [0, 3]], x[..., [0, 3]], np.nan), (1, 2))
    sleep = (x[..., 7] * obs[..., 7]).sum(
        1
    )  # hours asleep (binary channel, 1 per hour)
    f = np.stack([hr, act, sleep], 1)
    z = np.full_like(f, np.nan)
    for i in range(base, len(f)):
        h = f[i - base : i]
        if (~np.isnan(h)).sum(0).min() >= 10:
            z[i] = (f[i] - np.nanmean(h, 0)) / (np.nanstd(h, 0) + 1e-6)
    return z


def user_windows(root, ckpt_norm, user, inject=False):
    vals, mask, users, dates = load_days(root)
    keep = users == user
    vals, mask, dates = vals[keep], mask[keep], dates[keep]
    x = normalize(vals, mask, ckpt_norm)
    if (
        inject
    ):  # last 3 days: heart rate +3 sd, step/energy channels -1.5 sd on observed hours
        obs = mask[-3:] < 0.5
        x[-3:, :, 5] += 3.0 * obs[..., 5]
        for c in (0, 3, 6):
            x[-3:, :, c] -= 1.5 * obs[..., c]
    starts = window_starts(np.repeat(user, len(dates)), dates, 7)
    return WindowDataset(x, mask, dates, starts, 7), dates, starts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--user")
    p.add_argument("--inject", action="store_true")
    p.add_argument("--out", default="reports")
    a = p.parse_args()
    root, dev = (
        Path(a.data),
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )
    model, ck = load_model(a.ckpt, dev)
    _, _, users, _ = load_days(root)
    ids, counts = np.unique(users, return_counts=True)
    user = a.user or ids[counts.argmax()]  # default: the person with the most days
    ds, dates, starts = user_windows(root, ck["norm"], user, a.inject)
    emb = embed_windows(model, ds, dev)
    dv = deviation_series(emb)
    ok = ~np.isnan(dv)
    end_dates = dates[starts + 6]
    print(
        f"user {user[:8]}: {len(dates)} days, {len(starts)} windows, {int(ok.sum())} scored"
    )
    base = dv[ok][:-3] if ok.sum() > 10 else dv[ok]
    thr = np.percentile(base, 95)
    print(f"deviation (RMS z) median {np.median(base):.2f}, own 95th pct {thr:.2f}")
    for d, v in list(zip(end_dates[ok], dv[ok]))[-5:]:
        print(
            f"  week ending {d}: deviation {v:.2f}{'  <-- above own 95th pct' if v > thr else ''}"
        )
    z = daily_z(ds.x, ds.miss)
    print("daily z vs own previous 28 days [heart rate, activity, sleep h]:")
    for d, row in list(zip(dates, z))[-5:]:
        flag = "  <-- unusual" if np.nanmax(np.abs(row)) > 2 else ""
        print(f"  {d}: " + "  ".join(f"{v:+.1f}" for v in row) + flag)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(np.arange(len(dv))[ok], dv[ok], lw=1)
    ax.axhline(thr, color="r", ls="--", lw=0.8, label="own 95th percentile")
    ax.set(
        xlabel="window index (1 day apart)",
        ylabel="deviation (RMS z)",
        title=f"user {user[:8]}{' (injected illness)' if a.inject else ''}",
    )
    ax.legend()
    Path(a.out).mkdir(exist_ok=True)
    f = Path(a.out) / f"demo_{user[:8]}{'_inject' if a.inject else ''}.png"
    fig.tight_layout()
    fig.savefig(f, dpi=120)
    print("saved", f)


if __name__ == "__main__":
    main()
