import numpy as np
import torch

from wearable_mae.data import (
    HOURS,
    N_CH,
    WindowDataset,
    fit_norm,
    normalize,
    window_starts,
)
from wearable_mae.model import HourMAE


def fake(n_users=3, days=10):
    rng = np.random.default_rng(0)
    users = np.repeat([f"u{i}" for i in range(n_users)], days)
    dates = np.tile([f"2026-01-{d + 1:02d}" for d in range(days)], n_users)
    dates[4:10] = [
        f"2026-01-{d:02d}" for d in range(6, 12)
    ]  # one-day gap between rows 3 and 4
    v = rng.gamma(2, 20, (n_users * days, HOURS, N_CH)).astype(np.float32)
    v[..., 7:] = v[..., 7:] > 40
    m = (rng.random(v.shape) < 0.3).astype(np.float32)
    return np.where(m > 0.5, 0, v), m, users, dates


def test_windows_skip_gaps_and_users():
    _, _, users, dates = fake()
    s = window_starts(users, dates, 3)
    assert all(users[i] == users[i + 2] for i in s)
    assert 2 not in s and 3 not in s  # windows over the gap


def test_loss_ignores_missing_and_trains():
    v, m, users, dates = fake()
    x = normalize(v, m, fit_norm(v, m))
    ds = WindowDataset(x, m, dates, window_starts(users, dates, 3), 3)
    xb, mb, db = (torch.stack(t) for t in zip(*[ds[i] for i in range(4)]))
    model = HourMAE(d=32, layers=2, heads=4, n_days=3)
    l0 = model.loss(xb, mb, db).item()
    xb2 = xb.clone()
    xb2[mb > 0.5] = 99.0  # garbage in missing slots must not change the loss
    torch.manual_seed(1)
    a = model.loss(xb, mb, db).item()
    torch.manual_seed(1)
    b = model.loss(xb2, mb, db).item()
    assert abs(a - b) < 1e-5 and np.isfinite(l0)
    opt = torch.optim.AdamW(model.parameters(), 3e-3)
    for _ in range(60):
        opt.zero_grad()
        model.loss(xb, mb, db).backward()
        opt.step()
    assert model.loss(xb, mb, db).item() < l0
