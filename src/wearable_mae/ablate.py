"""Compare sweep checkpoints at one fixed task and stress-test missing data.

Usage: uv run python -m wearable_mae.ablate --data data/raw/xs/data --sweep runs/sweep --out reports/ablation.json
All checkpoints are scored at mask ratio 0.7 with a fixed random generator (same hidden hours for every model).
Selection uses VALIDATION users; the TEST numbers are only reported.
Baselines: random-init model, and per-(hour-of-day, channel) mean of train data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .bench import load_model
from .data import N_CH, build_datasets

RATIO = 0.7


@torch.no_grad()
def masked_mse(model, ds, dev, drop=0.0, bs=128, seed=123):
    """MSE over recorded values in hidden tokens; `drop` also deletes that fraction of visible recorded entries."""
    model.eval()
    g = torch.Generator(device=dev).manual_seed(seed)
    tot = cnt = 0.0
    for x, m, dow in torch.utils.data.DataLoader(ds, bs):
        x, m, dow = x.to(dev), m.to(dev), dow.to(dev)
        hide = torch.rand(x.shape[:2], device=dev, generator=g) < RATIO
        m_in = m
        if drop > 0:
            m_in = torch.maximum(
                m, (torch.rand(m.shape, device=dev, generator=g) < drop).float()
            )
        _, rec = model(x, m_in, dow, hide)
        w = (1 - m) * hide[..., None]
        tot += (((rec - x) ** 2) * w).sum().item()
        cnt += w.sum().item()
    return tot / cnt


def hour_mean_baseline(train, test, n_days=7):
    xt = torch.stack([train[i][0] for i in range(0, len(train), 4)])
    mt = torch.stack([train[i][1] for i in range(0, len(train), 4)])
    obs = 1 - mt
    hm = (
        ((xt * obs).sum(0) / obs.sum(0).clamp(min=1))
        .reshape(n_days, 24, N_CH)
        .mean(0)
        .repeat(n_days, 1)
    )
    tot = cnt = 0.0
    g = torch.Generator().manual_seed(123)
    for i in range(len(test)):
        x, m, _ = test[i]
        hide = torch.rand(x.shape[0], generator=g) < RATIO
        w = (1 - m) * hide[:, None]
        tot += (((hm - x) ** 2) * w).sum().item()
        cnt += w.sum().item()
    return tot / cnt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--sweep", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sets, _ = build_datasets(a.data, 7)
    rows = {}
    for ck in sorted(Path(a.sweep).glob("*/best.pt")):
        m, c = load_model(ck, dev)
        rows[ck.parent.name] = {
            "mask_ratio": c["args"]["mask_ratio"],
            "seed": c["args"]["seed"],
            "val": masked_mse(m, sets["val"], dev),
            "test": masked_mse(m, sets["test"], dev),
        }
    best = min(rows, key=lambda k: rows[k]["val"])
    model, _ = load_model(Path(a.sweep) / best / "best.pt", dev)
    rand, _ = load_model(Path(a.sweep) / best / "best.pt", dev, pretrained=False)
    out = {
        "runs": rows,
        "selected_by_val": best,
        "baseline_per_hour_mean_test": hour_mean_baseline(sets["train"], sets["test"]),
        "random_init_test": masked_mse(rand, sets["test"], dev),
        "stress_test_loss_by_extra_missing": {
            f"{d:.0%}": masked_mse(model, sets["test"], dev, drop=d)
            for d in (0, 0.1, 0.3, 0.5)
        },
    }
    for r in sorted({v["mask_ratio"] for v in rows.values()}):
        t = [v["test"] for v in rows.values() if v["mask_ratio"] == r]
        out.setdefault("test_by_train_mask_ratio", {})[str(r)] = {
            "mean": float(np.mean(t)),
            "n_seeds": len(t),
        }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
