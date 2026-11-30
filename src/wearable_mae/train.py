"""Pretrain HourMAE. Usage: uv run python -m wearable_mae.train --data data/raw/xs --out runs/xs_v0"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import build_datasets
from .model import HourMAE


@torch.no_grad()
def evaluate(model, dl, dev, mask_ratio):
    model.eval()
    tot, n = 0.0, 0
    for x, m, dow in dl:
        x, m, dow = x.to(dev), m.to(dev), dow.to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            tot += model.loss(x, m, dow, mask_ratio).item() * len(x)
        n += len(x)
    return tot / max(n, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n_days", type=int, default=7)
    p.add_argument("--d", type=int, default=256)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument(
        "--patience",
        type=int,
        default=8,
        help="stop after this many evals without a new best",
    )
    p.add_argument("--mask_ratio", type=float, default=0.7)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument(
        "--minutes",
        type=float,
        default=110,
        help="wall-clock budget; LR schedule follows it",
    )
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sets, norm = build_datasets(a.data, a.n_days)
    print({k: len(v) for k, v in sets.items()}, flush=True)
    tr = DataLoader(
        sets["train"],
        a.bs,
        shuffle=True,
        drop_last=True,
        num_workers=2,
        pin_memory=True,
    )
    va = DataLoader(sets["val"], a.bs, num_workers=2)
    model = HourMAE(
        a.d, a.layers, heads=max(1, a.d // 32), n_days=a.n_days, dropout=a.dropout
    ).to(dev)
    print(
        f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M on {dev}",
        flush=True,
    )
    opt = torch.optim.AdamW(
        model.parameters(), a.lr, weight_decay=a.wd, betas=(0.9, 0.95)
    )
    budget, t0, step, best, bad = a.minutes * 60, time.time(), 0, math.inf, 0
    log = []
    while time.time() - t0 < budget:
        for x, m, dow in tr:
            frac = (time.time() - t0) / budget
            if frac >= 1:
                break
            lr = a.lr * min(1, step / 200) * 0.5 * (1 + math.cos(math.pi * frac))
            for g in opt.param_groups:
                g["lr"] = lr
            model.train()
            x, m, dow = x.to(dev), m.to(dev), dow.to(dev)
            with torch.autocast(
                dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"
            ):
                loss = model.loss(x, m, dow, a.mask_ratio)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 200 == 0:
                v = evaluate(model, va, dev, a.mask_ratio)
                log.append(
                    {
                        "step": step,
                        "train": loss.item(),
                        "val": v,
                        "min": (time.time() - t0) / 60,
                    }
                )
                print(log[-1], flush=True)
                bad = 0 if v < best else bad + 1
                if v < best:
                    best = v
                    torch.save(
                        {"model": model.state_dict(), "args": vars(a), "norm": norm},
                        out / "best.pt",
                    )
                if bad >= a.patience:
                    budget = 0  # early stop: also ends the outer while loop
                    break
    (out / "log.json").write_text(json.dumps(log))


if __name__ == "__main__":
    main()
