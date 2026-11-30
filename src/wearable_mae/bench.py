"""Downstream benchmark: predict participant-level survey labels, official split.

Usage: uv run python -m wearable_mae.bench --data data/raw/xs/data --ckpt runs/mid/best.pt --out reports/bench_xs.json
Compares: XGBoost on summary stats (paper's strong baseline), ridge/logistic probe on summary stats,
linear probe on frozen embeddings of the pretrained model, and of a random-init model (ablation).
Metrics: AUPRC (binary), Pearson r (continuous), Spearman rho (ordinal).
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from .data import build_datasets, load_days, load_split
from .model import HourMAE

META = {"user_id", "date", "n_valid_days", "n_valid_hours"}
EXCLUDE_PREFIX = (
    "Watch_",
    "happiness",
)  # longitudinal targets and happiness_categories
MIN_TEST = 10


def load_labels(root: Path):
    types = json.loads((root / "labels" / "label_types.json").read_text())
    d = pd.read_parquet(root / "processed" / "daily_labels_lookup_full_history.parquet")
    cols = [c for c in d.columns if c not in META and not c.startswith(EXCLUDE_PREFIX)]
    u = d.groupby("user_id")[cols].first()
    u = u.where((u != -1) & u.notna())  # -1 marks missing in the lookup
    return u, {c: types[c]["type"] for c in cols}


def summary_features(root: Path) -> pd.DataFrame:
    """Per user: mean/std/missing-fraction per channel plus mean heart rate per hour of day."""
    v, m, users, _ = load_days(root)
    obs = np.where(m < 0.5, v, np.nan)
    rows, ids = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for uid in np.unique(users):
            o = obs[users == uid]
            hr_hour = np.nanmean(o[..., 5], 0)
            f = np.concatenate(
                [
                    np.nanmean(o, (0, 1)),
                    np.nanstd(o, (0, 1)),
                    np.isnan(o).mean((0, 1)),
                    hr_hour,
                ]
            )
            rows.append(f)
            ids.append(uid)
    x = np.nan_to_num(np.asarray(rows, np.float32), nan=0.0)
    return pd.DataFrame(x, index=ids)


@torch.no_grad()
def embed_users(model, ds, dev, max_windows=64, bs=128) -> pd.DataFrame:
    """Mean-pool encoder states over tokens and over (evenly subsampled) windows of each user."""
    model.eval()
    idx = []
    for uid in np.unique(ds.users):
        w = np.flatnonzero(ds.users == uid)
        idx += list(w[np.linspace(0, len(w) - 1, min(max_windows, len(w))).astype(int)])
    sub = torch.utils.data.Subset(ds, idx)
    out = []
    for x, m, dow in torch.utils.data.DataLoader(sub, bs):
        z, _ = model(x.to(dev), m.to(dev), dow.to(dev))
        out.append(z.mean(1).float().cpu())
    e = torch.cat(out).numpy()
    return pd.DataFrame(e).groupby(ds.users[idx]).mean()


def score(kind, y_true, y_pred):
    if kind == "binary":
        return average_precision_score(y_true, y_pred)
    if kind == "continuous":
        return pearsonr(y_true, y_pred)[0]
    return spearmanr(y_true, y_pred)[0]


def fit_predict(method, kind, xtr, ytr, xte):
    if method == "xgb":
        if kind == "binary":
            m = XGBClassifier(
                n_estimators=200,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                verbosity=0,
            )
            return m.fit(xtr, ytr).predict_proba(xte)[:, 1]
        return (
            XGBRegressor(
                n_estimators=200,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                verbosity=0,
            )
            .fit(xtr, ytr)
            .predict(xte)
        )
    sc = StandardScaler().fit(xtr)
    xtr, xte = sc.transform(xtr), sc.transform(xte)
    if kind == "binary":
        return (
            LogisticRegression(C=0.05, max_iter=2000)
            .fit(xtr, ytr)
            .predict_proba(xte)[:, 1]
        )
    return RidgeCV(alphas=np.logspace(-1, 4, 12)).fit(xtr, ytr).predict(xte)


def run(features: dict[str, pd.DataFrame], labels, kinds, split):
    # every method sees the same users, so scores are comparable across columns
    common = set.intersection(*(set(f.index) for f, _ in features.values()))
    features = {k: (f.loc[sorted(common)], m) for k, (f, m) in features.items()}
    res = {}
    for task, kind in kinds.items():
        for fname, (feat, method) in features.items():
            tr = [
                u
                for u in split["train"]
                if u in feat.index and not np.isnan(labels.at[u, task])
                if u in labels.index
            ]
            te = [
                u
                for u in split["test"]
                if u in feat.index and not np.isnan(labels.at[u, task])
                if u in labels.index
            ]
            ytr, yte = labels.loc[tr, task].to_numpy(), labels.loc[te, task].to_numpy()
            if len(te) < MIN_TEST or len(set(ytr)) < 2 or len(set(yte)) < 2:
                continue
            p = fit_predict(
                method, kind, feat.loc[tr].to_numpy(), ytr, feat.loc[te].to_numpy()
            )
            res.setdefault(task, {"kind": kind, "n_train": len(tr), "n_test": len(te)})[
                fname
            ] = float(score(kind, yte, p))
    return res


def load_model(ckpt, dev, pretrained=True):
    c = torch.load(ckpt, map_location=dev, weights_only=False)
    a = c["args"]
    torch.manual_seed(0)
    m = HourMAE(
        a["d"],
        a["layers"],
        heads=max(1, a["d"] // 32),
        n_days=a["n_days"],
        dropout=a["dropout"],
    ).to(dev)
    if pretrained:
        m.load_state_dict(c["model"])
    return m, c


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    root, dev = (
        Path(a.data),
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )
    labels, kinds = load_labels(root)
    split = load_split(root)
    sets, _ = build_datasets(root, 7)
    summ = summary_features(root)
    allw = torch.utils.data.ConcatDataset(list(sets.values()))
    allw.users = np.concatenate(
        [s.users for s in sets.values()]
    )  # embed_users only needs .users and indexing
    feats = {"xgb_summary": (summ, "xgb"), "probe_summary": (summ, "linear")}
    for name, pre in (("probe_pretrained", True), ("probe_random_init", False)):
        model, _ = load_model(a.ckpt, dev, pre)
        feats[name] = (embed_users(model, allw, dev), "linear")
    res = run(feats, labels, kinds, split)
    df = pd.DataFrame(res).T
    cols = [c for c in feats if c in df]
    print(df[["kind", "n_train", "n_test", *cols]].round(3).to_string())
    print("\nmean score by kind:")
    print(
        df.groupby("kind")[cols]
        .apply(lambda g: g.astype(float).mean())
        .round(3)
        .to_string()
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
