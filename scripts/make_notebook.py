"""Build notebooks/demo.ipynb (run: uv run python scripts/make_notebook.py)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Smartwatch day-and-week model: learning what a normal week looks like

**Idea.** A smartwatch records heart rate, steps, sleep and workouts every hour, but the record is full of gaps
(watch off, charging, phone not carried). We train a small Transformer (3.2M parameters, built from scratch) to
**fill in hidden hours**. To do that well, it has to learn the daily and weekly rhythm of a person's body.

**Data.** OpenMHC (Stanford, MyHeartCounts study): 19 Apple HealthKit channels per hour. We use its *extra-small*
subset. Everything below is on **test people the model never saw during training**.

**What this notebook shows**
1. What the raw data looks like, including the gaps.
2. The model hiding and predicting hours, drawn against the truth.
3. How well it does over all test people, against two simple baselines.
4. What happens when even more data is missing.
5. A simple "is this week unusual for this person?" check.
6. What we have *not* shown.
""")

code("""
import json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np, torch, matplotlib.pyplot as plt

ROOT = Path("..") if Path("../data").exists() else Path(".")
DATA = ROOT / "data/raw/xs/data"

from wearable_mae.bench import load_model
from wearable_mae.data import build_datasets, N_CH, HOURS

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model, ck = load_model(ROOT / "runs/final/best.pt", dev)   # the final trained checkpoint
model.eval()
sets, norm = build_datasets(DATA, n_days=7)
train, test = sets["train"], sets["test"]
n_params = sum(p.numel() for p in model.parameters())
print(f"model: {n_params/1e6:.2f}M parameters, trained with {ck['args']['mask_ratio']:.0%} of hours hidden")
print(f"test windows: {len(test):,} one-week windows from {len(set(test.users))} people the model never trained on")
""")

md("""
**Proof that this notebook uses the trained model.** The cell above loads the saved, trained checkpoint
`runs/final/best.pt`. Below, we also build a second copy of the same network with random weights (an *untrained*
model, used only for comparison) and give both the same hidden hours.
""")

code("""
untrained, _ = load_model(ROOT / "runs/final/best.pt", dev, pretrained=False)    # same network, random weights
untrained.eval()
diff = sum((a - b).abs().sum().item() for a, b in zip(model.parameters(), untrained.parameters()))
print(f"checkpoint loaded: runs/final/best.pt  (trained {ck['args']['mask_ratio']:.0%}-mask run, seed {ck['args']['seed']})")
print(f"weights differ from an untrained copy by {diff:,.0f} in total  ->  the model above IS trained")

xs_, ms_, ds_ = test[0]
hide_ = torch.rand(168, generator=torch.Generator().manual_seed(0)) < 0.70
w_ = ((1 - ms_) * hide_[:, None]).numpy()
with torch.no_grad():
    for name, net in (("trained model (used in this notebook)", model), ("untrained model (comparison only)", untrained)):
        _, r = net(xs_[None].to(dev), ms_[None].to(dev), ds_[None].to(dev), hide_[None].to(dev))
        print(f"  error on the same hidden hours, {name}: {float((((r[0].cpu() - xs_).numpy() ** 2) * w_).sum() / w_.sum()):.3f}")
""")

md("""
## 1. The data: one person's week

Each **window** is 7 days = 168 hourly tokens. Each token holds 19 channels plus 19 "was this hour missing?" flags.
Below, the gaps are real: the watch simply recorded nothing there.
""")

code("""
rng = np.random.default_rng(0)
cand = rng.choice(len(test), 3000, replace=False)
def coverage(i):
    _, m, _ = test[i]; return 1 - float(m[:, [0, 5, 7]].mean())     # steps, heart rate, sleep all recorded
# a realistic week: heart rate present most of the time but with visible gaps (about 70-85% recorded)
ok = [i for i in cand if 0.70 <= coverage(i) <= 0.85 and test[i][1][:, 5].mean() > 0.05]
best = ok[0] if ok else max(cand, key=coverage)
x, m, dow = test[best]
user, start = test.users[best][:8], test.dates[test.starts[best]]
print(f"person {user}, week starting {start}, {coverage(best):.0%} of steps/heart-rate/sleep hours recorded")

def to_bpm(z):   return (z * norm["std"][5] + norm["mean"][5]) * 60      # heart rate is stored in beats/second
def to_steps(z): return np.expm1(z * norm["std"][0] + norm["mean"][0])

obs = m.numpy() < 0.5
t = np.arange(168)
fig, ax = plt.subplots(3, 1, figsize=(11, 6.5), sharex=True)
hr = np.where(obs[:, 5], to_bpm(x[:, 5].numpy()), np.nan)
ax[0].plot(t, hr, "o-", ms=3, lw=1, color="#c0392b"); ax[0].set_ylabel("heart rate (bpm)")
st = np.where(obs[:, 0], to_steps(x[:, 0].numpy()), np.nan)
ax[1].bar(t, np.nan_to_num(st), color="#2c7fb8", width=0.9); ax[1].set_ylabel("steps per hour")
ax[2].imshow(1 - m.numpy().T[:7], aspect="auto", cmap="Greys", vmin=0, vmax=1.4, extent=[0, 168, 7, 0])
ax[2].set_ylabel("channel (0-6)"); ax[2].set_title("dark = recorded, white = missing", fontsize=9, loc="left")
for a in ax: [a.axvline(d * 24, color="grey", lw=0.5, ls=":") for d in range(1, 7)]
ax[2].set_xlabel("hour of the week (dotted lines = midnight)")
plt.tight_layout(); plt.show()
""")

md("""
## 2. Hide some hours, ask the model to guess them

We hide hours the watch *did* record, so we know the right answer. The model only sees the other hours.
Two tests:
- **Scattered:** 70% of hours hidden at random (the task it was trained on).
- **One long gap:** a 36-hour block hidden (a harder test: it must fill a day and a half).

Two simple competitors are drawn too: the **"average hour"** guess (for each hour of the day, the average over all
training people) and nothing else. If our model does not beat that, it has learned nothing about the person.
""")

code("""
# baseline: average value for each (hour of day, channel) over training people
xt = torch.stack([train[i][0] for i in range(0, len(train), 4)]); mt = torch.stack([train[i][1] for i in range(0, len(train), 4)])
o = 1 - mt
hour_mean = ((xt * o).sum(0) / o.sum(0).clamp(min=1)).reshape(7, 24, N_CH).mean(0).repeat(7, 1)   # (168, 19)

@torch.no_grad()
def predict(x, m, dow, hide):
    _, rec = model(x[None].to(dev), m[None].to(dev), dow[None].to(dev), hide[None].to(dev))
    return rec[0].cpu()

def scores(rec, x, m, hide):
    w = ((1 - m) * hide[:, None]).numpy()          # only recorded values in hidden hours count
    err = lambda p: float((((p - x).numpy() ** 2) * w).sum() / w.sum())
    return err(rec), err(hour_mean)

g = torch.Generator().manual_seed(1)
hide_scatter = torch.rand(168, generator=g) < 0.70
hide_block = torch.zeros(168, dtype=torch.bool); hide_block[60:96] = True     # 36 h in a row

fig, axs = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
for a, hide, title in zip(axs, (hide_scatter, hide_block), ("70% of hours hidden at random", "one 36-hour gap hidden")):
    rec = predict(x, m, dow, hide)
    ours, base = scores(rec, x, m, hide)
    vis = obs[:, 5] & ~hide.numpy(); hid = obs[:, 5] & hide.numpy()
    a.plot(t[vis], to_bpm(x[vis, 5].numpy()), "o", ms=3, color="lightgrey", label="hours the model could see")
    a.plot(t[hid], to_bpm(x[hid, 5].numpy()), "o", ms=4, color="black", label="hidden hours: truth")
    a.plot(t, to_bpm(hour_mean[:, 5].numpy()), "--", lw=1, color="#2c7fb8", label="average-hour guess")
    a.plot(t[hid], to_bpm(rec[hid, 5].numpy()), "x", ms=5, color="#c0392b", label="hidden hours: our model")
    a.set_ylabel("heart rate (bpm)")
    a.set_title(f"{title}   |   error (all 19 channels): our model {ours:.2f}  vs  average-hour {base:.2f}", fontsize=10, loc="left")
axs[0].legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.28)); axs[1].set_xlabel("hour of the week")
plt.tight_layout(); plt.show()
""")

md("""
**How to read it.** Black dots are what really happened in the hidden hours. Red crosses are the model's guess for
those same hours. The closer the crosses sit to the black dots, the better. The dashed line is the no-learning
guess. The error in each title is averaged over all 19 channels (lower is better).
""")

code("""
# the same test on many weeks, so one lucky example doesn't decide it
rng = np.random.default_rng(5)
idx = rng.choice(len(test), 400, replace=False)
res = []
for i in idx:
    xi, mi, di = test[i]
    h = torch.rand(168, generator=torch.Generator().manual_seed(int(i))) < 0.70
    res.append(scores(predict(xi, mi, di, h), xi, mi, h))
res = np.array(res)
print(f"over {len(idx)} random test weeks:  our model {res[:,0].mean():.3f}   average-hour {res[:,1].mean():.3f}")
print(f"our model is better in {(res[:,0] < res[:,1]).mean():.0%} of these weeks")
print(f"(caution: the weeks overlap and come from only {len(set(test.users[idx]))} people, so they are not {len(idx)} independent tests)")
""")

md("""
## 3. Results over all test people

These numbers come from `reports/ablation.json`, produced by `wearable_mae.ablate`: every test week, 70% of hours
hidden, the same hidden hours for every model, **lower is better**.
""")

code("""
ab = json.loads((ROOT / "reports/ablation.json").read_text())
names = ["untrained model\\n(comparison only)", "average-hour\\nguess", "OUR TRAINED\\nMODEL"]
vals = [ab["random_init_test"], ab["baseline_per_hour_mean_test"], ab["runs"][ab["selected_by_val"]]["test"]]
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw={"width_ratios": [1.1, 1, 1.2]})
bars = ax[0].bar(names, vals, color=["#bbbbbb", "#2c7fb8", "#c0392b"])
for b, v in zip(bars, vals): ax[0].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center")
ax[0].set_title("error on test people (lower = better)", fontsize=10)

tm = ab["test_by_train_mask_ratio"]
ax[1].bar([f"{float(k):.0%}" for k in tm], [v["mean"] for v in tm.values()], color="#7f8c8d")
ax[1].set_ylim(0, 0.5); ax[1].set_title("how many hours to hide when training", fontsize=10)
for k, v in enumerate(tm.values()): ax[1].text(k, v["mean"] + 0.01, f"{v['mean']:.3f}", ha="center")
ax[1].set_xlabel("share of hours hidden in training (2 seeds each)")

st = ab["stress_test_loss_by_extra_missing"]
ax[2].plot(list(st), list(st.values()), "o-", color="#c0392b")
ax[2].axhline(ab["baseline_per_hour_mean_test"], ls="--", color="#2c7fb8", label="average-hour guess")
ax[2].set_xlabel("extra data deleted at test time"); ax[2].set_title("robustness to more missing data", fontsize=10); ax[2].legend()
plt.tight_layout(); plt.show()
print(f"trained model error: {vals[2]:.3f}  |  average-hour: {vals[1]:.3f}  |  untrained: {vals[0]:.3f}")
print(f"improvement over the average-hour guess: {100 * (1 - vals[2] / vals[1]):.0f}%")
""")

md("""
The trained model has **about 28% lower error than the average-hour guess**, and it stays better than that guess
even when half of the remaining data is deleted. Hiding 50% or 70% of hours during training works equally well;
hiding 85% is slightly worse.
""")

md("""
## 4. Is this week unusual *for this person*?

A use of the model: learn a person's own normal, then flag days that depart from it. We compare each day with the
same person's previous 28 days (heart rate, activity, sleep hours).

There are **no illness labels** in this dataset, so we can only check that the signal reacts to a *known* change.
We take a real test person and **add a fake illness to the last 3 days** (heart rate up, steps and energy down).
""")

code("""
from wearable_mae.score import user_windows, daily_z
users, counts = np.unique(test.users, return_counts=True)
person = users[counts.argmax()]
rows = []
for inject in (False, True):
    ds, dates, _ = user_windows(DATA, norm, person, inject=inject)
    rows.append((daily_z(ds.x, ds.miss), dates))
(z0, d0), (z1, _) = rows
last = slice(-30, None)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
for a, z, title in zip(ax, (z0, z1), ("real data", "same data, fake illness in the last 3 days")):
    a.plot(z[last, 0], label="heart rate", color="#c0392b"); a.plot(z[last, 1], label="activity", color="#2c7fb8")
    a.axhspan(-2, 2, color="grey", alpha=0.15); a.set_title(title, fontsize=10)
    a.set_xlabel("last 30 days"); a.axvspan(27, 29.5, color="orange", alpha=0.15) if "fake" in title else None
ax[0].set_ylabel("z-score vs own previous 28 days"); ax[0].legend(); plt.tight_layout(); plt.show()
print("last 3 days (heart-rate z, activity z), real:    ", np.round(z0[-3:, :2], 1).tolist())
print("last 3 days (heart-rate z, activity z), injected:", np.round(z1[-3:, :2], 1).tolist())
""")

md("""
Grey band = normal range for that person (within 2 standard deviations of their own past). The fake illness pushes
heart rate far above and activity far below it, so the check **does react to a real change**. It has not been
validated against real illness, and on real data a 2-standard-deviation rule flags often, so it is only a
research indicator.
""")

md("""
## 5. What this notebook does *not* show

- **Not shown: predicting health labels.** We also tried predicting survey answers (age, sleep diagnosis, ...)
  from the model's internal representation. On this small subset there are only 17 to 46 training people per
  task, so the pretrained model was *not* reliably better than a random-weights model or XGBoost
  (`reports/bench_xs_final.json`). This needs the full OpenMHC release.
- **Trained on only 356 people** (the extra-small subset). More data is the most likely route to improvement.
- **Not a medical tool.** OpenMHC labels are self-reported, and nothing here is for diagnosis.

**Reproduce:** see `README.md`. Training takes about 2 minutes on a laptop GPU.
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, "notebooks/demo.ipynb")
print("wrote notebooks/demo.ipynb")
