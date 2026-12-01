# Project guide: wearable-mae

## 1. What this project is

A small Transformer, built from scratch, that learns what a normal week of smartwatch data looks like for a person.

- **Data:** OpenMHC (Stanford MyHeartCounts, Apple Watch/iPhone), hourly, 19 channels per hour: steps, distance, flights, heart rate, active energy, sleep, workouts.
- **Task:** hide part of a person's week, make the model fill it in. If it fills it in well, it has learned the person's daily rhythm.
- **Why it is useful:** a model that knows your normal can flag days that are *not* normal (heart rate up, sleep down, activity down), which is the basis of a recovery / illness-warning score.
- **No labels needed:** the training signal comes from the data itself (self-supervised). There are no illness labels in this dataset.

## 2. Data

| Item | Value |
|---|---|
| Used | OpenMHC-XS, 593 users (~1.9 GB) |
| Available but not used | Full release, 11,894 users (~38 GB) |
| Unit | one hour = 19 values + 19 "missing" flags |
| Sample | a 7-day window = 168 hours in a row (only consecutive days of the same person) |
| Split | official participant split 60 / 10 / 30 (train / validation / test). No person is in two splits. |
| Missing data | very common (watch off, not worn). Missing hours are zero-filled and flagged, and never counted in the loss. |

Heart rate comes in beats per second (~1.2), so it is standardised directly. Count channels (steps, distance, energy...) use log(1+x) first because they are very skewed.

## 3. Model (`src/wearable_mae/model.py`)

`HourMAE`, 3.2M parameters, 4 Transformer layers, width 256, 8 heads.

1. Each hour becomes one token (19 values + 19 missing flags).
2. Add three position hints: hour of day, day in the window, day of week.
3. Hide a share of hours, replacing them with a learned "mask" token.
4. The Transformer reads all 168 tokens and predicts the hidden hours.
5. Loss = squared error on hidden hours that were actually recorded.

## 4. How it was trained (`src/wearable_mae/train.py`)

- Optimiser: AdamW, learning rate 3e-4 with cosine decay, batch size 64, bf16 on an RTX 5060 8 GB.
- Regularisation: dropout 0.3, weight decay 0.1.
- Early stopping on validation loss, patience 8. Best checkpoint on validation is kept, not the last one.
- Fixed time budget (minutes), so a run always ends. Runs take minutes on XS.
- Command:

```
uv run python -m wearable_mae.train --data data/raw/xs/data --out runs/x \
  --d 256 --layers 4 --mask_ratio 0.5 --minutes 20 --seed 0
```

Final model = best of a sweep (3 mask ratios x 2 seeds, `scripts/sweep.sh`), picked on **validation** users, then scored once on test users. Saved at `runs/final/best.pt`.

## 5. Results

Error = mean squared error on hidden hours of **unseen test people**, 70% of hours hidden. Lower is better.

| Method | Error |
|---|---|
| Untrained model | 1.024 |
| Guess the average value for that hour of day | 0.489 |
| **Our trained model** | **0.352** |

So the model has about 28% less error than the average-hour guess and about 66% less than an untrained model.

Other checks (`reports/ablation.json`):

- Hiding ratio used in training (2 seeds each): 0.5 gives 0.349, 0.7 gives 0.350, 0.85 gives 0.363. Hiding too much hurts a little; 0.5 to 0.7 is fine.
- More missing data at test time: 0% extra gives 0.352, 10% gives 0.364, 30% gives 0.397, 50% gives 0.443. It degrades smoothly and stays below the average-hour guess even with half the data removed.
- Personal-norm check (`score.py`): a simple daily z-score against the person's own last 28 days (heart rate, activity, sleep) reacts strongly to an injected illness-like week. The embedding-only deviation score was too weak on its own.

Note: this is an error number, not a classification accuracy. The model is not predicting a class.

## 6. What changed to get here (old to new, and why)

| Problem found | Fix | Effect |
|---|---|---|
| First full run overfit: validation loss was best at minute 2 (0.3886), then rose to about 0.53 while training loss kept falling | Dropout 0.3, weight decay 0.1, early stopping with best-checkpoint saving | Validation stays near its best, 0.385 |
| Heart rate (beats per second) was log-transformed like step counts, which distorts it | Log only the count channels, standardise heart rate directly | Heart rate is learned properly |
| Loss counted missing hours, so the model learned to predict zeros | Loss only on recorded values in hidden hours | Error measures real prediction |
| Window test relied on unsorted dates and could mix gaps or users | Windows built only from consecutive days of one person, test rewritten | Test passes, no fake weeks |
| Model comparisons used different user sets per task | All feature sets restricted to the same common users | Fair comparison |
| Notebook example had 100% coverage (no gaps) and looked too easy | Picked a week with 70 to 85% coverage, plus a 36-hour gap test | Honest demo |
| Reader thought the notebook showed an untrained model | Proof cell: weights differ from untrained by 70,943; error 0.275 trained vs 0.812 untrained on the same hidden hours; bars relabelled | Clear which model is shown |

## 7. Honest limits

- XS has only 17 to 46 training users per survey task. The label benchmark (18 tasks) could not separate the pretrained model from a random-init probe or XGBoost. This needs the full release to settle.
- Survey labels are self-reported. There are no illness labels, so the "recovery" score is a deviation from personal norm, not a medical diagnosis.
- Weeks from the same person can overlap across the 400-week check, so those numbers are optimistic. The official user split in the table above does not have that problem.
- Only 2 seeds per setting, no confidence intervals yet.

## 8. Next step

Download the full release (~1 GB of hourly files), retrain (about 20 to 30 minutes), rerun the ablation and benchmark with confidence intervals, and regenerate the notebook.

## 9. Files

| Path | Purpose |
|---|---|
| `src/wearable_mae/data.py` | load, normalise, build 7-day windows |
| `src/wearable_mae/model.py` | HourMAE model and loss |
| `src/wearable_mae/train.py` | training loop |
| `src/wearable_mae/ablate.py` | mask-ratio, baseline and missing-data tests |
| `src/wearable_mae/bench.py` | survey-label benchmark vs XGBoost |
| `src/wearable_mae/score.py` | deviation-from-norm scoring |
| `notebooks/demo.ipynb` | demo that loads `runs/final/best.pt` |
| `reports/` | saved result files and figures |
