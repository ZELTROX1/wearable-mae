# wearable-mae

From-scratch masked-autoencoder transformer on OpenMHC smartwatch data (Apple HealthKit, 19 channels).
Goal: self-supervised pretraining, benchmark against XGBoost and the paper baselines, then a
"deviation from personal norm" recovery score demo.

## Data (OpenMHC, Stanford, Harvard Dataverse)
- Full: ~38 GB, 11,894 users, https://doi.org/10.7910/DVN/XNBITM (published 2026-11-18)
- XS: ~1.9 GB, 593 users, https://doi.org/10.7910/DVN/RIKSK4 (use for development)
- Needs a Dataverse guestbook form in the browser (Research Use Agreement). Personal,
  non-commercial research only. Do not redistribute data or share download links.
- Extract into `data/raw/xs` and `data/raw/full` (git-ignored). Each root needs `dataset_version.json`.
- Track 1 input per participant: `(n_days, 24, 38)` = 19 hourly channels + 19 missing masks.
- Split: official participant-level 60/10/30. Labels are self-reported surveys, not illness.

## Setup
    uv sync
    uv run python -c "import torch; print(torch.cuda.is_available())"

## Model
`HourMAE`: 4-layer Transformer, d=256 (about 3.2M parameters), BERT-style masked reconstruction over
168 hourly tokens (7 days x 24 h). Each token = 19 channel values + 19 missing flags, plus hour-of-day,
day-in-window and day-of-week embeddings. Loss counts only values that were actually recorded.
Final checkpoint: `runs/final/best.pt` (trained on OpenMHC-XS, mask ratio 0.5, seed 0, picked on validation users).

## Results (OpenMHC-XS, test users, masked-hour reconstruction MSE at 70% mask, lower is better)
| Model | Test MSE |
|---|---|
| Random-init model | 1.024 |
| Per-hour-of-day mean of train data | 0.489 |
| **HourMAE, trained** | **0.352** |

Training mask ratio ablation (2 seeds each, test MSE): 0.5 -> 0.349, 0.7 -> 0.350, 0.85 -> 0.363.
Robustness to extra missing data at test time (best model): 0% -> 0.352, 10% -> 0.364, 30% -> 0.397, 50% -> 0.443.

Downstream survey-label benchmark (18 tasks, 17-46 train / 11-28 test users each): pretrained probe is not
reliably better than a random-init probe or XGBoost on summary stats. XS is too small to separate them;
numbers are in `reports/bench_xs_final.json`. A fair comparison needs the full release.

## Reproduce
    uv run python -m wearable_mae.train --data data/raw/xs/data --out runs/x --d 256 --layers 4 --mask_ratio 0.5
    scripts/sweep.sh
    uv run python -m wearable_mae.ablate --data data/raw/xs/data --sweep runs/sweep --out reports/ablation.json
    uv run python -m wearable_mae.bench --data data/raw/xs/data --ckpt runs/final/best.pt --out reports/bench_xs_final.json
    uv run python -m wearable_mae.score --data data/raw/xs/data --ckpt runs/final/best.pt [--inject]

Data is not included (Research Use Agreement: no redistribution).

## Demo notebook
`notebooks/demo.ipynb` (results already saved inside; `notebooks/demo.html` opens in any browser).
Re-run: `uv run jupyter lab notebooks/demo.ipynb`. It loads `runs/final/best.pt`, hides hours of test people's
weeks, plots the model's guesses against the truth, and shows the results tables and the personal-norm check.
Rebuild the notebook from source with `uv run python scripts/make_notebook.py`.
