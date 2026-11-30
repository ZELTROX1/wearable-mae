#!/usr/bin/env bash
# Mask-ratio ablation x 2 seeds on XS. Each run early-stops on validation loss (minutes each).
cd "$(dirname "$0")/.."
for mr in 0.5 0.7 0.85; do
  for seed in 0 1; do
    out=runs/sweep/m${mr}_s${seed}; mkdir -p $out
    uv run python -m wearable_mae.train --data data/raw/xs/data --out $out --d 256 --layers 4 \
      --mask_ratio $mr --seed $seed --minutes 20 > $out/train.log 2>&1
  done
done
echo done > runs/sweep/DONE
