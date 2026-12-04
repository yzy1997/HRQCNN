#!/bin/bash
# Minimal end-to-end example: build the subset, train HRQCNN and CNN-only for two seeds, compare.
set -euo pipefail
cd "$(dirname "$0")"
python build_mtsd_subset.py --root data/mtsd --img_size 64
for s in 42 43; do
  python train_mtsd.py --variant hrqcnn --seed $s
  python train_mtsd.py --variant cnn --seed $s
done
python paired_ttest.py runs_unified/hrqcnn_q6_l2_ZXZ_ru1_ent1 runs_unified/cnn
