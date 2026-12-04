"""
Two-sided paired t-test on test Macro-F1 between two runs, paired by seed.

    python paired_ttest.py runs_unified/hrqcnn_q6_l2_ZXZ_ru1_ent1 runs_unified/cnn
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy.stats import ttest_rel


def load(run_dir, split, metric):
    out = {}
    for p in glob.glob(os.path.join(run_dir, "seed*", "summary.json")):
        with open(p) as f:
            s = json.load(f)
        out[int(s["seed"])] = float(s[split][metric])
    return out


ap = argparse.ArgumentParser()
ap.add_argument("run_a", help="reference run directory, e.g. the full model")
ap.add_argument("run_b", help="compared run directory, e.g. an ablated model")
ap.add_argument("--split", default="test", choices=["test", "dev"])
ap.add_argument("--metric", default="macro_f1", choices=["macro_f1", "acc"])
a = ap.parse_args()

A, B = load(a.run_a, a.split, a.metric), load(a.run_b, a.split, a.metric)
seeds = sorted(set(A) & set(B))
if len(seeds) < 2:
    raise SystemExit(f"need at least two shared seeds, found {seeds}")
x = np.array([A[s] for s in seeds])
y = np.array([B[s] for s in seeds])
t, p = ttest_rel(x, y)
print(f"seeds: {seeds}")
print(f"A: {x.mean():.3f} +- {x.std(ddof=1):.3f}   ({a.run_a})")
print(f"B: {y.mean():.3f} +- {y.std(ddof=1):.3f}   ({a.run_b})")
print(f"mean paired difference A-B = {np.mean(x - y):+.3f},  t = {t:.3f},  p = {p:.3g}")
