"""
Generate task files (one train_mtsd.py argument line per task).

Stage 0: configuration search for HRQCNN on the DEV set (3 seeds)
    python make_tasks.py --stage 0                       -> tasks/stage0.txt
Stage 1: main comparison and ablations around the selected configuration
    python make_tasks.py --stage 1 --q 6 --l 2 --m ZXZ   -> tasks/stage1.txt
Stage 2: depth ablation, RU and entanglement at L = 3, 4 (5 seeds)
    python make_tasks.py --stage 2 --q 6 --m ZXZ         -> tasks/stage2.txt
"""
import argparse
import itertools
import os

ap = argparse.ArgumentParser()
ap.add_argument("--stage", type=int, required=True, choices=[0, 1, 2])
ap.add_argument("--q", type=int, help="selected n_qubits")
ap.add_argument("--l", type=int, help="selected n_layers")
ap.add_argument("--m", type=str, help="selected measurement, e.g. ZY")
ap.add_argument("--out_root", default="runs_unified")
a = ap.parse_args()

SEEDS5 = [42, 43, 44, 45, 46]
SEEDS3 = [42, 43, 44]
tasks = []


def add(variant, seeds, extra="", root=a.out_root):
    for s in seeds:
        tasks.append(f"--variant {variant} --seed {s} --output_root {root} {extra}".strip())


if a.stage == 0:
    for q, l, m in itertools.product([4, 6], [2, 3], ["ZY", "ZX", "ZXZ"]):
        add("hrqcnn", SEEDS3, f"--n_qubits {q} --n_layers {l} --measure {m}", root=a.out_root + "_stage0")
    out = "tasks/stage0.txt"
elif a.stage == 2:
    assert a.q and a.m, "stage 2 needs --q --m"
    for l in [3, 4]:
        qc = f"--n_qubits {a.q} --n_layers {l} --measure {a.m}"
        add("hrqcnn", SEEDS5, qc)
        add("hrqcnn", SEEDS5, qc + " --no_reupload")
        add("hrqcnn", SEEDS5, qc + " --no_entangle")
    out = "tasks/stage2.txt"
else:
    assert a.q and a.l and a.m, "stage 1 needs --q --l --m"
    qc = f"--n_qubits {a.q} --n_layers {a.l} --measure {a.m}"
    # 1. main table (5 seeds); classical branches use the same bottleneck width N and output dim
    for v in ["cnn", "cnn_mlp", "cnn_se", "hrqcnn"]:
        add(v, SEEDS5, qc)
    # 3-4. re-uploading off / entanglement off
    add("hrqcnn", SEEDS5, qc + " --no_reupload")
    add("hrqcnn", SEEDS5, qc + " --no_entangle")
    # 5. Fourier controls on the same angles
    add("fourier1", SEEDS5, qc)
    add("fourier2", SEEDS5, qc)
    # 6. measurement observables (3 seeds; selected one already covered above)
    for m in ["Z", "Y", "X", "ZY", "ZX", "XYZ"]:
        if m != a.m:
            add("hrqcnn", SEEDS3, f"--n_qubits {a.q} --n_layers {a.l} --measure {m}")
    # 10. strong backbone, with / without quantum branch
    add("resnet18", SEEDS3, qc)
    add("resnet18_q", SEEDS3, qc)
    out = "tasks/stage1.txt"

os.makedirs("tasks", exist_ok=True)
with open(out, "w") as f:
    f.write("\n".join(tasks) + "\n")
print(f"{len(tasks)} tasks -> {out}")
