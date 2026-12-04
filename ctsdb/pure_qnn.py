# =========================================================
# (iv) Baseline: Pure QNN Feature Extractor + Classical MLP Classifier (GPU-only)
# Multi-run version (IEEE-style reporting):
# - Repeat runs with different seeds (default: 5)
# - Each run saves its own PKL/PNG/PTH (no overwrite)
# - Additionally saves:
#     1) summary_<stem>_multirun.pkl   (list of per-run histories)
#     2) stats_<stem>_meanstd.pkl      (per-epoch mean/std + final mean/std)
# - Plots mean ± std curves (loss & acc) into:
#     curves_<stem>_meanstd.png
# - Keeps training logic the same as your original single-run script
#
# Notes:
# - Curves are computed up to MAX_EPOCHS (EPOCHS). If early-stopped earlier,
#   we pad remaining epochs with the last available value to align lengths,
#   so the mean/std plot covers the full epoch range (IEEE-friendly).
# =========================================================

import os, glob, random, math, time, pickle
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import pennylane as qml

# ------------------- Output dirs you specified -------------------
IMG_OUT_DIR = "runs/imgs"
PKL_OUT_DIR = "runs/pkls"
os.makedirs(IMG_OUT_DIR, exist_ok=True)
os.makedirs(PKL_OUT_DIR, exist_ok=True)

# =========================================================
# MULTI-RUN CONFIG (edit only these)
# =========================================================
RUN_SEEDS = [42, 43, 44, 45, 46]          # repeat times
SAVE_STEM_BASE = "tsrd_pureqnn_feat_mlp"  # base naming stem

# ------------------- Repro / Device / dtype -------------------
torch.backends.cudnn.benchmark = True
torch.set_default_dtype(torch.float32)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
if DEVICE.type != "cuda":
    raise RuntimeError("This script is GPU-only. CUDA not available.")
print("Torch device:", DEVICE, "| default dtype:", torch.get_default_dtype())

# =========================================================
# 0) Annotation loading + label mapping (UNCHANGED)
# =========================================================
def load_tsrd_annotations(anno_dir):
    annomap = {}
    fs = []
    fs += glob.glob(os.path.join(anno_dir, "*.txt"))
    fs += glob.glob(os.path.join(anno_dir, "*.csv"))
    fs += glob.glob(os.path.join(anno_dir, "*.ann"))
    if not fs:
        raise FileNotFoundError(f"No annotation files in {anno_dir}")
    for f in fs:
        with open(f, "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = [p for p in line.split(";") if p != ""]
                if len(parts) < 2:
                    continue
                fname = parts[0]
                try:
                    cls_id = int(parts[-1])
                except:
                    continue
                annomap[fname] = cls_id
    if not annomap:
        raise RuntimeError(f"Parsed 0 valid lines from {anno_dir}")
    return annomap

def build_label_map_from_train(train_annomap):
    uniq = sorted(set(train_annomap.values()))
    label_map = {orig: i for i, orig in enumerate(uniq)}
    print(f"[map] train classes: {len(uniq)} -> remapped to [0..{len(uniq)-1}]")
    return label_map

# =========================================================
# 1) Dataset (UNCHANGED)
# =========================================================
class TSRDColorDataset(Dataset):
    def __init__(self, img_root, anno_dir, label_map, drop_unknown, size=64, augment=False):
        super().__init__()
        self.label_map = label_map
        self.ann = load_tsrd_annotations(anno_dir)
        self.size = size

        exts = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG")
        samples = []
        for fname, orig in self.ann.items():
            base, _ = os.path.splitext(fname)
            path = None
            for e in exts:
                p = os.path.join(img_root, base + e)
                if os.path.isfile(p):
                    path = p
                    break
            if path is None:
                continue
            if orig not in label_map:
                if drop_unknown:
                    continue
                else:
                    continue
            samples.append((path, label_map[orig]))

        if not samples:
            raise RuntimeError(f"No matched images between {img_root} and {anno_dir}")

        self.samples = samples
        cls_set = set([c for _, c in samples])
        print(f"[TSRD] {os.path.basename(img_root)} -> {len(samples)} imgs, {len(cls_set)} classes")

        if augment:
            self.tf = T.Compose([
                T.Resize((size, size)),
                T.RandomApply([T.ColorJitter(0.2, 0.2, 0.2, 0.05)], p=0.7),
                T.RandomAffine(degrees=15, translate=(0.10, 0.10), scale=(0.90, 1.10)),
                T.RandomPerspective(distortion_scale=0.2, p=0.3),
                T.ToTensor(),
                T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ])
        else:
            self.tf = T.Compose([
                T.Resize((size, size)),
                T.ToTensor(),
                T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, y = self.samples[i]
        img = Image.open(path).convert("RGB")
        x = self.tf(img)
        return x, torch.tensor(y, dtype=torch.long)

# =========================================================
# 2) Metrics (UNCHANGED)
# =========================================================
@torch.no_grad()
def macro_f1_from_preds(y_true, y_pred, n_classes):
    cm = torch.zeros((n_classes, n_classes), dtype=torch.int64)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        if 0 <= t < n_classes and 0 <= p < n_classes:
            cm[t, p] += 1

    f1s = []
    for c in range(n_classes):
        tp = cm[c, c].item()
        fp = cm[:, c].sum().item() - tp
        fn = cm[c, :].sum().item() - tp

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)

    return float(np.mean(f1s))

@torch.no_grad()
def eval_loss_acc(model, loader, criterion):
    model.eval()
    tot, corr, loss_sum = 0, 0, 0.0
    for xb, yb in loader:
        xb = xb.to(DEVICE, non_blocking=True)
        yb = yb.to(DEVICE, non_blocking=True)
        logits = model(xb)
        loss = criterion(logits, yb)

        loss_sum += loss.item() * yb.size(0)
        pred = logits.argmax(1)
        corr += (pred == yb).sum().item()
        tot  += yb.size(0)

    return loss_sum / max(1, tot), corr / max(1, tot)

@torch.no_grad()
def eval_macro_f1(model, loader, n_classes):
    model.eval()
    all_true, all_pred = [], []
    for xb, yb in loader:
        xb = xb.to(DEVICE, non_blocking=True)
        yb = yb.to(DEVICE, non_blocking=True)
        logits = model(xb)
        pred = logits.argmax(1)
        all_true.append(yb.detach().cpu())
        all_pred.append(pred.detach().cpu())
    all_true = torch.cat(all_true, dim=0)
    all_pred = torch.cat(all_pred, dim=0)
    return macro_f1_from_preds(all_true, all_pred, n_classes)

# =========================================================
# 3) PennyLane device (GPU-only) + PQC (UNCHANGED)
# =========================================================
N_QUBITS = 8
N_LAYERS = 2
QOUT_DIM = 2 * N_QUBITS  # Z + X readouts

try:
    qdev = qml.device("lightning.gpu", wires=N_QUBITS)
    backend = "lightning.gpu"
except Exception as e:
    raise RuntimeError(
        "Failed to create lightning.gpu device. Since you requested GPU-only, we stop here.\n"
        f"Original error: {repr(e)}\n"
        "Check that pennylane_lightning_gpu is installed correctly and CUDA libraries are visible."
    )

print(f"[PennyLane] backend: {backend}")

def entangle_ring():
    for i in range(N_QUBITS):
        qml.CNOT(wires=[i, (i + 1) % N_QUBITS])

@qml.qnode(qdev, interface="torch", diff_method="parameter-shift")
def qnode_feature(angles, weights):
    for l in range(N_LAYERS):
        qml.AngleEmbedding(angles, wires=range(N_QUBITS), rotation="Y")
        for i in range(N_QUBITS):
            qml.RZ(weights[l, i, 0], wires=i)
            qml.RX(weights[l, i, 1], wires=i)
        entangle_ring()

    outs = [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]
    outs += [qml.expval(qml.PauliX(i)) for i in range(N_QUBITS)]
    return tuple(outs)

def _to_tensor(x, device, dtype):
    if torch.is_tensor(x):
        return x.to(device=device, dtype=dtype)
    if isinstance(x, (list, tuple)):
        elems = []
        for e in x:
            if torch.is_tensor(e):
                elems.append(e.to(device=device, dtype=dtype))
            else:
                elems.append(torch.as_tensor(e, device=device, dtype=dtype))
        return torch.stack(elems, dim=0)
    return torch.as_tensor(x, device=device, dtype=dtype)

class PQCFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(N_LAYERS, N_QUBITS, 2) * 0.01)

    def forward(self, angles):
        outs = []
        for i in range(angles.size(0)):
            q = qnode_feature(angles[i], self.weights)
            q = _to_tensor(q, device=angles.device, dtype=angles.dtype)
            outs.append(q)
        return torch.stack(outs, dim=0)  # (B, QOUT_DIM)

# =========================================================
# 4) Model (UNCHANGED)
# =========================================================
class PureQNNFeat_MLP(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((8, 8))
        self.to_angles = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 8 * 8, 64),
            nn.GELU(),
            nn.Linear(64, N_QUBITS),
            nn.LayerNorm(N_QUBITS),
        )
        self.angle_scale = nn.Parameter(torch.tensor(0.7))
        self.pqc = PQCFeatureExtractor()
        self.cls = nn.Sequential(
            nn.BatchNorm1d(QOUT_DIM),
            nn.Linear(QOUT_DIM, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        x = self.pool(x)
        angles = self.to_angles(x)
        angles = torch.tanh(angles) * (math.pi / 2) * self.angle_scale.tanh().abs().clamp_min(1e-3)
        qfeat = self.pqc(angles)
        logits = self.cls(qfeat)
        return logits

# =========================================================
# 5) Data paths (UNCHANGED)
# =========================================================
train_img_root = "data/ctsdb/tsrd-train"
train_anno_dir = "data/ctsdb/TSRD-Train Annotation"
test_img_root  = "data/ctsdb/TSRD-Test"
test_anno_dir  = "data/ctsdb/TSRD-Test Annotation"

IMG_SIZE = 64
BATCH_T  = 64
BATCH_V  = 128

# =========================================================
# 6) GPU-only smoke test (run once)
# =========================================================
def gpu_smoke_test():
    print("[smoke] lightning.gpu + per-sample PQC ...", flush=True)
    m = PureQNNFeat_MLP(n_classes=3).to(DEVICE)
    opt = optim.AdamW(m.parameters(), lr=1e-3)
    xb = torch.randn(2, 3, 64, 64, device=DEVICE)
    yb = torch.tensor([0, 1], device=DEVICE)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        logits = m(xb)
        loss = nn.CrossEntropyLoss()(logits, yb)
        loss.backward()
        opt.step()
    print("[smoke] OK.", flush=True)

try:
    gpu_smoke_test()
except Exception as e:
    raise RuntimeError(
        "GPU smoke test failed on lightning.gpu.\n"
        f"Error: {repr(e)}\n\n"
        "Common causes:\n"
        "- cuQuantum libs not found / mismatch\n"
        "- pennylane_lightning_gpu mismatch with CUDA\n"
    )

# =========================================================
# Helpers: seeding + padding + mean/std
# =========================================================
def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def pad_to_len(seq, L: int):
    """Pad sequence to length L by repeating last value."""
    seq = list(seq)
    if len(seq) == 0:
        return [0.0] * L
    if len(seq) >= L:
        return seq[:L]
    last = seq[-1]
    return seq + [last] * (L - len(seq))

def stack_mean_std(histories, key, L):
    arr = np.array([pad_to_len(h[key], L) for h in histories], dtype=np.float64)
    return arr.mean(axis=0), arr.std(axis=0)

# =========================================================
# 7) One experiment (single seed)
# =========================================================
def run_one_experiment(seed: int):
    print("\n" + "=" * 80)
    print(f"[RUN] seed={seed}")
    print("=" * 80)

    set_all_seeds(seed)

    train_ann = load_tsrd_annotations(train_anno_dir)
    label_map = build_label_map_from_train(train_ann)
    n_classes = len(label_map)

    train_ds = TSRDColorDataset(train_img_root, train_anno_dir, label_map,
                                drop_unknown=False, size=IMG_SIZE, augment=True)
    test_ds  = TSRDColorDataset(test_img_root,  test_anno_dir,  label_map,
                                drop_unknown=True,  size=IMG_SIZE, augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_T, shuffle=True,
                              num_workers=2, pin_memory=True, drop_last=True)
    test_loader  = DataLoader(test_ds, batch_size=BATCH_V, shuffle=False,
                              num_workers=2, pin_memory=True)

    cls_count = np.zeros(n_classes, dtype=np.int64)
    for _, y in train_ds:
        cls_count[y.item()] += 1
    ce_weights = torch.tensor(1.0 / (np.log(1.02 + cls_count)), dtype=torch.float32, device=DEVICE)
    criterion = nn.CrossEntropyLoss(weight=ce_weights, label_smoothing=0.05)

    EPOCHS     = 40
    EARLY_STOP = 8

    model = PureQNNFeat_MLP(n_classes=n_classes).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    save_stem = f"{SAVE_STEM_BASE}_seed{seed}"
    pth_path  = os.path.join(PKL_OUT_DIR, f"{save_stem}_best.pth")
    pkl_path  = os.path.join(PKL_OUT_DIR, f"history_{save_stem}.pkl")
    png_path  = os.path.join(IMG_OUT_DIR, f"curves_{save_stem}.png")

    history = {
        "epoch_train_loss": [],
        "epoch_train_acc": [],
        "epoch_val_loss": [],
        "epoch_val_acc": [],
        "final_train_macro_f1": None,
        "final_val_macro_f1": None,
        "n_qubits": N_QUBITS,
        "n_layers": N_LAYERS,
        "qout_dim": QOUT_DIM,
        "batch_train": BATCH_T,
        "batch_val": BATCH_V,
        "seed": seed,
        "save_stem": save_stem,
    }

    best_acc, best_state, no_improve = 0.0, None, 0

    for ep in range(1, EPOCHS + 1):
        model.train()
        train_loss_sum, train_corr, train_tot = 0.0, 0, 0

        t0 = time.time()
        for bi, (xb, yb) in enumerate(train_loader):
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * yb.size(0)
            train_corr += (logits.argmax(1) == yb).sum().item()
            train_tot  += yb.size(0)

            if (bi % 50) == 0:
                print(f"[epoch {ep:02d}] batch {bi:03d}/{len(train_loader)} loss={loss.item():.4f}", flush=True)

        scheduler.step()
        tr_loss = train_loss_sum / max(1, train_tot)
        tr_acc  = train_corr / max(1, train_tot)
        va_loss, va_acc = eval_loss_acc(model, test_loader, criterion)

        history["epoch_train_loss"].append(tr_loss)
        history["epoch_train_acc"].append(tr_acc)
        history["epoch_val_loss"].append(va_loss)
        history["epoch_val_acc"].append(va_acc)

        if va_acc > best_acc:
            best_acc, no_improve = va_acc, 0
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(best_state, pth_path)
        else:
            no_improve += 1

        dt = time.time() - t0
        print(f"Epoch {ep:02d} | train {tr_loss:.4f}/{tr_acc:.3f} | "
              f"val {va_loss:.4f}/{va_acc:.3f} | best {best_acc:.3f} | ni={no_improve} | dt={dt:.1f}s",
              flush=True)

        if no_improve >= EARLY_STOP:
            print("Early stop triggered.", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)

    final_train_f1 = eval_macro_f1(model, train_loader, n_classes)
    final_val_f1   = eval_macro_f1(model, test_loader,  n_classes)
    history["final_train_macro_f1"] = final_train_f1
    history["final_val_macro_f1"]   = final_val_f1
    print(f"[FINAL] macro-F1 | train={final_train_f1:.4f} | val={final_val_f1:.4f}", flush=True)

    with open(pkl_path, "wb") as f:
        pickle.dump(history, f)
    print(f"[saved] {pkl_path}", flush=True)
    print(f"[saved] {pth_path}", flush=True)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history["epoch_train_loss"], label="train")
    plt.plot(history["epoch_val_loss"], label="val")
    plt.title("Loss"); plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history["epoch_train_acc"], label="train")
    plt.plot(history["epoch_val_acc"], label="val")
    plt.title("Accuracy"); plt.legend()

    plt.tight_layout()
    plt.savefig(png_path, dpi=150)
    plt.show()
    print(f"[saved] {png_path}", flush=True)

    return history

# =========================================================
# 8) Main: run multiple seeds + save summary + stats + mean±std plot
# =========================================================
def main():
    all_runs = []
    for seed in RUN_SEEDS:
        h = run_one_experiment(seed)
        all_runs.append(h)

    # (A) save all raw run histories
    summary_path = os.path.join(PKL_OUT_DIR, f"summary_{SAVE_STEM_BASE}_multirun.pkl")
    with open(summary_path, "wb") as f:
        pickle.dump(all_runs, f)
    print(f"\n[summary saved] {summary_path}")

    # (B) compute per-epoch mean/std (pad to full EPOCHS)
    MAX_EPOCHS = 40
    tr_loss_mean, tr_loss_std = stack_mean_std(all_runs, "epoch_train_loss", MAX_EPOCHS)
    va_loss_mean, va_loss_std = stack_mean_std(all_runs, "epoch_val_loss",   MAX_EPOCHS)
    tr_acc_mean,  tr_acc_std  = stack_mean_std(all_runs, "epoch_train_acc",  MAX_EPOCHS)
    va_acc_mean,  va_acc_std  = stack_mean_std(all_runs, "epoch_val_acc",    MAX_EPOCHS)

    # final metrics mean/std
    final_val_accs = np.array([pad_to_len(h["epoch_val_acc"], MAX_EPOCHS)[-1] for h in all_runs], dtype=np.float64)
    final_val_f1s  = np.array([h["final_val_macro_f1"] for h in all_runs], dtype=np.float64)

    stats = {
        "save_stem_base": SAVE_STEM_BASE,
        "run_seeds": RUN_SEEDS,
        "max_epochs": MAX_EPOCHS,

        "train_loss_mean": tr_loss_mean,
        "train_loss_std":  tr_loss_std,
        "val_loss_mean":   va_loss_mean,
        "val_loss_std":    va_loss_std,

        "train_acc_mean": tr_acc_mean,
        "train_acc_std":  tr_acc_std,
        "val_acc_mean":   va_acc_mean,
        "val_acc_std":    va_acc_std,

        "final_val_acc_mean": float(final_val_accs.mean()),
        "final_val_acc_std":  float(final_val_accs.std()),
        "final_val_f1_mean":  float(final_val_f1s.mean()),
        "final_val_f1_std":   float(final_val_f1s.std()),
    }

    stats_path = os.path.join(PKL_OUT_DIR, f"stats_{SAVE_STEM_BASE}_meanstd.pkl")
    with open(stats_path, "wb") as f:
        pickle.dump(stats, f)
    print(f"[stats saved] {stats_path}")

    # (C) plot mean ± std (one figure with two panels)
    x = np.arange(1, MAX_EPOCHS + 1)

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(x, va_loss_mean, label="val mean")
    plt.fill_between(x, va_loss_mean - va_loss_std, va_loss_mean + va_loss_std, alpha=0.2)
    plt.plot(x, tr_loss_mean, label="train mean")
    plt.fill_between(x, tr_loss_mean - tr_loss_std, tr_loss_mean + tr_loss_std, alpha=0.2)
    plt.title("Loss (mean ± std)")
    plt.xlabel("Epoch")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(x, va_acc_mean, label="val mean")
    plt.fill_between(x, va_acc_mean - va_acc_std, va_acc_mean + va_acc_std, alpha=0.2)
    plt.plot(x, tr_acc_mean, label="train mean")
    plt.fill_between(x, tr_acc_mean - tr_acc_std, tr_acc_mean + tr_acc_std, alpha=0.2)
    plt.title("Accuracy (mean ± std)")
    plt.xlabel("Epoch")
    plt.legend()

    plt.tight_layout()
    meanstd_png = os.path.join(IMG_OUT_DIR, f"curves_{SAVE_STEM_BASE}_meanstd.png")
    plt.savefig(meanstd_png, dpi=200)
    plt.show()
    print(f"[saved] {meanstd_png}")

if __name__ == "__main__":
    main()
