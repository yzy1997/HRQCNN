# =========================================================
# GPU-only Per-sample Hybrid CNN--QNN (single-GPU binding)
# MULTI-RUN (3 runs) + SUMMARY (mean±std curves)
#
# Run with:
#   CUDA_VISIBLE_DEVICES=0 python hrqcnn.py
# =========================================================

import os, glob, random, math, pickle, time
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import pennylane as qml

# ------------------- Output dirs -------------------
IMG_OUT_DIR = "runs/imgs"
PKL_OUT_DIR = "runs/pkls"
os.makedirs(IMG_OUT_DIR, exist_ok=True)
os.makedirs(PKL_OUT_DIR, exist_ok=True)

# =========================================================
# MULTI-RUN CONFIG (edit here)
# =========================================================
RUN_SEEDS = [42, 43, 44]  # 3 runs
SAVE_STEM_BASE = "tsrd_hybrid_gpu_only_onegpu"  # base name for files

# ------------------- Device (same as yours) -------------------
torch.backends.cudnn.benchmark = True
torch.set_default_dtype(torch.float32)

assert torch.cuda.is_available(), "CUDA not available. Run on a GPU node."
# IMPORTANT: with CUDA_VISIBLE_DEVICES set, only cuda:0 exists in-process
torch.cuda.set_device(0)
DEVICE = torch.device("cuda:0")
print("Torch device:", DEVICE, "| visible GPUs:", torch.cuda.device_count(), "| name:", torch.cuda.get_device_name(0))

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

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        path, y = self.samples[i]
        img = Image.open(path).convert("RGB")
        x = self.tf(img)
        return x, torch.tensor(y, dtype=torch.long)

# =========================================================
# 2) CNN backbone (UNCHANGED)
# =========================================================
class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, k=3, p=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, k, 1, p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, k, 1, p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout(0.15),
        )
    def forward(self, x): return self.block(x)

class TSRCNN_Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, 1, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.stage1 = ConvBlock(32, 64)
        self.stage2 = ConvBlock(64, 128)
        self.stage3 = ConvBlock(128, 256)
        self.stage4 = ConvBlock(256, 256)
        self.gap    = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x); x = self.stage2(x); x = self.stage3(x); x = self.stage4(x)
        x = self.gap(x)
        return x

# =========================================================
# 3) Quantum: re-uploading PQC (UNCHANGED)
# =========================================================
N_QUBITS = 8
N_LAYERS = 3
USE_ZZ   = False
QOUT_DIM = 2 * N_QUBITS + (N_QUBITS if USE_ZZ else 0)

def entangle_ring():
    for i in range(N_QUBITS):
        qml.CNOT(wires=[i, (i + 1) % N_QUBITS])

dev = qml.device("lightning.gpu", wires=N_QUBITS)

PREFERRED_DIFF = "adjoint"
FALLBACK_DIFF  = "parameter-shift"

def build_qnode(diff_method):
    @qml.qnode(dev, interface="torch", diff_method=diff_method)
    def qnode_reupload(angles, weights, readout):
        for l in range(N_LAYERS):
            qml.AngleEmbedding(angles, wires=range(N_QUBITS), rotation="Y")
            for i in range(N_QUBITS):
                qml.RZ(weights[l, i, 0], wires=i)
                qml.RX(weights[l, i, 1], wires=i)
            entangle_ring()

        for i in range(N_QUBITS):
            a, b, c = readout[i, 0], readout[i, 1], readout[i, 2]
            qml.Rot(a, b, c, wires=i)

        outs = []
        outs += [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]
        outs += [qml.expval(qml.PauliX(i)) for i in range(N_QUBITS)]
        if USE_ZZ:
            outs += [qml.expval(qml.PauliZ(i) @ qml.PauliZ((i + 1) % N_QUBITS)) for i in range(N_QUBITS)]
        return tuple(outs)
    return qnode_reupload

def try_build_qnode():
    for dm in [PREFERRED_DIFF, FALLBACK_DIFF]:
        qn = build_qnode(dm)
        try:
            x = torch.zeros(N_QUBITS, device=DEVICE, dtype=torch.float32, requires_grad=False)
            w = torch.zeros(N_LAYERS, N_QUBITS, 2, device=DEVICE, dtype=torch.float32, requires_grad=True)
            r = torch.zeros(N_QUBITS, 3, device=DEVICE, dtype=torch.float32, requires_grad=True)
            y = qn(x, w, r)
            y = torch.stack(list(y))
            loss = (y ** 2).sum()
            loss.backward()
            print(f"[PennyLane] backend: lightning.gpu | diff_method={dm} (OK)")
            return qn, dm
        except Exception as e:
            print(f"[PennyLane] diff_method={dm} failed during tiny grad test:", repr(e))
    raise RuntimeError("Both adjoint and parameter-shift failed on lightning.gpu.")

qnode_reupload, DIFF_METHOD = try_build_qnode()

def _to_tensor(x):
    return torch.stack([t if torch.is_tensor(t) else torch.as_tensor(t, device=DEVICE) for t in x], dim=0)

class ReuploadPQC(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_weights = nn.Parameter(torch.randn(N_LAYERS, N_QUBITS, 2, device=DEVICE) * 0.02)
        self.readout   = nn.Parameter(torch.zeros(N_QUBITS, 3, device=DEVICE))

        self.post = nn.Sequential(
            nn.BatchNorm1d(QOUT_DIM),
            nn.Dropout(0.10),
        ).to(DEVICE)

    def forward(self, angles):
        outs = []
        for i in range(angles.size(0)):
            q = qnode_reupload(angles[i], self.q_weights, self.readout)
            q = _to_tensor(q)
            outs.append(q)
        qfeat = torch.stack(outs, dim=0)
        return self.post(qfeat)

# =========================================================
# 4) Hybrid model (UNCHANGED)
# =========================================================
class TSRCNN_HybridHead(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.backbone = TSRCNN_Backbone().to(DEVICE)
        self.fc_in    = nn.Sequential(
            nn.Linear(256, N_QUBITS),
            nn.LayerNorm(N_QUBITS),
        ).to(DEVICE)
        self.reupload = ReuploadPQC()
        self.cls = nn.Sequential(
            nn.BatchNorm1d(256 + QOUT_DIM),
            nn.Linear(256 + QOUT_DIM, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, n_classes),
        ).to(DEVICE)

    def forward(self, x):
        feat256 = self.backbone(x).flatten(1)
        pre = self.fc_in(feat256)
        angles = (math.pi / 2) * torch.tanh(pre)
        qfeat = self.reupload(angles)
        fused = torch.cat([feat256, qfeat], dim=1)
        return self.cls(fused)

# =========================================================
# 5) Metrics (UNCHANGED)
# =========================================================
@torch.no_grad()
def macro_f1_from_preds(y_true, y_pred, n_classes):
    cm = torch.zeros((n_classes, n_classes), dtype=torch.int64)
    for t, p in zip(y_true, y_pred):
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
        xb = xb.to(DEVICE, dtype=torch.float32)
        yb = yb.to(DEVICE)
        logits = model(xb)
        loss = criterion(logits, yb)
        loss_sum += loss.item() * yb.size(0)
        corr += (logits.argmax(1) == yb).sum().item()
        tot  += yb.size(0)
    return loss_sum / max(1, tot), corr / max(1, tot)

@torch.no_grad()
def eval_macro_f1(model, loader, n_classes):
    model.eval()
    all_true, all_pred = [], []
    for xb, yb in loader:
        xb = xb.to(DEVICE, dtype=torch.float32)
        yb = yb.to(DEVICE)
        pred = model(xb).argmax(1)
        all_true.append(yb.detach().cpu())
        all_pred.append(pred.detach().cpu())
    all_true = torch.cat(all_true, dim=0)
    all_pred = torch.cat(all_pred, dim=0)
    return macro_f1_from_preds(all_true, all_pred, n_classes)

# =========================================================
# 6) Data (UNCHANGED)
# =========================================================
train_img_root = "data/ctsdb/tsrd-train"
train_anno_dir = "data/ctsdb/TSRD-Train Annotation"
test_img_root  = "data/ctsdb/TSRD-Test"
test_anno_dir  = "data/ctsdb/TSRD-Test Annotation"

IMG_SIZE = 64
BATCH_T  = 16
BATCH_V  = 64

# =========================================================
# helper: seeds
# =========================================================
def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# =========================================================
# helper: pad-last for summary
# =========================================================
def pad_last(x, target_len):
    x = list(x)
    if len(x) == 0:
        return [np.nan] * target_len
    if len(x) >= target_len:
        return x[:target_len]
    return x + [x[-1]] * (target_len - len(x))

def summarize_runs(histories, key, target_len):
    mat = np.array([pad_last(h[key], target_len) for h in histories], dtype=np.float64)
    mean = np.nanmean(mat, axis=0)
    std  = np.nanstd(mat, axis=0)
    return mean, std

# =========================================================
# 7) one run (same logic as your current code)
# =========================================================
def run_one_experiment(seed: int):
    print("\n" + "=" * 80)
    print(f"[RUN] seed={seed}")
    print("=" * 80)

    set_all_seeds(seed)

    # build label map & datasets
    train_ann = load_tsrd_annotations(train_anno_dir)
    label_map = build_label_map_from_train(train_ann)
    n_classes = len(label_map)

    train_ds = TSRDColorDataset(train_img_root, train_anno_dir, label_map,
                                drop_unknown=False, size=IMG_SIZE, augment=True)
    test_ds  = TSRDColorDataset(test_img_root,  test_anno_dir,  label_map,
                                drop_unknown=True,  size=IMG_SIZE, augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_T, shuffle=True, num_workers=0, drop_last=True)
    test_loader  = DataLoader(test_ds, batch_size=BATCH_V, shuffle=False, num_workers=0)

    # class weights
    cls_count = np.zeros(n_classes, dtype=np.int64)
    for _, y in train_ds:
        cls_count[y.item()] += 1
    ce_w = 1.0 / (np.log(1.02 + cls_count))
    ce_w = torch.tensor(ce_w, dtype=torch.float32, device=DEVICE)
    criterion = nn.CrossEntropyLoss(weight=ce_w, label_smoothing=0.05)

    # train config (as your original)
    EPOCHS     = 30
    EARLY_STOP = 8

    model = TSRCNN_HybridHead(n_classes=n_classes).to(DEVICE).float()
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # outputs (no overwrite)
    save_stem = f"{SAVE_STEM_BASE}_seed{seed}"
    pth_path  = os.path.join(PKL_OUT_DIR, f"{save_stem}_best.pth")
    pkl_path  = os.path.join(PKL_OUT_DIR, f"history_{save_stem}.pkl")
    png_path  = os.path.join(IMG_OUT_DIR, f"curves_{save_stem}.png")
    pdf_path  = os.path.join(IMG_OUT_DIR, f"curves_{save_stem}.pdf")

    # smoke test
    print("\n[smoke] lightning.gpu per-sample on single visible GPU ...")
    xb, yb = next(iter(train_loader))
    xb = xb[:2].to(DEVICE, dtype=torch.float32)
    yb = yb[:2].to(DEVICE)
    optimizer.zero_grad(set_to_none=True)
    logits = model(xb)
    loss = criterion(logits, yb)
    loss.backward()
    optimizer.step()
    print("[smoke] PASSED. loss=", float(loss), "| diff_method=", DIFF_METHOD)

    history = {
        "epoch_train_loss": [],
        "epoch_train_acc": [],
        "epoch_val_loss": [],
        "epoch_val_acc": [],
        "final_train_macro_f1": None,
        "final_val_macro_f1": None,
        "backend": "lightning.gpu",
        "diff_method": DIFF_METHOD,
        "seed": seed,
        "save_stem": save_stem,
        "epochs_max": EPOCHS,
        "early_stop": EARLY_STOP,
        "batch_train": BATCH_T,
        "batch_val": BATCH_V,
        "n_qubits": N_QUBITS,
        "n_layers": N_LAYERS,
        "qout_dim": QOUT_DIM,
    }

    best_acc, best_state, no_improve = 0.0, None, 0

    for ep in range(1, EPOCHS + 1):
        model.train()
        train_loss_sum, train_corr, train_tot = 0.0, 0, 0

        t0 = time.time()
        for xb, yb in train_loader:
            xb = xb.to(DEVICE, dtype=torch.float32)
            yb = yb.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * yb.size(0)
            train_corr += (logits.argmax(1) == yb).sum().item()
            train_tot  += yb.size(0)

        scheduler.step()
        t1 = time.time()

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

        print(f"Epoch {ep:02d} | train {tr_loss:.4f}/{tr_acc:.3f} | "
              f"val {va_loss:.4f}/{va_acc:.3f} | best {best_acc:.3f} | "
              f"ni={no_improve} | epoch_time={t1-t0:.1f}s")

        if no_improve >= EARLY_STOP:
            print("Early stop triggered.")
            break

    # load best
    if best_state is not None:
        model.load_state_dict(best_state, strict=True)

    # final macro-F1
    final_train_f1 = eval_macro_f1(model, train_loader, n_classes)
    final_val_f1   = eval_macro_f1(model, test_loader,  n_classes)
    history["final_train_macro_f1"] = final_train_f1
    history["final_val_macro_f1"]   = final_val_f1
    history["best_val_acc"]         = float(np.max(history["epoch_val_acc"]))
    history["best_epoch"]           = int(np.argmax(history["epoch_val_acc"]) + 1)
    print(f"[FINAL] macro-F1 | train={final_train_f1:.4f} | val={final_val_f1:.4f}")
    print(f"[BEST ] val acc={history['best_val_acc']:.4f} @ epoch {history['best_epoch']}")

    # save pkl
    with open(pkl_path, "wb") as f:
        pickle.dump(history, f)
    print(f"[saved] {pkl_path}")
    print(f"[saved] {pth_path}")

    # per-run curves
    plt.figure(figsize=(6.4, 2.6))
    plt.plot(history["epoch_val_acc"], label="Val Acc")
    plt.plot(history["epoch_train_acc"], label="Train Acc", alpha=0.7)
    plt.xlabel("Epoch"); plt.ylabel("Accuracy")
    plt.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(png_path, dpi=250)
    plt.savefig(pdf_path)
    plt.close()
    print(f"[saved] {png_path}")
    print(f"[saved] {pdf_path}")

    return history

# =========================================================
# 8) main + summary (mean±std)
# =========================================================
def main():
    all_runs = []
    for seed in RUN_SEEDS:
        h = run_one_experiment(seed)
        all_runs.append(h)

    # summary pkl
    summary_path = os.path.join(PKL_OUT_DIR, f"summary_{SAVE_STEM_BASE}_multirun.pkl")

    # pad to full horizon (EPOCHS_MAX is fixed = 30 here)
    EPOCHS_MAX = 30
    epochs = np.arange(1, EPOCHS_MAX + 1)

    tr_acc_mean, tr_acc_std = summarize_runs(all_runs, "epoch_train_acc", EPOCHS_MAX)
    va_acc_mean, va_acc_std = summarize_runs(all_runs, "epoch_val_acc",   EPOCHS_MAX)

    tr_loss_mean, tr_loss_std = summarize_runs(all_runs, "epoch_train_loss", EPOCHS_MAX)
    va_loss_mean, va_loss_std = summarize_runs(all_runs, "epoch_val_loss",   EPOCHS_MAX)

    # also summarize final metrics
    final_train_f1 = np.array([r["final_train_macro_f1"] for r in all_runs], dtype=np.float64)
    final_val_f1   = np.array([r["final_val_macro_f1"]   for r in all_runs], dtype=np.float64)
    best_val_acc   = np.array([r["best_val_acc"]         for r in all_runs], dtype=np.float64)

    summary = {
        "save_stem_base": SAVE_STEM_BASE,
        "run_seeds": RUN_SEEDS,
        "n_runs": len(RUN_SEEDS),
        "epochs_max": EPOCHS_MAX,
        "train_acc_mean": tr_acc_mean,
        "train_acc_std": tr_acc_std,
        "val_acc_mean": va_acc_mean,
        "val_acc_std": va_acc_std,
        "train_loss_mean": tr_loss_mean,
        "train_loss_std": tr_loss_std,
        "val_loss_mean": va_loss_mean,
        "val_loss_std": va_loss_std,
        "final_train_macro_f1_mean": float(final_train_f1.mean()),
        "final_train_macro_f1_std":  float(final_train_f1.std(ddof=0)),
        "final_val_macro_f1_mean":   float(final_val_f1.mean()),
        "final_val_macro_f1_std":    float(final_val_f1.std(ddof=0)),
        "best_val_acc_mean":         float(best_val_acc.mean()),
        "best_val_acc_std":          float(best_val_acc.std(ddof=0)),
        "all_runs": all_runs,  # keep raw histories for later
    }

    with open(summary_path, "wb") as f:
        pickle.dump(summary, f)
    print(f"\n[summary saved] {summary_path}")

    # save mean±std figures
    acc_png = os.path.join(IMG_OUT_DIR, f"curves_{SAVE_STEM_BASE}_meanstd_acc.png")
    acc_pdf = os.path.join(IMG_OUT_DIR, f"curves_{SAVE_STEM_BASE}_meanstd_acc.pdf")
    loss_png = os.path.join(IMG_OUT_DIR, f"curves_{SAVE_STEM_BASE}_meanstd_loss.png")
    loss_pdf = os.path.join(IMG_OUT_DIR, f"curves_{SAVE_STEM_BASE}_meanstd_loss.pdf")

    # Accuracy mean±std
    plt.figure(figsize=(6.4, 2.6))
    plt.plot(epochs, va_acc_mean, label="Val Acc")
    plt.fill_between(epochs, va_acc_mean - va_acc_std, va_acc_mean + va_acc_std, alpha=0.2)
    plt.plot(epochs, tr_acc_mean, label="Train Acc", alpha=0.7)
    plt.fill_between(epochs, tr_acc_mean - tr_acc_std, tr_acc_mean + tr_acc_std, alpha=0.15)
    plt.xlabel("Epoch"); plt.ylabel("Accuracy")
    plt.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(acc_png, dpi=250)
    plt.savefig(acc_pdf)
    plt.close()
    print(f"[saved] {acc_png}")
    print(f"[saved] {acc_pdf}")

    # Loss mean±std
    plt.figure(figsize=(6.4, 2.6))
    plt.plot(epochs, va_loss_mean, label="Val Loss")
    plt.fill_between(epochs, va_loss_mean - va_loss_std, va_loss_mean + va_loss_std, alpha=0.2)
    plt.plot(epochs, tr_loss_mean, label="Train Loss", alpha=0.7)
    plt.fill_between(epochs, tr_loss_mean - tr_loss_std, tr_loss_mean + tr_loss_std, alpha=0.15)
    plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.legend(fontsize=8, loc="upper right")
    plt.tight_layout()
    plt.savefig(loss_png, dpi=250)
    plt.savefig(loss_pdf)
    plt.close()
    print(f"[saved] {loss_png}")
    print(f"[saved] {loss_pdf}")

    print("\nAll hybrid runs + summary finished.")

if __name__ == "__main__":
    main()
