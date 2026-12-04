# =========================================================
# TSRD Traffic Sign Classification (Pure CNN / TSRCNN) -- MULTI RUNS + SUMMARY
# - Per-run: save pkl/png/pdf/pth with suffix _runXX
# - Summary: mean±std curves saved to curves_<stem>_summary.(png/pdf)
#            and summary_history_<stem>.pkl
# - Keeps original training logic as much as possible
# =========================================================

import os, glob, random, math, pickle
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T

# ------------------- Output dirs -------------------
IMG_OUT_DIR = "runs/imgs"
PKL_OUT_DIR = "runs/pkls"
os.makedirs(IMG_OUT_DIR, exist_ok=True)
os.makedirs(PKL_OUT_DIR, exist_ok=True)

# ------------------- Config -------------------
SAVE_STEM_BASE = "tsrd_cnn_pure"
N_RUNS    = 5
BASE_SEED = 42

IMG_SIZE = 64
BATCH_T  = 128
BATCH_V  = 256

EPOCHS     = 60
EARLY_STOP = 12

LR = 3e-4
WD = 1e-2
TMAX = 40  # as your original
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print("Device:", DEVICE)

# --------- 0) annotation ----------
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

# --------- 1) dataset ----------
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

# --------- 2) model ----------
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

class TSRCNN(nn.Module):
    def __init__(self, n_classes):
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
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x); x = self.stage2(x); x = self.stage3(x); x = self.stage4(x)
        return self.head(x)

# --------- 3) metrics (no sklearn) ----------
@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    ys, ps = [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        logits = model(xb)
        pred = logits.argmax(1)
        ys.append(yb.detach().cpu())
        ps.append(pred.detach().cpu())
    return torch.cat(ys, dim=0), torch.cat(ps, dim=0)

@torch.no_grad()
def f1_macro_and_weighted(y_true, y_pred, n_classes):
    cm = torch.zeros((n_classes, n_classes), dtype=torch.int64)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        if 0 <= t < n_classes and 0 <= p < n_classes:
            cm[t, p] += 1

    f1s, supports = [], []
    for c in range(n_classes):
        tp = cm[c, c].item()
        fp = cm[:, c].sum().item() - tp
        fn = cm[c, :].sum().item() - tp
        support = cm[c, :].sum().item()

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        f1s.append(f1)
        supports.append(support)

    macro_f1 = float(np.mean(f1s))
    total = float(np.sum(supports)) + 1e-12
    weighted_f1 = float(np.sum([f1s[i] * supports[i] for i in range(n_classes)]) / total)
    return macro_f1, weighted_f1

# --------- 4) data (built once) ----------
train_img_root = "data/ctsdb/tsrd-train"
train_anno_dir = "data/ctsdb/TSRD-Train Annotation"
test_img_root  = "data/ctsdb/TSRD-Test"
test_anno_dir  = "data/ctsdb/TSRD-Test Annotation"

train_ann = load_tsrd_annotations(train_anno_dir)
label_map = build_label_map_from_train(train_ann)
n_classes = len(label_map)

train_ds = TSRDColorDataset(train_img_root, train_anno_dir, label_map,
                            drop_unknown=False, size=IMG_SIZE, augment=True)
test_ds  = TSRDColorDataset(test_img_root,  test_anno_dir,  label_map,
                            drop_unknown=True,  size=IMG_SIZE, augment=False)

# class imbalance sampler + CE weights (fixed across runs)
cls_count = np.zeros(n_classes, dtype=np.int64)
for _, y in train_ds:
    cls_count[y.item()] += 1

cls_weight = 1.0 / (cls_count + 1e-6)
sample_weight = np.array([cls_weight[y.item()] for _, y in train_ds], dtype=np.float64)

ce_weights = torch.tensor(1.0 / (np.log(1.02 + cls_count)), dtype=torch.float32, device=DEVICE)

# --------- helpers ----------
def pad_last(arr, target_len):
    arr = list(arr)
    if len(arr) == 0:
        return [np.nan] * target_len
    if len(arr) >= target_len:
        return arr[:target_len]
    return arr + [arr[-1]] * (target_len - len(arr))

def summarize_histories(hist_list, key, target_len):
    mat = np.array([pad_last(h[key], target_len) for h in hist_list], dtype=np.float64)
    mean = np.nanmean(mat, axis=0)
    std  = np.nanstd(mat, axis=0)
    return mean, std

# =========================================================
# RUNS
# =========================================================
all_hist_paths = []
all_histories  = []

for run_id in range(1, N_RUNS + 1):
    run_seed = BASE_SEED + run_id - 1

    print("\n" + "="*70)
    print(f"[CNN-only RUN {run_id:02d}/{N_RUNS}] seed={run_seed}")
    print("="*70)

    # reproducibility
    random.seed(run_seed); np.random.seed(run_seed); torch.manual_seed(run_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(run_seed)
    torch.backends.cudnn.benchmark = True

    # per-run output
    save_stem = f"{SAVE_STEM_BASE}_run{run_id:02d}"
    png_path  = os.path.join(IMG_OUT_DIR, f"curves_{save_stem}.png")
    pdf_path  = os.path.join(IMG_OUT_DIR, f"curves_{save_stem}.pdf")
    pkl_path  = os.path.join(PKL_OUT_DIR, f"history_{save_stem}.pkl")
    pth_path  = os.path.join(PKL_OUT_DIR, f"{save_stem}_best.pth")

    # samplers/loaders (sampler uses fixed weights; randomness via torch seed)
    sampler = WeightedRandomSampler(
        weights=torch.tensor(sample_weight),
        num_samples=len(sample_weight),
        replacement=True
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_T, sampler=sampler,
                              num_workers=2, pin_memory=True, drop_last=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_V, shuffle=False,
                              num_workers=2, pin_memory=True)

    # model/optim/sched
    model = TSRCNN(n_classes).to(DEVICE)
    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type == "cuda"))
    criterion = nn.CrossEntropyLoss(weight=ce_weights, label_smoothing=0.05)

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TMAX)

    # epoch runner
    def run_epoch(loader, train=True):
        model.train(train)
        total, correct, loss_sum = 0, 0, 0.0
        for xb, yb in loader:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)

            if train:
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=(DEVICE.type == "cuda")):
                    logits = model(xb)
                    loss = criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                with torch.no_grad():
                    logits = model(xb)
                    loss = criterion(logits, yb)

            loss_sum += loss.item() * yb.size(0)
            pred = logits.argmax(1)
            correct += (pred == yb).sum().item()
            total += yb.size(0)

        return loss_sum / max(1, total), correct / max(1, total)

    # history
    history = {
        "run_id": run_id,
        "seed": run_seed,
        "epoch_train_loss": [],
        "epoch_train_acc": [],
        "epoch_val_loss": [],
        "epoch_val_acc": [],
        "final_train_macro_f1": None,
        "final_train_weighted_f1": None,
        "final_val_macro_f1": None,
        "final_val_weighted_f1": None,
        "batch_train": BATCH_T,
        "batch_val": BATCH_V,
        "epochs_max": EPOCHS,
        "early_stop": EARLY_STOP,
    }

    best_acc, best_state, no_improve = 0.0, None, 0

    for ep in range(1, EPOCHS + 1):
        tr_loss, tr_acc = run_epoch(train_loader, train=True)
        va_loss, va_acc = run_epoch(test_loader, train=False)
        scheduler.step()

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
              f"val {va_loss:.4f}/{va_acc:.3f} | best {best_acc:.3f} | ni={no_improve}")

        if no_improve >= EARLY_STOP:
            print("Early stop triggered.")
            break

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)

    ytr_true, ytr_pred = collect_predictions(model, train_loader, DEVICE)
    yva_true, yva_pred = collect_predictions(model, test_loader,  DEVICE)

    tr_macro, tr_weighted = f1_macro_and_weighted(ytr_true, ytr_pred, n_classes)
    va_macro, va_weighted = f1_macro_and_weighted(yva_true, yva_pred, n_classes)

    history["final_train_macro_f1"] = tr_macro
    history["final_train_weighted_f1"] = tr_weighted
    history["final_val_macro_f1"] = va_macro
    history["final_val_weighted_f1"] = va_weighted
    history["best_val_acc"] = float(np.max(history["epoch_val_acc"]))
    history["best_epoch"] = int(np.argmax(history["epoch_val_acc"]) + 1)

    print(f"[FINAL] train: macro-F1={tr_macro:.4f}, weighted-F1={tr_weighted:.4f}")
    print(f"[FINAL]   val: macro-F1={va_macro:.4f}, weighted-F1={va_weighted:.4f}")
    print(f"[BEST ] val acc={history['best_val_acc']:.4f} @ epoch {history['best_epoch']}")

    with open(pkl_path, "wb") as f:
        pickle.dump(history, f)
    print(f"[saved] {pkl_path}")
    print(f"[saved] {pth_path}")

    # per-run curves
    plt.figure(figsize=(6.0, 2.4))
    plt.plot(history["epoch_val_acc"], label="Val Acc")
    plt.plot(history["epoch_train_acc"], label="Train Acc", alpha=0.7)
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(png_path, dpi=200)
    plt.savefig(pdf_path)
    plt.close()
    print(f"[saved] {png_path}")
    print(f"[saved] {pdf_path}")

    all_hist_paths.append(pkl_path)
    all_histories.append(history)

# =========================================================
# SUMMARY (mean±std)
# =========================================================
summary_stem = f"{SAVE_STEM_BASE}_summary"
summary_pkl  = os.path.join(PKL_OUT_DIR, f"summary_history_{summary_stem}.pkl")
summary_png  = os.path.join(IMG_OUT_DIR, f"curves_{summary_stem}.png")
summary_pdf  = os.path.join(IMG_OUT_DIR, f"curves_{summary_stem}.pdf")

target_len = EPOCHS  # show full horizon

val_acc_mean, val_acc_std = summarize_histories(all_histories, "epoch_val_acc", target_len)
val_loss_mean, val_loss_std = summarize_histories(all_histories, "epoch_val_loss", target_len)

train_acc_mean, train_acc_std = summarize_histories(all_histories, "epoch_train_acc", target_len)
train_loss_mean, train_loss_std = summarize_histories(all_histories, "epoch_train_loss", target_len)

summary = {
    "model": "CNN-only (TSRCNN)",
    "save_stem_base": SAVE_STEM_BASE,
    "n_runs": N_RUNS,
    "base_seed": BASE_SEED,
    "runs": all_hist_paths,
    "target_len": target_len,
    "val_acc_mean": val_acc_mean,
    "val_acc_std": val_acc_std,
    "val_loss_mean": val_loss_mean,
    "val_loss_std": val_loss_std,
    "train_acc_mean": train_acc_mean,
    "train_acc_std": train_acc_std,
    "train_loss_mean": train_loss_mean,
    "train_loss_std": train_loss_std,
}

with open(summary_pkl, "wb") as f:
    pickle.dump(summary, f)
print(f"\n[saved summary] {summary_pkl}")

# summary curves (IEEE-friendly size)
epochs = np.arange(1, target_len + 1)

plt.figure(figsize=(6.4, 2.6))
plt.plot(epochs, val_acc_mean, label="Val Acc")
plt.fill_between(epochs, val_acc_mean - val_acc_std, val_acc_mean + val_acc_std, alpha=0.2)
plt.plot(epochs, train_acc_mean, label="Train Acc", alpha=0.7)
plt.fill_between(epochs, train_acc_mean - train_acc_std, train_acc_mean + train_acc_std, alpha=0.15)
plt.xlabel("Epoch"); plt.ylabel("Accuracy")
plt.legend(fontsize=8, loc="lower right")
plt.tight_layout()
plt.savefig(summary_png, dpi=250)
plt.savefig(summary_pdf)
plt.close()
print(f"[saved summary] {summary_png}")
print(f"[saved summary] {summary_pdf}")

# (optional) loss summary figure too
summary_png2  = os.path.join(IMG_OUT_DIR, f"loss_{summary_stem}.png")
summary_pdf2  = os.path.join(IMG_OUT_DIR, f"loss_{summary_stem}.pdf")

plt.figure(figsize=(6.4, 2.6))
plt.plot(epochs, val_loss_mean, label="Val Loss")
plt.fill_between(epochs, val_loss_mean - val_loss_std, val_loss_mean + val_loss_std, alpha=0.2)
plt.plot(epochs, train_loss_mean, label="Train Loss", alpha=0.7)
plt.fill_between(epochs, train_loss_mean - train_loss_std, train_loss_mean + train_loss_std, alpha=0.15)
plt.xlabel("Epoch"); plt.ylabel("Loss")
plt.legend(fontsize=8, loc="upper right")
plt.tight_layout()
plt.savefig(summary_png2, dpi=250)
plt.savefig(summary_pdf2)
plt.close()
print(f"[saved summary] {summary_png2}")
print(f"[saved summary] {summary_pdf2}")

print("\nAll CNN-only runs + summary finished.")
