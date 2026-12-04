# =========================================================
# (iii) Baseline: TSRD CNN + Lightweight Channel Attention (SE)
# MULTI-RUN (5 runs) + SUMMARY (mean±std curves)
#
# What you get:
#  - For each seed:
#       PKL:  /runs/pkls/history_tsrd_cnn_senet_seedXX.pkl
#       PTH:  /runs/pkls/tsrd_cnn_senet_seedXX_best.pth
#       PNG:  /runs/imgs/curves_tsrd_cnn_senet_seedXX.png
#       PDF:  /runs/imgs/curves_tsrd_cnn_senet_seedXX.pdf
#  - Summary:
#       PKL:  /runs/pkls/summary_tsrd_cnn_senet_multirun.pkl
#       Mean±Std plots:
#       PNG/PDF: /runs/imgs/curves_tsrd_cnn_senet_meanstd_acc.{png,pdf}
#                /runs/imgs/curves_tsrd_cnn_senet_meanstd_loss.{png,pdf}
#
# Notes:
#  - Keeps your training logic/config the same: EPOCHS=50, EARLY_STOP=10,
#    BATCH_T=64, BATCH_V=128, default dtype float64, cuda:0
#  - Uses pad-last to align different early-stop lengths to 50 epochs for mean/std.
#
# Run:
#   python tsrd_cnn_senet_multirun_summary.py
# =========================================================

import os, glob, random, math, pickle
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

# ------------------- Output dirs you specified -------------------
IMG_OUT_DIR = "runs/imgs"
PKL_OUT_DIR = "runs/pkls"
os.makedirs(IMG_OUT_DIR, exist_ok=True)
os.makedirs(PKL_OUT_DIR, exist_ok=True)

# =========================================================
# MULTI-RUN CONFIG (edit here)
# =========================================================
RUN_SEEDS = [42, 43, 44, 45, 46]   # 5 runs
SAVE_STEM_BASE = "tsrd_cnn_senet"  # base name for files

# ------------------- Repro & Device & Dtype -------------------
torch.backends.cudnn.benchmark = True
torch.set_default_dtype(torch.float64)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("Device:", device, "| default dtype:", torch.get_default_dtype())

# =========================================================
# 0) Annotation loading + label mapping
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
# 1) Dataset (RGB, augment, unified label map)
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
# 2) SE (Squeeze-and-Excitation) block (lightweight channel attention)
# =========================================================
class SEBlock(nn.Module):
    def __init__(self, channels, r=16):
        super().__init__()
        hidden = max(4, channels // r)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        z = self.pool(x).view(b, c)
        s = self.fc(z).view(b, c, 1, 1)
        return x * s

# =========================================================
# 3) CNN backbone w/ SE (same overall backbone shape as your CNN)
# =========================================================
class ConvBlockSE(nn.Module):
    def __init__(self, in_c, out_c, k=3, p=1, se_r=16):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, k, 1, p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, k, 1, p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )
        self.se = SEBlock(out_c, r=se_r)
        self.down = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Dropout(0.15),
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.se(x)
        x = self.down(x)
        return x

class TSRCNN_Backbone_SE(nn.Module):
    def __init__(self, se_r=16):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, 1, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.stage1 = ConvBlockSE(32, 64, se_r=se_r)
        self.stage2 = ConvBlockSE(64, 128, se_r=se_r)
        self.stage3 = ConvBlockSE(128, 256, se_r=se_r)
        self.stage4 = ConvBlockSE(256, 256, se_r=se_r)
        self.gap    = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.gap(x)
        return x

# =========================================================
# 4) Classifier head
# =========================================================
class TSRCNN_SE_Classifier(nn.Module):
    def __init__(self, n_classes, se_r=16):
        super().__init__()
        self.backbone = TSRCNN_Backbone_SE(se_r=se_r)
        self.cls = nn.Sequential(
            nn.Flatten(),
            nn.BatchNorm1d(256),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        feat256 = self.backbone(x).flatten(1)
        return self.cls(feat256)

# =========================================================
# 5) Macro-F1 (computed only once at the end)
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
        xb = xb.to(device, dtype=torch.float64, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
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
        xb = xb.to(device, dtype=torch.float64, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        logits = model(xb)
        pred = logits.argmax(1)
        all_true.append(yb.detach().cpu())
        all_pred.append(pred.detach().cpu())
    all_true = torch.cat(all_true, dim=0)
    all_pred = torch.cat(all_pred, dim=0)
    return macro_f1_from_preds(all_true, all_pred, n_classes)

# =========================================================
# 6) Data paths (same as your scripts)
# =========================================================
train_img_root = "data/ctsdb/tsrd-train"
train_anno_dir = "data/ctsdb/TSRD-Train Annotation"
test_img_root  = "data/ctsdb/TSRD-Test"
test_anno_dir  = "data/ctsdb/TSRD-Test Annotation"

IMG_SIZE = 64
BATCH_T  = 64
BATCH_V  = 128

EPOCHS     = 50
EARLY_STOP = 10
SE_R       = 16  # reduction ratio

# =========================================================
# helpers
# =========================================================
def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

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
# one run
# =========================================================
def run_one(seed: int):
    print("\n" + "=" * 80)
    print(f"[RUN] seed={seed}")
    print("=" * 80)

    set_all_seeds(seed)

    # label map (rebuild each run for determinism)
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

    # class weights
    cls_count = np.zeros(n_classes, dtype=np.int64)
    for _, y in train_ds:
        cls_count[y.item()] += 1
    ce_weights = torch.tensor(1.0 / (np.log(1.02 + cls_count)),
                              dtype=torch.float64, device=device)
    criterion = nn.CrossEntropyLoss(weight=ce_weights, label_smoothing=0.05)

    # model
    model = TSRCNN_SE_Classifier(n_classes=n_classes, se_r=SE_R).to(device).double()
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # sanity pass
    xb0, _ = next(iter(train_loader))
    xb0 = xb0[:2].to(device, dtype=torch.float64, non_blocking=True)
    with torch.no_grad():
        _ = model(xb0)
    print("Sanity pass OK.")

    # per-run outputs
    save_stem = f"{SAVE_STEM_BASE}_seed{seed}"
    pth_path  = os.path.join(PKL_OUT_DIR, f"{save_stem}_best.pth")
    pkl_path  = os.path.join(PKL_OUT_DIR, f"history_{save_stem}.pkl")
    png_path  = os.path.join(IMG_OUT_DIR, f"curves_{save_stem}.png")
    pdf_path  = os.path.join(IMG_OUT_DIR, f"curves_{save_stem}.pdf")

    history = {
        "epoch_train_loss": [],
        "epoch_train_acc": [],
        "epoch_val_loss": [],
        "epoch_val_acc": [],
        "final_train_macro_f1": None,
        "final_val_macro_f1": None,
        "best_val_acc": None,
        "best_epoch": None,
        "seed": seed,
        "save_stem": save_stem,
        "epochs_max": EPOCHS,
        "early_stop": EARLY_STOP,
        "batch_train": BATCH_T,
        "batch_val": BATCH_V,
        "se_reduction_ratio": SE_R,
    }

    best_acc, best_state, no_improve = 0.0, None, 0

    for ep in range(1, EPOCHS + 1):
        model.train()
        train_loss_sum, train_corr, train_tot = 0.0, 0, 0

        for xb, yb in train_loader:
            xb = xb.to(device, dtype=torch.float64, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item() * yb.size(0)
            pred = logits.argmax(1)
            train_corr += (pred == yb).sum().item()
            train_tot  += yb.size(0)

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

        print(f"Epoch {ep:02d} | train {tr_loss:.4f}/{tr_acc:.3f} | "
              f"val {va_loss:.4f}/{va_acc:.3f} | best {best_acc:.3f} | ni={no_improve}")

        if no_improve >= EARLY_STOP:
            print("Early stop triggered.")
            break

    # load best for final F1
    if best_state is not None:
        model.load_state_dict(best_state, strict=True)

    final_train_f1 = eval_macro_f1(model, train_loader, n_classes)
    final_val_f1   = eval_macro_f1(model, test_loader,  n_classes)
    history["final_train_macro_f1"] = final_train_f1
    history["final_val_macro_f1"]   = final_val_f1
    history["best_val_acc"]         = float(np.max(history["epoch_val_acc"]))
    history["best_epoch"]           = int(np.argmax(history["epoch_val_acc"]) + 1)

    print(f"[FINAL] macro-F1 | train={final_train_f1:.4f} | val={final_val_f1:.4f}")
    print(f"[BEST ] val acc={history['best_val_acc']:.4f} @ epoch {history['best_epoch']}")

    # save per-run pkl
    with open(pkl_path, "wb") as f:
        pickle.dump(history, f)
    print(f"[saved] {pkl_path}")
    print(f"[saved] {pth_path}")

    # save per-run curves (acc+loss)
    epochs = np.arange(1, len(history["epoch_val_acc"]) + 1)

    plt.figure(figsize=(6.4, 2.6))
    plt.plot(epochs, history["epoch_val_acc"], label="Val Acc")
    plt.plot(epochs, history["epoch_train_acc"], label="Train Acc", alpha=0.7)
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
# main + summary (mean±std)
# =========================================================
def main():
    all_runs = []
    for seed in RUN_SEEDS:
        h = run_one(seed)
        all_runs.append(h)

    # summarize to 50 epochs (pad-last)
    epochs = np.arange(1, EPOCHS + 1)

    tr_acc_mean, tr_acc_std = summarize_runs(all_runs, "epoch_train_acc", EPOCHS)
    va_acc_mean, va_acc_std = summarize_runs(all_runs, "epoch_val_acc",   EPOCHS)

    tr_loss_mean, tr_loss_std = summarize_runs(all_runs, "epoch_train_loss", EPOCHS)
    va_loss_mean, va_loss_std = summarize_runs(all_runs, "epoch_val_loss",   EPOCHS)

    final_train_f1 = np.array([r["final_train_macro_f1"] for r in all_runs], dtype=np.float64)
    final_val_f1   = np.array([r["final_val_macro_f1"]   for r in all_runs], dtype=np.float64)
    best_val_acc   = np.array([r["best_val_acc"]         for r in all_runs], dtype=np.float64)

    summary = {
        "save_stem_base": SAVE_STEM_BASE,
        "run_seeds": RUN_SEEDS,
        "n_runs": len(RUN_SEEDS),
        "epochs_max": EPOCHS,
        "early_stop": EARLY_STOP,
        "batch_train": BATCH_T,
        "batch_val": BATCH_V,
        "se_reduction_ratio": SE_R,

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

        "all_runs": all_runs,  # keep raw histories
    }

    summary_path = os.path.join(PKL_OUT_DIR, f"summary_{SAVE_STEM_BASE}_multirun.pkl")
    with open(summary_path, "wb") as f:
        pickle.dump(summary, f)
    print(f"\n[summary saved] {summary_path}")

    # mean±std plots
    acc_png  = os.path.join(IMG_OUT_DIR, f"curves_{SAVE_STEM_BASE}_meanstd_acc.png")
    acc_pdf  = os.path.join(IMG_OUT_DIR, f"curves_{SAVE_STEM_BASE}_meanstd_acc.pdf")
    loss_png = os.path.join(IMG_OUT_DIR, f"curves_{SAVE_STEM_BASE}_meanstd_loss.png")
    loss_pdf = os.path.join(IMG_OUT_DIR, f"curves_{SAVE_STEM_BASE}_meanstd_loss.pdf")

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

    print("\nAll SENet runs + summary finished.")

if __name__ == "__main__":
    main()
