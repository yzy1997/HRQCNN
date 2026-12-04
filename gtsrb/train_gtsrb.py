# Classical baselines (CNN, CNN + MLP, CNN + SENet):
#   python train_gtsrb.py --cache_root data/GTSRB_cache_64 --gpu 0 --epochs 30 \
#       --batch_size 256 --models cnn cnn_mlp cnn_se
# HRQCNN (quantum branch):
#   python train_gtsrb.py --cache_root data/GTSRB_cache_64 --gpu 0 --epochs 30 \
#       --batch_size 64 --models cnn_quantum_v2

import os
import json
import pickle
import random
import argparse
from copy import deepcopy
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score, confusion_matrix
from torchvision import transforms

try:
    import pennylane as qml
    HAS_QML = True
except Exception:
    qml = None
    HAS_QML = False


# =========================================================
# utils
# =========================================================
def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_pickle(obj, path: str):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def save_json(obj, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def count_trainable_params(module):
    if module is None:
        return 0
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def compute_acc_and_f1(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    acc = float((y_true == y_pred).mean()) if len(y_true) > 0 else 0.0
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0)) if len(y_true) > 0 else 0.0
    return acc, macro_f1


def build_ce_weight_from_labels(labels, n_classes, device):
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=n_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (n_classes * counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


# =========================================================
# cache loading
# =========================================================
def load_cached_meta(cache_root):
    cache_root = os.path.abspath(cache_root)
    meta_dir = os.path.join(cache_root, "meta")
    train_pkl = os.path.join(meta_dir, "samples_train.pkl")
    test_pkl = os.path.join(meta_dir, "samples_test.pkl")
    label_json = os.path.join(meta_dir, "label_map.json")
    info_json = os.path.join(meta_dir, "info.json")

    if not os.path.isfile(train_pkl):
        raise FileNotFoundError(f"Missing cached train meta: {train_pkl}")
    if not os.path.isfile(test_pkl):
        raise FileNotFoundError(f"Missing cached test meta: {test_pkl}")

    with open(train_pkl, "rb") as f:
        train_raw = pickle.load(f)
    with open(test_pkl, "rb") as f:
        test_raw = pickle.load(f)

    label_map = None
    if os.path.isfile(label_json):
        with open(label_json, "r", encoding="utf-8") as f:
            label_map = json.load(f)

    info = None
    if os.path.isfile(info_json):
        with open(info_json, "r", encoding="utf-8") as f:
            info = json.load(f)

    train_raw = [(p, int(y)) for (p, y) in train_raw if os.path.isfile(p)]
    test_raw = [(p, int(y)) for (p, y) in test_raw if os.path.isfile(p)]

    return train_raw, test_raw, label_map, info


def infer_train_track_id_from_cached_path(path, orig_label):
    """
    pre_processing.py saved train file as:
      {orig_label:05d}_{XXXXX}_{YYYYY}.png

    So we can recover track = XXXXX.
    """
    stem = os.path.splitext(os.path.basename(path))[0]
    parts = stem.split("_")

    if len(parts) >= 3:
        track = parts[1]
        return f"{orig_label}_{track}"
    return f"{orig_label}_{stem}"


def build_samples_from_cache(train_raw, test_raw, selected_classes=None, label_map=None):
    selected_classes = None if selected_classes is None else set(int(x) for x in selected_classes)

    train_filtered = []
    test_filtered = []

    for p, y in train_raw:
        if selected_classes is not None and y not in selected_classes:
            continue
        train_filtered.append({
            "path": p,
            "orig_label": int(y),
            "track_id": infer_train_track_id_from_cached_path(p, int(y)),
        })

    for p, y in test_raw:
        if selected_classes is not None and y not in selected_classes:
            continue
        test_filtered.append({
            "path": p,
            "orig_label": int(y),
            "track_id": os.path.splitext(os.path.basename(p))[0],
        })

    if label_map is not None:
        try:
            orig_classes = sorted(set(int(v) for v in label_map.values()))
            if selected_classes is not None:
                orig_classes = [c for c in orig_classes if c in selected_classes]
            # skip classes that are in label_map but missing from the cache
            present = set(s["orig_label"] for s in train_filtered) | set(s["orig_label"] for s in test_filtered)
            orig_classes = [c for c in orig_classes if c in present]
        except Exception:
            orig_classes = sorted(set(s["orig_label"] for s in train_filtered) | set(s["orig_label"] for s in test_filtered))
    else:
        orig_classes = sorted(set(s["orig_label"] for s in train_filtered) | set(s["orig_label"] for s in test_filtered))

    class_to_idx = {c: i for i, c in enumerate(orig_classes)}
    idx_to_class = {i: c for c, i in class_to_idx.items()}
    class_names = [f"{c:02d}" for c in orig_classes]

    train_samples = []
    test_samples = []

    for s in train_filtered:
        if s["orig_label"] not in class_to_idx:
            continue
        t = dict(s)
        t["label"] = class_to_idx[s["orig_label"]]
        train_samples.append(t)

    for s in test_filtered:
        if s["orig_label"] not in class_to_idx:
            continue
        t = dict(s)
        t["label"] = class_to_idx[s["orig_label"]]
        test_samples.append(t)

    return train_samples, test_samples, orig_classes, class_to_idx, idx_to_class, class_names


# =========================================================
# split
# =========================================================
def split_train_val_by_track(samples, val_ratio=0.10, seed=42):
    rng = random.Random(seed)
    by_label_track = defaultdict(lambda: defaultdict(list))
    for s in samples:
        by_label_track[s["label"]][s["track_id"]].append(s)

    train_split, val_split = [], []

    for label in sorted(by_label_track.keys()):
        track_dict = by_label_track[label]
        tracks = list(track_dict.keys())
        rng.shuffle(tracks)

        total_count = sum(len(track_dict[t]) for t in tracks)
        target_val = int(round(total_count * val_ratio))

        if len(tracks) <= 1 or target_val <= 0:
            for t in tracks:
                train_split.extend(track_dict[t])
            continue

        val_tracks = []
        val_count = 0
        for t in tracks:
            remaining_after_pick = len(tracks) - (len(val_tracks) + 1)
            if remaining_after_pick < 1:
                break
            if val_count < target_val:
                val_tracks.append(t)
                val_count += len(track_dict[t])

        if len(val_tracks) == 0:
            val_tracks = [tracks[0]]

        val_track_set = set(val_tracks)
        for t in tracks:
            if t in val_track_set:
                val_split.extend(track_dict[t])
            else:
                train_split.extend(track_dict[t])

    return train_split, val_split


def cap_samples_per_class(samples, max_per_class=None, seed=42):
    if max_per_class is None:
        return list(samples)

    rng = random.Random(seed)
    grouped = defaultdict(list)
    for s in samples:
        grouped[s["label"]].append(s)

    out = []
    for label in sorted(grouped.keys()):
        curr = grouped[label]
        if len(curr) > max_per_class:
            rng.shuffle(curr)
            curr = curr[:max_per_class]
        out.extend(curr)
    return out


def print_split_stats(samples, title, idx_to_class):
    counts = defaultdict(int)
    for s in samples:
        counts[s["label"]] += 1

    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)
    print(f"{'Mapped':<10} {'OrigClass':<12} {'Count':<10}")
    print("-" * 100)
    for label in sorted(counts.keys()):
        print(f"{label:<10} {idx_to_class[label]:<12} {counts[label]:<10}")
    print("=" * 100)
    print(f"Total: {len(samples)}")


# =========================================================
# dataset
# =========================================================
class CachedImageDataset(torch.utils.data.Dataset):
    def __init__(self, samples, img_size=64, augment=False):
        self.samples = samples

        if augment:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.RandomRotation(10),
                transforms.RandomAffine(
                    degrees=0,
                    translate=(0.06, 0.06),
                    scale=(0.95, 1.05),
                ),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        img = Image.open(s["path"]).convert("RGB")
        img = self.transform(img)
        label = int(s["label"])
        return img, label


def make_loader(dataset, batch_size, shuffle, num_workers):
    loader_kwargs = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
        drop_last=False,
    )
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 2

    return torch.utils.data.DataLoader(dataset, **loader_kwargs)


# =========================================================
# plots
# =========================================================
def plot_history(history, path):
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(15, 4.8))

    plt.subplot(1, 3, 1)
    plt.plot(epochs, history["train_loss"], label="train_loss")
    plt.plot(epochs, history["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(1, 3, 2)
    plt.plot(epochs, history["train_acc"], label="train_acc")
    plt.plot(epochs, history["val_acc"], label="val_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(1, 3, 3)
    plt.plot(epochs, history["train_macro_f1"], label="train_macro_f1")
    plt.plot(epochs, history["val_macro_f1"], label="val_macro_f1")
    plt.xlabel("Epoch")
    plt.ylabel("Macro-F1")
    plt.title("Macro-F1")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close()


def plot_overall_comparison(all_results, path):
    model_names = list(all_results.keys())
    accs = [all_results[m]["test_acc"] for m in model_names]
    f1s = [all_results[m]["test_macro_f1"] for m in model_names]

    x = np.arange(len(model_names))
    w = 0.35

    plt.figure(figsize=(10, 5))
    plt.bar(x - w / 2, accs, width=w, label="Test Acc")
    plt.bar(x + w / 2, f1s, width=w, label="Test Macro-F1")
    plt.xticks(x, model_names, rotation=15)
    plt.ylim(0, 1.0)
    plt.ylabel("Score")
    plt.title("GTSRB comparison (cached)")
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=220, bbox_inches="tight")
    plt.close()


# =========================================================
# model blocks
# =========================================================
class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, k=3, p=1, dropout=0.15):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, k, 1, p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_c, out_c, k, 1, p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(2),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.block(x)


class TSRCNNBackbone(nn.Module):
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
        self.gap = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.gap(x)
        return x.flatten(1)


class SharedBottleneckProjector(nn.Module):
    def __init__(self, in_dim=256, hidden_dim=32, out_dim=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return torch.tanh(self.net(x)) * np.pi


class ZeroBranch(nn.Module):
    def __init__(self, out_dim=12):
        super().__init__()
        self._out_dim = out_dim

    @property
    def out_dim(self):
        return self._out_dim

    def forward(self, x):
        return torch.zeros(x.size(0), self._out_dim, device=x.device, dtype=x.dtype)


class MLPBranch(nn.Module):
    def __init__(self, in_dim=4, hidden_dim=16, out_dim=12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim, out_dim),
        )

    @property
    def out_dim(self):
        return self.net[-1].out_features

    def forward(self, x):
        return self.net(x)


class SEBranch(nn.Module):
    def __init__(self, in_dim=4, reduction=2, out_dim=12):
        super().__init__()
        hidden = max(2, in_dim // reduction)
        self.gate = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, in_dim),
            nn.Sigmoid(),
        )
        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(0.10),
        )

    @property
    def out_dim(self):
        return self.proj[0].out_features

    def forward(self, x):
        w = self.gate(x)
        x = x * w
        return self.proj(x)


def make_quantum_device(n_qubits, use_gpu_qsim=False):
    if not HAS_QML:
        raise ImportError("PennyLane is not installed, but quantum model was requested.")

    if use_gpu_qsim:
        try:
            print("[Quantum] Using lightning.gpu")
            return qml.device("lightning.gpu", wires=n_qubits)
        except Exception as e:
            print(f"[Quantum] lightning.gpu unavailable: {e}")

    try:
        print("[Quantum] Using lightning.qubit")
        return qml.device("lightning.qubit", wires=n_qubits)
    except Exception as e:
        print(f"[Quantum] lightning.qubit unavailable: {e}")

    print("[Quantum] Falling back to default.qubit")
    return qml.device("default.qubit", wires=n_qubits)


class QuantumBranch(nn.Module):
    def __init__(self, n_qubits=4, n_layers=3, measure_mode="ZXZ", use_gpu_qsim=False):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.measure_mode = measure_mode
        self.wires = list(range(n_qubits))
        self.dev = make_quantum_device(n_qubits, use_gpu_qsim=use_gpu_qsim)

        weight_shapes = {"weights": (n_layers, n_qubits, 3)}

        @qml.qnode(self.dev, interface="torch", diff_method="best")
        def circuit(inputs, weights):
            for l in range(n_layers):
                qml.AngleEmbedding(inputs, wires=self.wires, rotation="Y")

                for q in self.wires:
                    qml.Rot(
                        weights[l, q, 0],
                        weights[l, q, 1],
                        weights[l, q, 2],
                        wires=q,
                    )

                for q in range(n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])
                qml.CNOT(wires=[n_qubits - 1, 0])

            obs = []
            for m in self.measure_mode:
                if m == "Z":
                    obs.extend([qml.expval(qml.PauliZ(q)) for q in self.wires])
                elif m == "X":
                    obs.extend([qml.expval(qml.PauliX(q)) for q in self.wires])
                else:
                    raise ValueError(f"Unsupported measurement symbol: {m}")
            return obs

        self.qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)

    @property
    def out_dim(self):
        return len(self.measure_mode) * self.n_qubits

    @property
    def param_count(self):
        return self.n_layers * self.n_qubits * 3

    def forward(self, x):
        q_device = next(self.qlayer.parameters()).device
        x_q = x.to(q_device)
        out_q = self.qlayer(x_q)
        return out_q.to(x.device)


# =========================================================
# classical fair model
# =========================================================
class TrueFusionComparisonModel(nn.Module):
    def __init__(
        self,
        n_classes,
        model_type="cnn",
        backbone_feat_dim=256,
        bottleneck_hidden=32,
        bottleneck_dim=4,
        branch_out_dim=12,
    ):
        super().__init__()
        self.model_type = model_type
        self.backbone = TSRCNNBackbone()

        if model_type == "cnn":
            self.to_branch = None
            self.branch = ZeroBranch(out_dim=branch_out_dim)
        elif model_type == "cnn_mlp":
            self.to_branch = SharedBottleneckProjector(
                in_dim=backbone_feat_dim,
                hidden_dim=bottleneck_hidden,
                out_dim=bottleneck_dim,
            )
            self.branch = MLPBranch(in_dim=bottleneck_dim, hidden_dim=16, out_dim=branch_out_dim)
        elif model_type == "cnn_se":
            self.to_branch = SharedBottleneckProjector(
                in_dim=backbone_feat_dim,
                hidden_dim=bottleneck_hidden,
                out_dim=bottleneck_dim,
            )
            self.branch = SEBranch(in_dim=bottleneck_dim, reduction=2, out_dim=branch_out_dim)
        else:
            raise ValueError(f"Unknown classical model_type: {model_type}")

        fusion_dim = backbone_feat_dim + self.branch.out_dim
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(fusion_dim),
            nn.Linear(fusion_dim, 256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, n_classes),
        )

    def forward_features(self, x):
        feat = self.backbone(x)
        if self.to_branch is None:
            z = None
            branch_feat = self.branch(feat)
        else:
            z = self.to_branch(feat)
            branch_feat = self.branch(z)

        fused = torch.cat([feat, branch_feat], dim=1)
        return {
            "feat": feat,
            "z": z,
            "branch_feat": branch_feat,
            "fused": fused,
        }

    def forward(self, x):
        feats = self.forward_features(x)
        return self.classifier(feats["fused"])


# =========================================================
# enhanced quantum v2
# =========================================================
class QuantumTrueFusionV2(nn.Module):
    def __init__(
        self,
        n_classes,
        backbone_feat_dim=256,
        bottleneck_hidden=32,
        bottleneck_dim=4,
        n_qubits=4,
        n_q_layers=3,
        measure_mode="ZXZ",
        use_gpu_qsim=False,
    ):
        super().__init__()
        q_out_dim = len(measure_mode) * n_qubits

        self.backbone = TSRCNNBackbone()
        self.to_branch = SharedBottleneckProjector(
            in_dim=backbone_feat_dim,
            hidden_dim=bottleneck_hidden,
            out_dim=bottleneck_dim,
        )
        self.branch = QuantumBranch(
            n_qubits=n_qubits,
            n_layers=n_q_layers,
            measure_mode=measure_mode,
            use_gpu_qsim=use_gpu_qsim,
        )

        self.feat_norm = nn.LayerNorm(backbone_feat_dim)
        self.q_norm = nn.LayerNorm(q_out_dim)

        self.q_post = nn.Sequential(
            nn.Linear(q_out_dim, q_out_dim),
            nn.GELU(),
            nn.Dropout(0.10),
        )

        self.q_scale = nn.Parameter(torch.tensor(1.0))

        fusion_dim = backbone_feat_dim + q_out_dim
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(fusion_dim),
            nn.Linear(fusion_dim, 256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, n_classes),
        )

    def forward_features(self, x):
        feat = self.backbone(x)
        z = self.to_branch(feat)
        q_feat = self.branch(z)

        feat = self.feat_norm(feat)
        q_feat = self.q_norm(q_feat)
        q_feat = self.q_post(q_feat)

        fused = torch.cat([feat, self.q_scale * q_feat], dim=1)
        return {
            "feat": feat,
            "z": z,
            "q_feat": q_feat,
            "fused": fused,
        }

    def forward(self, x):
        feats = self.forward_features(x)
        return self.classifier(feats["fused"])


# =========================================================
# optimizer
# =========================================================
def build_generic_optimizer(model, lr, wd):
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)


def build_quantum_v2_optimizer(model, lr, wd):
    return torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": lr},
            {"params": model.to_branch.parameters(), "lr": lr * 1.25},
            {"params": model.branch.parameters(), "lr": lr * 1.5},
            {"params": model.feat_norm.parameters(), "lr": lr},
            {"params": model.q_norm.parameters(), "lr": lr},
            {"params": model.q_post.parameters(), "lr": lr},
            {"params": [model.q_scale], "lr": lr},
            {"params": model.classifier.parameters(), "lr": lr},
        ],
        weight_decay=wd,
    )


# =========================================================
# train / eval
# =========================================================
def run_one_epoch(model, loader, criterion, optimizer, device, train=True, use_amp=False, scaler=None):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    y_true_all = []
    y_pred_all = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True).float()
        labels = labels.to(device, non_blocking=True).long()

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            if use_amp:
                with torch.amp.autocast("cuda"):
                    logits = model(images)
                    loss = criterion(logits, labels)
            else:
                logits = model(images)
                loss = criterion(logits, labels)

            if train:
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)

        y_true_all.extend(labels.detach().cpu().numpy().tolist())
        y_pred_all.extend(preds.detach().cpu().numpy().tolist())

    avg_loss = total_loss / len(loader.dataset)
    acc, macro_f1 = compute_acc_and_f1(y_true_all, y_pred_all)
    return avg_loss, acc, macro_f1


@torch.no_grad()
def evaluate_test(model, loader, criterion, device, n_classes, idx_to_class, use_amp=False):
    model.eval()

    total_loss = 0.0
    y_true_all = []
    y_pred_all = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True).float()
        labels = labels.to(device, non_blocking=True).long()

        if use_amp:
            with torch.cuda.amp.autocast():
                logits = model(images)
                loss = criterion(logits, labels)
        else:
            logits = model(images)
            loss = criterion(logits, labels)

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)

        y_true_all.extend(labels.detach().cpu().numpy().tolist())
        y_pred_all.extend(preds.detach().cpu().numpy().tolist())

    avg_loss = total_loss / len(loader.dataset)
    acc, macro_f1 = compute_acc_and_f1(y_true_all, y_pred_all)

    labels_range = list(range(n_classes))
    cm = confusion_matrix(y_true_all, y_pred_all, labels=labels_range)
    per_class_f1 = f1_score(
        y_true_all,
        y_pred_all,
        average=None,
        labels=labels_range,
        zero_division=0,
    )
    support = cm.sum(axis=1)
    per_class_acc = np.divide(
        np.diag(cm),
        np.maximum(support, 1),
        dtype=np.float64,
    )

    per_class_rows = []
    for i in labels_range:
        per_class_rows.append({
            "mapped_label": int(i),
            "orig_class": int(idx_to_class[i]),
            "support": int(support[i]),
            "acc": float(per_class_acc[i]),
            "f1": float(per_class_f1[i]),
        })

    return {
        "loss": float(avg_loss),
        "acc": float(acc),
        "macro_f1": float(macro_f1),
        "y_true": y_true_all,
        "y_pred": y_pred_all,
        "y_true_orig": [int(idx_to_class[y]) for y in y_true_all],
        "y_pred_orig": [int(idx_to_class[y]) for y in y_pred_all],
        "confusion_matrix": cm.tolist(),
        "per_class_rows": per_class_rows,
    }


def train_model(model, train_loader, val_loader, criterion, device, epochs, lr, wd, early_stop, model_type, use_amp):
    if model_type == "cnn_quantum_v2":
        optimizer = build_quantum_v2_optimizer(model, lr=lr, wd=wd)
        history = {
            "train_loss": [],
            "train_acc": [],
            "train_macro_f1": [],
            "val_loss": [],
            "val_acc": [],
            "val_macro_f1": [],
            "lr_backbone": [],
            "lr_to_branch": [],
            "lr_quantum": [],
            "q_scale": [],
        }
        amp_enabled = False
    else:
        optimizer = build_generic_optimizer(model, lr=lr, wd=wd)
        history = {
            "train_loss": [],
            "train_acc": [],
            "train_macro_f1": [],
            "val_loss": [],
            "val_acc": [],
            "val_macro_f1": [],
            "lr": [],
        }
        amp_enabled = bool(use_amp and device.type == "cuda")

    scaler = torch.amp.GradScaler('cuda', enabled=amp_enabled)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_state = None
    best_val_f1 = -1.0
    best_epoch = -1
    wait = 0

    for epoch in range(1, epochs + 1):
        train_loss, train_acc, train_f1 = run_one_epoch(
            model, train_loader, criterion, optimizer, device,
            train=True, use_amp=amp_enabled, scaler=scaler
        )
        val_loss, val_acc, val_f1 = run_one_epoch(
            model, val_loader, criterion, optimizer=None, device=device,
            train=False, use_amp=amp_enabled, scaler=None
        )

        scheduler.step()

        history["train_loss"].append(float(train_loss))
        history["train_acc"].append(float(train_acc))
        history["train_macro_f1"].append(float(train_f1))
        history["val_loss"].append(float(val_loss))
        history["val_acc"].append(float(val_acc))
        history["val_macro_f1"].append(float(val_f1))

        if model_type == "cnn_quantum_v2":
            history["lr_backbone"].append(float(optimizer.param_groups[0]["lr"]))
            history["lr_to_branch"].append(float(optimizer.param_groups[1]["lr"]))
            history["lr_quantum"].append(float(optimizer.param_groups[2]["lr"]))
            history["q_scale"].append(float(model.q_scale.detach().cpu()))

            print(
                f"Epoch [{epoch:02d}/{epochs}] | "
                f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, train_f1={train_f1:.4f} | "
                f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}, val_f1={val_f1:.4f} | "
                f"q_scale={float(model.q_scale.detach().cpu()):.4f}"
            )
        else:
            history["lr"].append(float(optimizer.param_groups[0]["lr"]))
            print(
                f"Epoch [{epoch:02d}/{epochs}] | "
                f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, train_f1={train_f1:.4f} | "
                f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}, val_f1={val_f1:.4f}"
            )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= early_stop:
                print(f"[Early Stop] no val_f1 improvement for {early_stop} epochs.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history, best_epoch, best_val_f1, amp_enabled


# =========================================================
# run single model
# =========================================================
def run_single_model(
    model_type,
    train_loader,
    val_loader,
    test_loader,
    criterion,
    device,
    run_root,
    cfg,
    idx_to_class,
    class_names,
):
    model_root = os.path.join(run_root, model_type)
    fig_dir = os.path.join(model_root, "figures")
    pkl_dir = os.path.join(model_root, "pkl")
    ckpt_dir = os.path.join(model_root, "checkpoints")
    ensure_dir(model_root)
    ensure_dir(fig_dir)
    ensure_dir(pkl_dir)
    ensure_dir(ckpt_dir)

    if model_type == "cnn_quantum_v2":
        model = QuantumTrueFusionV2(
            n_classes=cfg["n_classes"],
            backbone_feat_dim=cfg["backbone_feat_dim"],
            bottleneck_hidden=cfg["bottleneck_hidden"],
            bottleneck_dim=cfg["bottleneck_dim"],
            n_qubits=cfg["n_qubits"],
            n_q_layers=cfg["n_q_layers"],
            measure_mode=cfg["measure_mode"],
            use_gpu_qsim=cfg["use_gpu_qsim"],
        ).to(device)

        if not cfg["use_gpu_qsim"]:
            model.branch.to("cpu")

        total_params = count_trainable_params(model)
        backbone_params = count_trainable_params(model.backbone)
        to_branch_params = count_trainable_params(model.to_branch)
        branch_params = count_trainable_params(model.branch)
        feat_norm_params = count_trainable_params(model.feat_norm)
        q_norm_params = count_trainable_params(model.q_norm)
        q_post_params = count_trainable_params(model.q_post)
        classifier_params = count_trainable_params(model.classifier)

        print("\n" + "=" * 100)
        print(f"Training model: {model_type}")
        print(f"Model device       : {next(model.parameters()).device}")
        print(f"Backbone params    : {backbone_params:,}")
        print(f"to_branch params   : {to_branch_params:,}")
        print(f"Quantum params     : {model.branch.param_count}")
        print(f"feat_norm params   : {feat_norm_params:,}")
        print(f"q_norm params      : {q_norm_params:,}")
        print(f"q_post params      : {q_post_params:,}")
        print(f"Classifier params  : {classifier_params:,}")
        print(f"Total params       : {total_params:,}")
        print("=" * 100)

        model, history, best_epoch, best_val_f1, amp_enabled = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            epochs=cfg["epochs"],
            lr=cfg["lr"],
            wd=cfg["wd"],
            early_stop=cfg["early_stop"],
            model_type=model_type,
            use_amp=cfg["use_amp"],
        )

        test_out = evaluate_test(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
            n_classes=cfg["n_classes"],
            idx_to_class=idx_to_class,
            use_amp=amp_enabled,
        )

        summary = {
            "model_type": model_type,
            "class_names": class_names,
            "n_classes": cfg["n_classes"],
            "img_size": cfg["img_size"],
            "best_epoch": best_epoch,
            "best_val_macro_f1": float(best_val_f1),
            "test_loss": test_out["loss"],
            "test_acc": test_out["acc"],
            "test_macro_f1": test_out["macro_f1"],
            "y_true": test_out["y_true"],
            "y_pred": test_out["y_pred"],
            "y_true_orig": test_out["y_true_orig"],
            "y_pred_orig": test_out["y_pred_orig"],
            "confusion_matrix": test_out["confusion_matrix"],
            "per_class_rows": test_out["per_class_rows"],
            "total_params": int(total_params),
            "backbone_params": int(backbone_params),
            "to_branch_params": int(to_branch_params),
            "branch_params": int(branch_params),
            "feat_norm_params": int(feat_norm_params),
            "q_norm_params": int(q_norm_params),
            "q_post_params": int(q_post_params),
            "classifier_params": int(classifier_params),
            "n_qubits": cfg["n_qubits"],
            "n_q_layers": cfg["n_q_layers"],
            "measure_mode": cfg["measure_mode"],
            "final_q_scale": float(model.q_scale.detach().cpu()),
            "amp_enabled": bool(amp_enabled),
        }

    else:
        model = TrueFusionComparisonModel(
            n_classes=cfg["n_classes"],
            model_type=model_type,
            backbone_feat_dim=cfg["backbone_feat_dim"],
            bottleneck_hidden=cfg["bottleneck_hidden"],
            bottleneck_dim=cfg["bottleneck_dim"],
            branch_out_dim=cfg["branch_out_dim"],
        ).to(device)

        total_params = count_trainable_params(model)
        backbone_params = count_trainable_params(model.backbone)
        to_branch_params = count_trainable_params(model.to_branch)
        branch_params = count_trainable_params(model.branch)
        classifier_params = count_trainable_params(model.classifier)

        print("\n" + "=" * 100)
        print(f"Training model: {model_type}")
        print(f"Model device      : {next(model.parameters()).device}")
        print(f"Backbone params   : {backbone_params:,}")
        print(f"to_branch params  : {to_branch_params:,}")
        print(f"Branch params     : {branch_params:,}")
        print(f"Classifier params : {classifier_params:,}")
        print(f"Total params      : {total_params:,}")
        print("=" * 100)

        model, history, best_epoch, best_val_f1, amp_enabled = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            epochs=cfg["epochs"],
            lr=cfg["lr"],
            wd=cfg["wd"],
            early_stop=cfg["early_stop"],
            model_type=model_type,
            use_amp=cfg["use_amp"],
        )

        test_out = evaluate_test(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
            n_classes=cfg["n_classes"],
            idx_to_class=idx_to_class,
            use_amp=amp_enabled,
        )

        summary = {
            "model_type": model_type,
            "class_names": class_names,
            "n_classes": cfg["n_classes"],
            "img_size": cfg["img_size"],
            "best_epoch": best_epoch,
            "best_val_macro_f1": float(best_val_f1),
            "test_loss": test_out["loss"],
            "test_acc": test_out["acc"],
            "test_macro_f1": test_out["macro_f1"],
            "y_true": test_out["y_true"],
            "y_pred": test_out["y_pred"],
            "y_true_orig": test_out["y_true_orig"],
            "y_pred_orig": test_out["y_pred_orig"],
            "confusion_matrix": test_out["confusion_matrix"],
            "per_class_rows": test_out["per_class_rows"],
            "total_params": int(total_params),
            "backbone_params": int(backbone_params),
            "to_branch_params": int(to_branch_params),
            "branch_params": int(branch_params),
            "classifier_params": int(classifier_params),
            "amp_enabled": bool(amp_enabled),
        }

    print("\n" + "#" * 100)
    print(f"Final Test Result | {model_type}")
    print("#" * 100)
    print(
        f"test_acc={test_out['acc']:.4f}, "
        f"test_macro_f1={test_out['macro_f1']:.4f}, "
        f"test_loss={test_out['loss']:.4f}"
    )

    history_path = os.path.join(pkl_dir, "history.pkl")
    summary_path = os.path.join(pkl_dir, "summary.pkl")
    summary_json_path = os.path.join(pkl_dir, "summary.json")
    ckpt_path = os.path.join(ckpt_dir, "best_model.pt")
    curve_path = os.path.join(fig_dir, "training_curve.png")

    save_pickle(history, history_path)
    save_pickle(summary, summary_path)
    save_json(summary, summary_json_path)
    torch.save(model.state_dict(), ckpt_path)
    plot_history(history, curve_path)

    print(f"Saved history -> {history_path}")
    print(f"Saved summary -> {summary_path}")
    print(f"Saved summary -> {summary_json_path}")
    print(f"Saved ckpt    -> {ckpt_path}")
    print(f"Saved curve   -> {curve_path}")

    return summary


# =========================================================
# main
# =========================================================
def main():
    parser = argparse.ArgumentParser(
        "GTSRB cached comparison: CNN / CNN+MLP / CNN+SE / CNN+QuantumTrueFusionV2"
    )
    parser.add_argument(
        "--cache_root",
        type=str,
        default="data/GTSRB_cache_64",
        help="Root folder produced by pre_processing.py",
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--img_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--wd", type=float, default=1e-2)
    parser.add_argument("--val_ratio", type=float, default=0.10)
    parser.add_argument("--label_smooth", type=float, default=0.03)
    parser.add_argument("--early_stop", type=int, default=10)
    parser.add_argument("--output_root", type=str, default="runs_gtsrb_cached_true_fusion_v2_comparison")
    parser.add_argument("--max_train_per_class", type=int, default=None)
    parser.add_argument("--use_gpu_qsim", action="store_true")
    parser.add_argument("--no_amp", action="store_true", help="Disable AMP for classical models.")
    parser.add_argument(
        "--selected_classes",
        nargs="*",
        type=int,
        default=None,
        help="Optional subset of original GTSRB class IDs.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        choices=["cnn", "cnn_mlp", "cnn_se", "cnn_quantum_v2"],
        help="Models to run.",
    )
    args = parser.parse_args()

    set_all_seeds(args.seed)

    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        device = torch.device(f"cuda:{args.gpu}")
        torch.backends.cudnn.benchmark = True
        if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
            torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        device = torch.device("cpu")

    print("torch.cuda.is_available() =", torch.cuda.is_available())
    print("device =", device)
    if torch.cuda.is_available():
        print("current cuda device =", torch.cuda.current_device())
        print("device name =", torch.cuda.get_device_name(args.gpu))

    if args.models is None:
        if HAS_QML:
            model_types = ["cnn", "cnn_mlp", "cnn_se", "cnn_quantum_v2"]
        else:
            model_types = ["cnn", "cnn_mlp", "cnn_se"]
    else:
        model_types = list(args.models)

    if "cnn_quantum_v2" in model_types and not HAS_QML:
        raise ImportError("cnn_quantum_v2 was requested but PennyLane is not installed.")

    print("\n" + "=" * 100)
    print("Loading cached GTSRB ...")
    print("=" * 100)
    train_raw, test_raw, label_map, info = load_cached_meta(args.cache_root)
    print(f"cache_root      : {os.path.abspath(args.cache_root)}")
    print(f"cached train raw: {len(train_raw)}")
    print(f"cached test raw : {len(test_raw)}")
    if info is not None:
        print(f"cache info      : {info}")

    train_samples, test_samples, orig_classes, class_to_idx, idx_to_class, class_names = build_samples_from_cache(
        train_raw=train_raw,
        test_raw=test_raw,
        selected_classes=args.selected_classes,
        label_map=label_map,
    )

    train_split, val_split = split_train_val_by_track(
        train_samples,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    train_split = cap_samples_per_class(
        train_split,
        max_per_class=args.max_train_per_class,
        seed=args.seed,
    )

    print_split_stats(train_split, "Train split (cached, track-wise / optional cap)", idx_to_class)
    print_split_stats(val_split, "Validation split (cached, track-wise)", idx_to_class)
    print_split_stats(test_samples, "Official test split (cached)", idx_to_class)

    train_ds = CachedImageDataset(train_split, img_size=args.img_size, augment=True)
    val_ds = CachedImageDataset(val_split, img_size=args.img_size, augment=False)
    test_ds = CachedImageDataset(test_samples, img_size=args.img_size, augment=False)

    train_loader = make_loader(train_ds, args.batch_size, True, args.num_workers)
    val_loader = make_loader(val_ds, args.batch_size * 2, False, args.num_workers)
    test_loader = make_loader(test_ds, args.batch_size * 2, False, args.num_workers)

    criterion = nn.CrossEntropyLoss(
        weight=build_ce_weight_from_labels([s["label"] for s in train_split], len(orig_classes), device),
        label_smoothing=args.label_smooth,
    )

    run_root = os.path.join(args.output_root, f"seed{args.seed}")
    ensure_dir(run_root)

    cfg = {
        "epochs": args.epochs,
        "lr": args.lr,
        "wd": args.wd,
        "early_stop": args.early_stop,
        "img_size": args.img_size,
        "n_classes": len(orig_classes),
        "backbone_feat_dim": 256,
        "bottleneck_hidden": 32,
        "bottleneck_dim": 4,
        "n_qubits": 4,
        "n_q_layers": 3,
        "measure_mode": "ZXZ",
        "branch_out_dim": len("ZXZ") * 4,
        "use_gpu_qsim": args.use_gpu_qsim,
        "cache_root": os.path.abspath(args.cache_root),
        "selected_classes": orig_classes,
        "use_amp": (not args.no_amp),
    }
    save_json(cfg, os.path.join(run_root, "config.json"))

    all_results = {}
    for model_type in model_types:
        summary = run_single_model(
            model_type=model_type,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            criterion=criterion,
            device=device,
            run_root=run_root,
            cfg=cfg,
            idx_to_class=idx_to_class,
            class_names=class_names,
        )
        all_results[model_type] = summary

    aggregate_pkl = os.path.join(run_root, "aggregate_results.pkl")
    aggregate_json = os.path.join(run_root, "aggregate_results.json")
    comparison_fig = os.path.join(run_root, "overall_comparison.png")

    save_pickle(all_results, aggregate_pkl)
    save_json(all_results, aggregate_json)
    plot_overall_comparison(all_results, comparison_fig)

    print("\n" + "=" * 120)
    print("Final comparison summary")
    print("=" * 120)
    print(f"{'Model':<18} {'Best Val F1':<14} {'Test Acc':<12} {'Test Macro-F1':<16} {'Test Loss':<12} {'Params':<12}")
    print("-" * 120)
    for model_type in model_types:
        s = all_results[model_type]
        print(
            f"{model_type:<18} "
            f"{s['best_val_macro_f1']:<14.4f} "
            f"{s['test_acc']:<12.4f} "
            f"{s['test_macro_f1']:<16.4f} "
            f"{s['test_loss']:<12.4f} "
            f"{s['total_params']:<12}"
        )
    print("=" * 120)
    print(f"Saved aggregate results -> {aggregate_pkl}")
    print(f"Saved aggregate results -> {aggregate_json}")
    print(f"Saved comparison figure -> {comparison_fig}")


if __name__ == "__main__":
    main()