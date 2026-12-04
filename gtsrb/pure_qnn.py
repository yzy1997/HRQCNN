#!/usr/bin/env python3
# =========================================================
# GTSRB Pure-QNN fast version
# 4-qubit amplitude encoding + 2-layer VQC
#
# Usage:
#   python -u gtsrb_pure_qnn.py
#
# Notes:
# - No command-line arguments are needed.
# - The script first builds a 4-qubit amplitude cache if missing:
#     data/GTSRB_cache_4q_amp
# - Then it trains a pure QNN classifier directly from the cached 16-dim amplitudes.
# - It uses physical GPU 2 by default. Inside the script this GPU is exposed as cuda:0
#   to avoid torch/lightning.gpu device mismatch.
# =========================================================

import os

# -------------------------------------------------------------------------
# GPU selection must happen before importing torch / pennylane.
# Set HRQCNN_GPU (or CUDA_VISIBLE_DEVICES) to choose the GPU; default 0.
# Inside the process the selected GPU is cuda:0.
# -------------------------------------------------------------------------
PHYSICAL_GPU_ID = int(os.environ.get("HRQCNN_GPU", 0))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(PHYSICAL_GPU_ID))

import json
import pickle
import random
from copy import deepcopy
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from sklearn.metrics import f1_score, confusion_matrix

try:
    import pennylane as qml
    HAS_QML = True
except Exception as e:
    qml = None
    HAS_QML = False
    QML_IMPORT_ERROR = repr(e)


# =========================================================
# Fixed config
# =========================================================
SEED = 42

# Original GTSRB image cache produced by your existing preprocessing script
SOURCE_CACHE_ROOT = "data/GTSRB_cache_64"

# New pure-QNN amplitude cache
AMP_CACHE_ROOT = "data/GTSRB_cache_4q_amp"

# Output
OUTPUT_ROOT = "runs_gtsrb_pure_qnn_4q2l"

# Pure-QNN setting
N_QUBITS = 4
N_LAYERS = 2
INPUT_DIM = 2 ** N_QUBITS
MEASURE_MODE = "ZXZ"          # Z + X + adjacent ZZ, output dim = 3 * 4 = 12
QOUT_DIM = len(MEASURE_MODE) * N_QUBITS
PREFER_LIGHTNING_GPU = True

# Data split
VAL_RATIO = 0.10

# Training
EPOCHS = 30
BATCH_SIZE = 1024
EVAL_BATCH_SIZE = 4096
LR_CLASSICAL = 3e-4
LR_QUANTUM = 2e-4
WEIGHT_DECAY_CLASSICAL = 1e-2
LABEL_SMOOTHING = 0.03
EARLY_STOP = 10
GRAD_CLIP_Q = 1.0

# Rebuild amplitude cache every run?
FORCE_REBUILD_AMP_CACHE = False

# dtype: lightning.gpu + torch usually works best with float32 for speed.
TORCH_DTYPE = torch.float32


# =========================================================
# General utils
# =========================================================
def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def save_pickle(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def count_trainable_params(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def compute_acc_and_f1_torch(y_true, y_pred, n_classes):
    y_true_np = y_true.detach().cpu().numpy()
    y_pred_np = y_pred.detach().cpu().numpy()
    acc = float((y_true_np == y_pred_np).mean()) if len(y_true_np) else 0.0
    macro_f1 = float(f1_score(y_true_np, y_pred_np, average="macro", zero_division=0))
    return acc, macro_f1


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


# =========================================================
# Load GTSRB cache meta
# =========================================================
def load_cached_gtsrb_meta(cache_root):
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

    train_raw = load_pickle(train_pkl)
    test_raw = load_pickle(test_pkl)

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
    The uploaded GTSRB comparison script assumes train cached names like:
      {orig_label:05d}_{track}_{frame}.png
    This recovers the track id for track-wise train/val splitting.
    """
    stem = os.path.splitext(os.path.basename(path))[0]
    parts = stem.split("_")
    if len(parts) >= 3:
        return f"{int(orig_label)}_{parts[1]}"
    return f"{int(orig_label)}_{stem}"


def build_samples_from_cache(train_raw, test_raw, label_map=None):
    # Prefer actual labels present in train/test cache.
    present_classes = sorted(
        set(int(y) for _, y in train_raw) | set(int(y) for _, y in test_raw)
    )

    # If label_map exists, keep only present labels.
    if label_map is not None:
        try:
            mapped_values = sorted(set(int(v) for v in label_map.values()))
            present_set = set(present_classes)
            label_map_values = [c for c in mapped_values if c in present_set]
            if len(label_map_values) > 0:
                present_classes = label_map_values
        except Exception:
            pass

    class_to_idx = {c: i for i, c in enumerate(present_classes)}
    idx_to_class = {i: c for c, i in class_to_idx.items()}
    class_names = [f"{c:02d}" for c in present_classes]

    train_samples = []
    for p, y in train_raw:
        y = int(y)
        if y not in class_to_idx:
            continue
        train_samples.append({
            "path": p,
            "orig_label": y,
            "label": class_to_idx[y],
            "track_id": infer_train_track_id_from_cached_path(p, y),
        })

    test_samples = []
    for p, y in test_raw:
        y = int(y)
        if y not in class_to_idx:
            continue
        test_samples.append({
            "path": p,
            "orig_label": y,
            "label": class_to_idx[y],
            "track_id": os.path.splitext(os.path.basename(p))[0],
        })

    return train_samples, test_samples, present_classes, class_to_idx, idx_to_class, class_names


def split_train_val_by_track(samples, val_ratio=0.10, seed=42):
    rng = random.Random(seed)
    by_label_track = defaultdict(lambda: defaultdict(list))

    for s in samples:
        by_label_track[int(s["label"])][s["track_id"]].append(s)

    train_split, val_split = [], []

    for label in sorted(by_label_track.keys()):
        track_dict = by_label_track[label]
        tracks = list(track_dict.keys())
        rng.shuffle(tracks)

        total_count = sum(len(track_dict[t]) for t in tracks)
        target_val = int(round(total_count * val_ratio))

        # If only one track exists, keep all in train to avoid leakage.
        if len(tracks) <= 1 or target_val <= 0:
            for t in tracks:
                train_split.extend(track_dict[t])
            continue

        val_tracks = []
        val_count = 0

        for t in tracks:
            # Keep at least one track for training.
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


def print_split_stats(samples, title, idx_to_class):
    counts = defaultdict(int)
    for s in samples:
        counts[int(s["label"])] += 1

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
# Preprocess images to 4-qubit amplitudes
# =========================================================
def image_to_amp4q(path):
    """
    RGB/GTSRB cached crop -> grayscale 4x4 -> 16-dim amplitude vector.
    """
    img = Image.open(path).convert("L")
    img = img.resize((4, 4), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32).reshape(-1) / 255.0

    norm = np.linalg.norm(arr)
    if not np.isfinite(norm) or norm < 1e-12:
        arr = np.zeros((INPUT_DIM,), dtype=np.float32)
        arr[0] = 1.0
    else:
        arr = arr / norm

    return arr.astype(np.float32)


def preprocess_split_to_npz(samples, out_path, split_name):
    n = len(samples)
    x = np.zeros((n, INPUT_DIM), dtype=np.float32)
    y = np.zeros((n,), dtype=np.int64)
    y_orig = np.zeros((n,), dtype=np.int64)
    paths = np.empty((n,), dtype=object)

    for i, s in enumerate(samples):
        x[i] = image_to_amp4q(s["path"])
        y[i] = int(s["label"])
        y_orig[i] = int(s["orig_label"])
        paths[i] = s["path"]

        if (i + 1) % 5000 == 0 or (i + 1) == n:
            print(f"[Preprocess:{split_name}] {i + 1}/{n}")

    np.savez_compressed(
        out_path,
        x=x,
        y=y,
        y_orig=y_orig,
        paths=paths,
    )
    print(f"[Saved] {split_name} -> {out_path} | x={x.shape}, y={y.shape}")


def amp_cache_complete(cache_root):
    required = [
        os.path.join(cache_root, "train_amp4q.npz"),
        os.path.join(cache_root, "val_amp4q.npz"),
        os.path.join(cache_root, "test_amp4q.npz"),
        os.path.join(cache_root, "meta", "config.json"),
        os.path.join(cache_root, "meta", "splits.pkl"),
    ]
    return all(os.path.isfile(p) for p in required)


def build_amp_cache_if_needed():
    cache_root = os.path.abspath(AMP_CACHE_ROOT)
    meta_dir = os.path.join(cache_root, "meta")
    ensure_dir(cache_root)
    ensure_dir(meta_dir)

    if amp_cache_complete(cache_root) and not FORCE_REBUILD_AMP_CACHE:
        print(f"[Amplitude cache] Found existing cache, skip preprocessing: {cache_root}")
        return

    print("\n" + "=" * 100)
    print("Building GTSRB 4-qubit amplitude cache")
    print("=" * 100)
    print(f"Source cache: {os.path.abspath(SOURCE_CACHE_ROOT)}")
    print(f"Output cache: {cache_root}")

    train_raw, test_raw, label_map, info = load_cached_gtsrb_meta(SOURCE_CACHE_ROOT)
    print(f"Cached train raw: {len(train_raw)}")
    print(f"Cached test raw : {len(test_raw)}")
    if info is not None:
        print(f"Cache info      : {info}")

    train_samples, test_samples, orig_classes, class_to_idx, idx_to_class, class_names = build_samples_from_cache(
        train_raw=train_raw,
        test_raw=test_raw,
        label_map=label_map,
    )

    train_split, val_split = split_train_val_by_track(
        train_samples,
        val_ratio=VAL_RATIO,
        seed=SEED,
    )

    print_split_stats(train_split, "Train split for pure QNN amplitude cache", idx_to_class)
    print_split_stats(val_split, "Validation split for pure QNN amplitude cache", idx_to_class)
    print_split_stats(test_samples, "Official test split for pure QNN amplitude cache", idx_to_class)

    preprocess_split_to_npz(train_split, os.path.join(cache_root, "train_amp4q.npz"), "train")
    preprocess_split_to_npz(val_split, os.path.join(cache_root, "val_amp4q.npz"), "val")
    preprocess_split_to_npz(test_samples, os.path.join(cache_root, "test_amp4q.npz"), "test")

    splits = {
        "train_split": train_split,
        "val_split": val_split,
        "test_samples": test_samples,
        "orig_classes": orig_classes,
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        "class_names": class_names,
    }
    save_pickle(splits, os.path.join(meta_dir, "splits.pkl"))

    cfg = {
        "source_cache_root": os.path.abspath(SOURCE_CACHE_ROOT),
        "amp_cache_root": cache_root,
        "seed": SEED,
        "val_ratio": VAL_RATIO,
        "n_qubits": N_QUBITS,
        "input_dim": INPUT_DIM,
        "preprocess": "grayscale -> resize 4x4 -> flatten 16 -> L2 normalize",
        "n_classes": len(orig_classes),
        "orig_classes": orig_classes,
        "class_names": class_names,
    }
    save_json(cfg, os.path.join(meta_dir, "config.json"))

    print("[Amplitude cache] Done.")


def load_amp_npz(path):
    data = np.load(path, allow_pickle=True)
    x = data["x"].astype(np.float32)
    y = data["y"].astype(np.int64)
    y_orig = data["y_orig"].astype(np.int64)
    return x, y, y_orig


# =========================================================
# Quantum model
# =========================================================
def make_quantum_device(n_qubits):
    if not HAS_QML:
        raise ImportError(f"PennyLane import failed: {QML_IMPORT_ERROR}")

    if PREFER_LIGHTNING_GPU:
        try:
            print("[PennyLane] Using lightning.gpu")
            return qml.device("lightning.gpu", wires=n_qubits), "lightning.gpu"
        except Exception as e:
            print(f"[PennyLane] lightning.gpu unavailable: {e}")

    try:
        print("[PennyLane] Using lightning.qubit")
        return qml.device("lightning.qubit", wires=n_qubits), "lightning.qubit"
    except Exception as e:
        print(f"[PennyLane] lightning.qubit unavailable: {e}")

    print("[PennyLane] Using default.qubit")
    return qml.device("default.qubit", wires=n_qubits), "default.qubit"


class PureAmplitudeQNN(nn.Module):
    """
    Pure quantum classifier:
      16-dim amplitude vector -> AmplitudeEmbedding(4 qubits)
      -> 2-layer VQC -> [Z, X, adjacent ZZ] quantum feature
      -> BatchNorm + Linear(n_classes)
    """
    def __init__(self, n_classes):
        super().__init__()
        self.n_classes = n_classes
        self.n_qubits = N_QUBITS
        self.n_layers = N_LAYERS
        self.wires = list(range(N_QUBITS))
        self.dev, self.backend_name = make_quantum_device(N_QUBITS)

        weight_shapes = {
            "weights": (N_LAYERS, N_QUBITS, 3),
            "readout": (N_QUBITS, 3),
        }

        @qml.qnode(self.dev, interface="torch", diff_method="best")
        def circuit(inputs, weights, readout):
            # inputs shape can be [16] or [B, 16]
            qml.AmplitudeEmbedding(
                inputs,
                wires=self.wires,
                normalize=False,
                pad_with=0.0,
            )

            for layer in range(N_LAYERS):
                for q in self.wires:
                    qml.Rot(
                        weights[layer, q, 0],
                        weights[layer, q, 1],
                        weights[layer, q, 2],
                        wires=q,
                    )

                # Ring entanglement
                for q in range(N_QUBITS - 1):
                    qml.CNOT(wires=[q, q + 1])
                qml.CNOT(wires=[N_QUBITS - 1, 0])

            # Learnable readout basis
            for q in self.wires:
                qml.Rot(readout[q, 0], readout[q, 1], readout[q, 2], wires=q)

            obs = []
            for m in MEASURE_MODE:
                if m == "Z":
                    obs.extend([qml.expval(qml.PauliZ(q)) for q in self.wires])
                elif m == "X":
                    obs.extend([qml.expval(qml.PauliX(q)) for q in self.wires])
                else:
                    raise ValueError(f"Unsupported measurement symbol in MEASURE_MODE: {m}")

            # Adjacent ZZ ring correlation. This is represented by the second Z in "ZXZ".
            # So MEASURE_MODE="ZXZ" means: Z + X + ZZ.
            # We append ZZ only once after scanning the string.
            # To preserve the 12-dim setting, break after first ZZ block construction.
            return obs

        # TorchLayer output is [B, 8] if only Z+X from the string above.
        # To exactly match the previous 12-dim pure-QNN setting, we define a second QNode
        # with Z + X + adjacent ZZ explicitly.
        @qml.qnode(self.dev, interface="torch", diff_method="best")
        def circuit_zxzz(inputs, weights, readout):
            qml.AmplitudeEmbedding(
                inputs,
                wires=self.wires,
                normalize=False,
                pad_with=0.0,
            )

            for layer in range(N_LAYERS):
                for q in self.wires:
                    qml.Rot(
                        weights[layer, q, 0],
                        weights[layer, q, 1],
                        weights[layer, q, 2],
                        wires=q,
                    )

                for q in range(N_QUBITS - 1):
                    qml.CNOT(wires=[q, q + 1])
                qml.CNOT(wires=[N_QUBITS - 1, 0])

            for q in self.wires:
                qml.Rot(readout[q, 0], readout[q, 1], readout[q, 2], wires=q)

            obs = []
            obs.extend([qml.expval(qml.PauliZ(q)) for q in self.wires])
            obs.extend([qml.expval(qml.PauliX(q)) for q in self.wires])
            obs.extend([
                qml.expval(qml.PauliZ(q) @ qml.PauliZ((q + 1) % N_QUBITS))
                for q in self.wires
            ])
            return obs

        self.qlayer = qml.qnn.TorchLayer(circuit_zxzz, weight_shapes)

        self.qnorm = nn.BatchNorm1d(QOUT_DIM)
        self.classifier = nn.Linear(QOUT_DIM, n_classes)

    @property
    def quantum_param_count(self):
        return N_LAYERS * N_QUBITS * 3 + N_QUBITS * 3

    def forward(self, x):
        qfeat = self.qlayer(x)

        # Safety guard for lightning.gpu device mapping.
        target_device = self.qnorm.weight.device
        if qfeat.device != target_device:
            qfeat = qfeat.to(target_device)

        qfeat = qfeat.to(dtype=TORCH_DTYPE)
        qfeat = self.qnorm(qfeat)
        logits = self.classifier(qfeat)
        return logits


# =========================================================
# GPU-resident training
# =========================================================
def build_ce_weight_from_y(train_y, n_classes, device):
    y_np = train_y.detach().cpu().numpy()
    counts = np.bincount(y_np, minlength=n_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)

    weights = counts.sum() / (n_classes * counts)
    weights = weights / weights.mean()

    print("Class counts:", counts.astype(int).tolist())
    print("CE weights  :", np.round(weights, 4).tolist())

    return torch.tensor(weights, dtype=TORCH_DTYPE, device=device)


def iter_gpu_batches(x, y, batch_size, shuffle=True):
    n = x.size(0)
    if shuffle:
        indices = torch.randperm(n, device=x.device)
    else:
        indices = torch.arange(n, device=x.device)

    for start in range(0, n, batch_size):
        idx = indices[start:start + batch_size]
        yield x.index_select(0, idx), y.index_select(0, idx)


def run_epoch_gpu(model, x, y, criterion, optimizer=None, batch_size=1024, train=True):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = torch.zeros((), device=x.device, dtype=TORCH_DTYPE)
    all_true = []
    all_pred = []

    context = torch.enable_grad() if train else torch.no_grad()

    with context:
        for xb, yb in iter_gpu_batches(x, y, batch_size=batch_size, shuffle=train):
            if train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(xb)
            loss = criterion(logits, yb)

            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.qlayer.parameters(), GRAD_CLIP_Q)
                optimizer.step()

            total_loss = total_loss + loss.detach() * yb.numel()

            pred = logits.detach().argmax(dim=1)
            all_true.append(yb.detach())
            all_pred.append(pred)

    y_true = torch.cat(all_true, dim=0)
    y_pred = torch.cat(all_pred, dim=0)

    avg_loss = float((total_loss / x.size(0)).detach().cpu())
    acc, macro_f1 = compute_acc_and_f1_torch(y_true, y_pred, model.n_classes)

    return avg_loss, acc, macro_f1, y_true, y_pred


@torch.no_grad()
def evaluate_test_gpu(model, x, y, y_orig, criterion, batch_size=4096, idx_to_class=None):
    loss, acc, macro_f1, y_true, y_pred = run_epoch_gpu(
        model=model,
        x=x,
        y=y,
        criterion=criterion,
        optimizer=None,
        batch_size=batch_size,
        train=False,
    )

    y_true_np = y_true.cpu().numpy()
    y_pred_np = y_pred.cpu().numpy()

    labels_range = list(range(model.n_classes))
    cm = confusion_matrix(y_true_np, y_pred_np, labels=labels_range)
    per_class_f1 = f1_score(
        y_true_np,
        y_pred_np,
        average=None,
        labels=labels_range,
        zero_division=0,
    )
    support = cm.sum(axis=1)
    per_class_acc = np.diag(cm) / np.maximum(support, 1)

    if idx_to_class is None:
        idx_to_class = {i: i for i in labels_range}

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
        "loss": float(loss),
        "acc": float(acc),
        "macro_f1": float(macro_f1),
        "y_true": y_true_np.astype(int).tolist(),
        "y_pred": y_pred_np.astype(int).tolist(),
        "y_true_orig": [int(idx_to_class[int(v)]) for v in y_true_np],
        "y_pred_orig": [int(idx_to_class[int(v)]) for v in y_pred_np],
        "confusion_matrix": cm.astype(int).tolist(),
        "per_class_rows": per_class_rows,
    }


def build_optimizer(model):
    q_params = list(model.qlayer.parameters())
    q_param_ids = {id(p) for p in q_params}

    classical_params = [
        p for p in model.parameters()
        if p.requires_grad and id(p) not in q_param_ids
    ]

    optimizer = torch.optim.AdamW(
        [
            {
                "params": classical_params,
                "lr": LR_CLASSICAL,
                "weight_decay": WEIGHT_DECAY_CLASSICAL,
            },
            {
                "params": q_params,
                "lr": LR_QUANTUM,
                "weight_decay": 0.0,
            },
        ]
    )
    return optimizer


def train_model(model, train_x, train_y, val_x, val_y, criterion, run_root):
    optimizer = build_optimizer(model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    history = {
        "train_loss": [],
        "train_acc": [],
        "train_macro_f1": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
        "lr_classical": [],
        "lr_quantum": [],
    }

    best_state = None
    best_epoch = -1
    best_val_f1 = -1.0
    wait = 0

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc, train_f1, _, _ = run_epoch_gpu(
            model=model,
            x=train_x,
            y=train_y,
            criterion=criterion,
            optimizer=optimizer,
            batch_size=BATCH_SIZE,
            train=True,
        )

        val_loss, val_acc, val_f1, _, _ = run_epoch_gpu(
            model=model,
            x=val_x,
            y=val_y,
            criterion=criterion,
            optimizer=None,
            batch_size=EVAL_BATCH_SIZE,
            train=False,
        )

        scheduler.step()

        history["train_loss"].append(float(train_loss))
        history["train_acc"].append(float(train_acc))
        history["train_macro_f1"].append(float(train_f1))
        history["val_loss"].append(float(val_loss))
        history["val_acc"].append(float(val_acc))
        history["val_macro_f1"].append(float(val_f1))
        history["lr_classical"].append(float(optimizer.param_groups[0]["lr"]))
        history["lr_quantum"].append(float(optimizer.param_groups[1]["lr"]))

        print(
            f"Epoch [{epoch:02d}/{EPOCHS}] | "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, train_f1={train_f1:.4f} | "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}, val_f1={val_f1:.4f} | "
            f"lr_q={optimizer.param_groups[1]['lr']:.2e}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = float(val_f1)
            best_epoch = int(epoch)
            best_state = deepcopy(model.state_dict())
            wait = 0
            torch.save(best_state, os.path.join(run_root, "best_model.pt"))
        else:
            wait += 1
            if wait >= EARLY_STOP:
                print(f"[Early Stop] no val_f1 improvement for {EARLY_STOP} epochs.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history, best_epoch, best_val_f1


# =========================================================
# Main
# =========================================================
def main():
    set_all_seeds(SEED)
    torch.set_default_dtype(TORCH_DTYPE)

    build_amp_cache_if_needed()

    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = True
        if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
            torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(
            f"CUDA available. Physical GPU selected: {PHYSICAL_GPU_ID} "
            f"-> internal cuda:0 | {torch.cuda.get_device_name(0)}"
        )
        print("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"))
    else:
        device = torch.device("cpu")
        print("CUDA unavailable. Using CPU.")

    amp_root = os.path.abspath(AMP_CACHE_ROOT)
    train_npz = os.path.join(amp_root, "train_amp4q.npz")
    val_npz = os.path.join(amp_root, "val_amp4q.npz")
    test_npz = os.path.join(amp_root, "test_amp4q.npz")
    splits_pkl = os.path.join(amp_root, "meta", "splits.pkl")
    config_json = os.path.join(amp_root, "meta", "config.json")

    train_x_np, train_y_np, train_y_orig_np = load_amp_npz(train_npz)
    val_x_np, val_y_np, val_y_orig_np = load_amp_npz(val_npz)
    test_x_np, test_y_np, test_y_orig_np = load_amp_npz(test_npz)

    splits = load_pickle(splits_pkl)
    idx_to_class = {int(k): int(v) for k, v in splits["idx_to_class"].items()}
    class_names = splits["class_names"]
    n_classes = len(class_names)

    train_x = torch.tensor(train_x_np, dtype=TORCH_DTYPE, device=device)
    train_y = torch.tensor(train_y_np, dtype=torch.long, device=device)
    train_y_orig = torch.tensor(train_y_orig_np, dtype=torch.long, device=device)

    val_x = torch.tensor(val_x_np, dtype=TORCH_DTYPE, device=device)
    val_y = torch.tensor(val_y_np, dtype=torch.long, device=device)
    val_y_orig = torch.tensor(val_y_orig_np, dtype=torch.long, device=device)

    test_x = torch.tensor(test_x_np, dtype=TORCH_DTYPE, device=device)
    test_y = torch.tensor(test_y_np, dtype=torch.long, device=device)
    test_y_orig = torch.tensor(test_y_orig_np, dtype=torch.long, device=device)

    print("\n" + "=" * 100)
    print("GTSRB Pure-QNN fast config")
    print("=" * 100)
    print(f"Source image cache : {os.path.abspath(SOURCE_CACHE_ROOT)}")
    print(f"Amplitude cache    : {amp_root}")
    print(f"Torch device       : {device}")
    print(f"Torch dtype        : {TORCH_DTYPE}")
    print(f"Qubits/layers      : {N_QUBITS}/{N_LAYERS}")
    print(f"Input dim          : {INPUT_DIM}")
    print(f"Q output dim       : {QOUT_DIM}")
    print(f"Classes            : {n_classes}")
    print(f"Dataset sizes      : train={train_x.size(0)}, val={val_x.size(0)}, test={test_x.size(0)}")
    print(f"Batch sizes        : train={BATCH_SIZE}, eval={EVAL_BATCH_SIZE}")
    print("=" * 100)

    run_root = os.path.join(OUTPUT_ROOT, f"seed{SEED}")
    ensure_dir(run_root)

    # Save copied config for this training run
    run_cfg = {
        "seed": SEED,
        "physical_gpu_id": PHYSICAL_GPU_ID,
        "source_cache_root": os.path.abspath(SOURCE_CACHE_ROOT),
        "amp_cache_root": amp_root,
        "output_root": os.path.abspath(run_root),
        "n_qubits": N_QUBITS,
        "n_layers": N_LAYERS,
        "input_dim": INPUT_DIM,
        "measure_mode": MEASURE_MODE,
        "qout_dim": QOUT_DIM,
        "n_classes": n_classes,
        "class_names": class_names,
        "idx_to_class": idx_to_class,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "eval_batch_size": EVAL_BATCH_SIZE,
        "lr_classical": LR_CLASSICAL,
        "lr_quantum": LR_QUANTUM,
        "weight_decay_classical": WEIGHT_DECAY_CLASSICAL,
        "label_smoothing": LABEL_SMOOTHING,
        "early_stop": EARLY_STOP,
        "prefer_lightning_gpu": PREFER_LIGHTNING_GPU,
    }
    save_json(run_cfg, os.path.join(run_root, "run_config.json"))

    model = PureAmplitudeQNN(n_classes=n_classes).to(device)
    print(f"PennyLane backend  : {model.backend_name}")
    print(f"Trainable params   : {count_trainable_params(model):,}")
    print(f"Quantum parameters : {model.quantum_param_count} = "
          f"weights {N_LAYERS * N_QUBITS * 3} + readout {N_QUBITS * 3}")

    criterion = nn.CrossEntropyLoss(
        weight=build_ce_weight_from_y(train_y, n_classes, device=device),
        label_smoothing=LABEL_SMOOTHING,
    )

    # Sanity forward
    with torch.no_grad():
        out = model(train_x[:min(16, train_x.size(0))])
    print(f"Sanity forward     : logits={tuple(out.shape)}, device={out.device}, dtype={out.dtype}")

    model, history, best_epoch, best_val_f1 = train_model(
        model=model,
        train_x=train_x,
        train_y=train_y,
        val_x=val_x,
        val_y=val_y,
        criterion=criterion,
        run_root=run_root,
    )

    test_out = evaluate_test_gpu(
        model=model,
        x=test_x,
        y=test_y,
        y_orig=test_y_orig,
        criterion=criterion,
        batch_size=EVAL_BATCH_SIZE,
        idx_to_class=idx_to_class,
    )

    print("\n" + "#" * 100)
    print("Final Test Result | GTSRB Pure-QNN 4q-2l")
    print("#" * 100)
    print(
        f"best_epoch={best_epoch}, best_val_macro_f1={best_val_f1:.4f} | "
        f"test_acc={test_out['acc']:.4f}, "
        f"test_macro_f1={test_out['macro_f1']:.4f}, "
        f"test_loss={test_out['loss']:.4f}"
    )

    summary = {
        "model_type": "gtsrb_pure_qnn_4q2l",
        "best_epoch": int(best_epoch),
        "best_val_macro_f1": float(best_val_f1),
        "test_loss": float(test_out["loss"]),
        "test_acc": float(test_out["acc"]),
        "test_macro_f1": float(test_out["macro_f1"]),
        "n_classes": int(n_classes),
        "class_names": class_names,
        "idx_to_class": idx_to_class,
        "n_qubits": N_QUBITS,
        "n_layers": N_LAYERS,
        "input_dim": INPUT_DIM,
        "measure_mode": MEASURE_MODE,
        "qout_dim": QOUT_DIM,
        "total_params": int(count_trainable_params(model)),
        "quantum_params": int(model.quantum_param_count),
        "physical_gpu_id": PHYSICAL_GPU_ID,
        "pennylane_backend": model.backend_name,
        "train_size": int(train_x.size(0)),
        "val_size": int(val_x.size(0)),
        "test_size": int(test_x.size(0)),
        "confusion_matrix": test_out["confusion_matrix"],
        "per_class_rows": test_out["per_class_rows"],
        "y_true": test_out["y_true"],
        "y_pred": test_out["y_pred"],
        "y_true_orig": test_out["y_true_orig"],
        "y_pred_orig": test_out["y_pred_orig"],
    }

    history_path = os.path.join(run_root, "history.pkl")
    summary_pkl = os.path.join(run_root, "summary.pkl")
    summary_json = os.path.join(run_root, "summary.json")
    final_ckpt = os.path.join(run_root, "final_model.pt")
    curve_path = os.path.join(run_root, "training_curve.png")

    save_pickle(history, history_path)
    save_pickle(summary, summary_pkl)
    save_json(summary, summary_json)
    torch.save(model.state_dict(), final_ckpt)
    plot_history(history, curve_path)

    print("\nSaved files:")
    print(f"  history      -> {history_path}")
    print(f"  summary pkl  -> {summary_pkl}")
    print(f"  summary json -> {summary_json}")
    print(f"  best ckpt    -> {os.path.join(run_root, 'best_model.pt')}")
    print(f"  final ckpt   -> {final_ckpt}")
    print(f"  curve        -> {curve_path}")


if __name__ == "__main__":
    main()
