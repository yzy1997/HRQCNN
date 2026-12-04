"""
Training and evaluation of HRQCNN and its baselines on the 10-class long-tailed MTSD subset.

All variants share ONE pipeline: same data split, same augmentation, same loss, same optimizer
param groups, same fusion head (the same fusion head).
Only the backbone and the 12-d side branch differ:

    variant       backbone        branch on bottleneck z = pi*tanh(MLP(feat)) in R^N
    -----------   -------------   ----------------------------------------------------------
    cnn           small CNN       zeros (no information)          -> CNN-only
    cnn_mlp       small CNN       MLP  N->16->D                   -> CNN + MLP
    cnn_se        small CNN       SE gate + projection N->D       -> CNN + SENet
    hrqcnn        small CNN       data re-uploading PQC           -> proposed
    fourier1      small CNN       [cos z, sin z]                  -> 1st-order Fourier control
    fourier2      small CNN       [cos z, sin z, cos 2z, sin 2z]  -> 2nd-order Fourier control
    resnet18      ResNet-18 (IN)  zeros                           -> strong classical backbone
    resnet18_q    ResNet-18 (IN)  data re-uploading PQC           -> strong backbone + quantum
    resnet18_mlp  ResNet-18 (IN)  MLP  N->16->D                   -> strong backbone + classical control

Quantum simulation: PennyLane default.qubit, torch interface, diff_method="backprop", with
parameter broadcasting over the batch, executed on the GPU as batched torch tensor ops.
(lightning.gpu splits a broadcast batch into one tape per sample, which is far slower for
4-8 qubit circuits.)

Model selection uses a held-out DEV set that mimics the test prior: the internal validation
split (10% of the capped training data) plus unused training 'other-sign' crops, so that
other-sign : rest ~= dev_other_ratio : 1 (test set: 17176 : 713 ~= 24 : 1).
The test set (official MTSD val split) is never used for selection.

Outputs (per run): <output_root>/<run_name>/seed<seed>/
    summary.json   config, metrics, per-class F1, params, timing, memory
    arrays.npz     dev/test logits + labels (for McNemar, logit adjustment, per-class analysis)
    history.json   per-epoch curves
    best_model.pt  best (dev Macro-F1) state_dict
"""
import os
import json
import math
import time
import random
import pickle
import argparse
from copy import deepcopy
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torchvision.io import read_file, decode_jpeg
import pennylane as qml

# =========================================================
# args
# =========================================================
VARIANTS = ["cnn", "cnn_mlp", "cnn_se", "hrqcnn", "fourier1", "fourier2", "resnet18", "resnet18_q", "resnet18_mlp"]
QUANTUM_VARIANTS = {"hrqcnn", "resnet18_q"}

p = argparse.ArgumentParser("MTSD unified supplementary experiments")
p.add_argument("--variant", required=True, choices=VARIANTS)
p.add_argument("--seed", type=int, default=42)
# quantum config (defaults = configuration selected on the DEV set and reported in the paper)
p.add_argument("--n_qubits", type=int, default=6)
p.add_argument("--n_layers", type=int, default=2)
p.add_argument("--measure", type=str, default="ZXZ", help="sequence of X/Y/Z, one block of N expvals per letter")
p.add_argument("--no_reupload", action="store_true", help="encode only before the first layer")
p.add_argument("--no_entangle", action="store_true", help="remove the CNOT ring")
p.add_argument("--branch_dim", type=int, default=None,
               help="output dim of classical branches (default: len(measure)*n_qubits)")
# training (defaults = settings reported in the paper)
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--early_stop", type=int, default=10)
p.add_argument("--batch_size", type=int, default=32)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--wd", type=float, default=1e-2)
p.add_argument("--label_smooth", type=float, default=0.03)
p.add_argument("--num_workers", type=int, default=4)
# data
p.add_argument("--cache_root", type=str, default="data/mtsd/mtsd_cache_64")
p.add_argument("--k_per_class_train", type=int, default=600)
p.add_argument("--internal_val_ratio", type=float, default=0.10)
p.add_argument("--dev_other_ratio", type=float, default=24.0)
p.add_argument("--select_on", choices=["dev", "val"], default="dev")
p.add_argument("--resnet_input", type=int, default=112, help="ResNet input resolution (upsampled from 64)")
# io
p.add_argument("--output_root", type=str, default="runs_unified")
p.add_argument("--run_name", type=str, default=None)
p.add_argument("--overwrite", action="store_true")
p.add_argument("--max_train_batches", type=int, default=None, help="debug: limit batches per epoch")
args = p.parse_args()

SELECTED_CLASSES = [7, 11, 15, 89, 90, 151, 165, 198, 272, 328]
OTHER_SIGN_ORIG_ID = 89
IMG_SIZE = 64
BOTTLENECK_HIDDEN = 32


def default_run_name(a):
    if a.variant in QUANTUM_VARIANTS:
        return (f"{a.variant}_q{a.n_qubits}_l{a.n_layers}_{a.measure}"
                f"_ru{int(not a.no_reupload)}_ent{int(not a.no_entangle)}")
    if a.variant in ("cnn_mlp", "cnn_se", "resnet18_mlp"):
        return f"{a.variant}_q{a.n_qubits}_d{a.branch_dim or len(a.measure) * a.n_qubits}"
    if a.variant in ("fourier1", "fourier2"):
        return f"{a.variant}_q{a.n_qubits}"
    return a.variant


RUN_NAME = args.run_name or default_run_name(args)
OUT_DIR = os.path.join(args.output_root, RUN_NAME, f"seed{args.seed}")


# =========================================================
# utils
# =========================================================
def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params(m):
    return sum(x.numel() for x in m.parameters() if x.requires_grad) if m is not None else 0


def per_class_f1(y_true, y_pred, n_classes):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    f1 = np.zeros(n_classes)
    for c in range(n_classes):
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        f1[c] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return f1


def acc_macro_f1(y_true, y_pred, n_classes):
    """Macro-F1 over labels present in y_true or y_pred (= sklearn average='macro', zero_division=0)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    f1 = per_class_f1(y_true, y_pred, n_classes)
    present = np.union1d(np.unique(y_true), np.unique(y_pred)).astype(int)
    return float((y_true == y_pred).mean()), float(f1[present].mean())


# =========================================================
# data
# =========================================================
def cap_per_class(samples, k, seed):
    if k is None:
        return samples
    rng = np.random.RandomState(seed)
    byc = defaultdict(list)
    for pth, y in samples:
        byc[int(y)].append((pth, int(y)))
    out = []
    for _, lst in byc.items():
        lst = lst.copy()
        rng.shuffle(lst)
        out.extend(lst[:min(k, len(lst))])
    rng.shuffle(out)
    return out


def stratified_split_keep1(samples, val_ratio, seed):
    rng = np.random.RandomState(seed)
    byc = defaultdict(list)
    for s in samples:
        byc[int(s[1])].append(s)
    tr, va = [], []
    for _, lst in byc.items():
        lst = lst.copy()
        rng.shuffle(lst)
        n = len(lst)
        if n <= 1:
            tr.extend(lst)
            continue
        n_val = max(1, min(int(round(n * val_ratio)), n - 1))
        va.extend(lst[:n_val])
        tr.extend(lst[n_val:])
    rng.shuffle(tr)
    rng.shuffle(va)
    return tr, va


def build_splits(seed):
    meta = os.path.join(args.cache_root, "meta")
    with open(os.path.join(meta, "samples_train.pkl"), "rb") as f:
        train_all = pickle.load(f)
    with open(os.path.join(meta, "samples_val.pkl"), "rb") as f:
        test_all = pickle.load(f)
    with open(os.path.join(meta, "label_map.json")) as f:
        label_map = json.load(f)
    id_to_name = {v: k for k, v in label_map.items()}
    c2i = {c: i for i, c in enumerate(SELECTED_CLASSES)}
    other = c2i[OTHER_SIGN_ORIG_ID]

    train_f = [(pth, c2i[y]) for pth, y in train_all if y in c2i]
    test = [(pth, c2i[y]) for pth, y in test_all if y in c2i]

    train_capped = cap_per_class(train_f, args.k_per_class_train, seed)
    train, val = stratified_split_keep1(train_capped, args.internal_val_ratio, seed)

    used = {pth for pth, _ in train_capped}
    unused_other = [s for s in train_f if s[1] == other and s[0] not in used]
    n_rest = sum(1 for _, y in val if y != other)
    n_other_target = int(round(args.dev_other_ratio * n_rest))
    n_extra = max(0, n_other_target - sum(1 for _, y in val if y == other))
    rng = np.random.RandomState(seed + 2024)
    idx = rng.choice(len(unused_other), size=min(n_extra, len(unused_other)), replace=False)
    dev = val + [unused_other[i] for i in sorted(idx)]

    names = [id_to_name[c] for c in SELECTED_CLASSES]
    return train, val, dev, test, names


class InMemoryJPEGCrops(Dataset):
    """In-memory JPEG crops with the training augmentation and normalisation."""
    def __init__(self, samples, augment=False):
        self.images = []
        for pth, _ in samples:
            img = decode_jpeg(read_file(pth), device="cpu")
            if img.shape[1] != IMG_SIZE or img.shape[2] != IMG_SIZE:
                img = TF.resize(img, [IMG_SIZE, IMG_SIZE], antialias=True)
            self.images.append(img)
        self.labels = torch.tensor([int(y) for _, y in samples], dtype=torch.long)
        self.tf = T.Compose([
            T.RandomApply([T.ColorJitter(0.12, 0.12, 0.12, 0.03)], p=0.6),
            T.RandomAffine(degrees=10, translate=(0.06, 0.06), scale=(0.95, 1.05)),
        ]) if augment else None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = self.images[i].float() / 255.0
        if self.tf is not None:
            x = self.tf(x)
        return x.sub(0.5).div(0.5), self.labels[i]


def make_loader(ds, bs, shuffle):
    kw = dict(batch_size=bs, shuffle=shuffle, num_workers=args.num_workers, pin_memory=True)
    if args.num_workers > 0:
        kw.update(persistent_workers=True, prefetch_factor=2)
    return DataLoader(ds, **kw)


def ce_weights(samples, n_classes, device):
    cnt = np.bincount([y for _, y in samples], minlength=n_classes)
    w = np.clip(1.0 / np.log(1.02 + cnt), 0.0, 5.0)
    return torch.tensor(w, dtype=torch.float32, device=device)


# =========================================================
# backbones
# =========================================================
class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, dropout=0.15):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, 1, 1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.block(x)


class TSRCNNBackbone(nn.Module):
    out_dim = 256

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.stages = nn.Sequential(ConvBlock(32, 64), ConvBlock(64, 128), ConvBlock(128, 256), ConvBlock(256, 256))
        self.gap = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        return self.gap(self.stages(self.stem(x))).flatten(1)


class ResNet18Backbone(nn.Module):
    """ImageNet-pretrained ResNet-18; input [-1,1] -> ImageNet normalisation, upsampled to resnet_input."""
    out_dim = 512

    def __init__(self, input_size):
        super().__init__()
        net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        net.fc = nn.Identity()
        self.net = net
        self.input_size = input_size
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x * 0.5 + 0.5 - self.mean) / self.std
        if self.input_size != x.shape[-1]:
            x = nn.functional.interpolate(x, size=self.input_size, mode="bilinear", align_corners=False)
        return self.net(x)


# =========================================================
# branches (all map z in R^N to a D-dim feature)
# =========================================================
class BottleneckProjector(nn.Module):
    """feat -> 32 -> N, bounded to (-pi, pi): the quantum rotation angles."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, BOTTLENECK_HIDDEN), nn.ReLU(inplace=True),
                                 nn.Dropout(0.10), nn.Linear(BOTTLENECK_HIDDEN, out_dim))

    def forward(self, x):
        return torch.tanh(self.net(x)) * math.pi


class ZeroBranch(nn.Module):
    def __init__(self, out_dim):
        super().__init__()
        self.out_dim = out_dim

    def forward(self, z):
        return z.new_zeros(z.shape[0], self.out_dim)


class MLPBranch(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=16):
        super().__init__()
        self.out_dim = out_dim
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
                                 nn.Dropout(0.10), nn.Linear(hidden, out_dim))

    def forward(self, z):
        return self.net(z)


class SEBranch(nn.Module):
    def __init__(self, in_dim, out_dim, reduction=2):
        super().__init__()
        self.out_dim = out_dim
        h = max(2, in_dim // reduction)
        self.gate = nn.Sequential(nn.Linear(in_dim, h), nn.ReLU(inplace=True), nn.Linear(h, in_dim), nn.Sigmoid())
        self.proj = nn.Sequential(nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU(), nn.Dropout(0.10))

    def forward(self, z):
        return self.proj(z * self.gate(z))


class FourierBranch(nn.Module):
    """Fixed (non-trainable) trigonometric features of the rotation angles."""
    def __init__(self, in_dim, order):
        super().__init__()
        self.order = order
        self.out_dim = 2 * order * in_dim

    def forward(self, z):
        feats = []
        for k in range(1, self.order + 1):
            feats += [torch.cos(k * z), torch.sin(k * z)]
        return torch.cat(feats, dim=1)


class QuantumBranch(nn.Module):
    """
    Data re-uploading PQC :
        for l in 1..L:  RY(z_n) on every qubit (only l=1 if no_reupload)
                        Rot(phi, theta, omega) per qubit  (= RZ RY RZ, 3NL trainable params)
                        ring CNOT (n -> n+1, N -> 1)       (skipped if no_entangle)
        measure <P_n> for each letter P in `measure`.

    Simulation: default.qubit + torch + backprop with parameter broadcasting, i.e. the whole
    batch is ONE circuit execution done as batched tensor ops on the input's device (GPU).
    For noise / shot evaluation, `noise_p` inserts a depolarising channel after every gate
    layer (requires default.mixed) and `shots` switches to sampled expectation values.
    """
    def __init__(self, n_qubits, n_layers, measure, reupload=True, entangle=True,
                 device_name="default.qubit", noise_p=0.0, shots=None):
        super().__init__()
        assert set(measure) <= set("XYZ"), measure
        self.n_qubits, self.n_layers, self.measure = n_qubits, n_layers, measure
        self.reupload, self.entangle = reupload, entangle
        self.out_dim = len(measure) * n_qubits
        # same init as qml.qnn.TorchLayer (uniform [0, 2pi)), used by the original run
        self.weights = nn.Parameter(torch.rand(n_layers, n_qubits, 3) * 2 * math.pi)
        self.build_qnode(device_name, noise_p, shots)

    def build_qnode(self, device_name="default.qubit", noise_p=0.0, shots=None):
        N, L, wires = self.n_qubits, self.n_layers, list(range(self.n_qubits))
        dev = qml.device(device_name, wires=N)
        diff = "backprop" if shots is None else "parameter-shift"
        obs_map = {"X": qml.PauliX, "Y": qml.PauliY, "Z": qml.PauliZ}

        def noise():
            if noise_p > 0:
                for q in wires:
                    qml.DepolarizingChannel(noise_p, wires=q)

        @qml.qnode(dev, interface="torch", diff_method=diff)
        def circuit(z, w):
            for l in range(L):
                if self.reupload or l == 0:
                    for q in wires:
                        qml.RY(z[..., q], wires=q)
                    noise()
                for q in wires:
                    qml.Rot(w[l, q, 0], w[l, q, 1], w[l, q, 2], wires=q)
                noise()
                if self.entangle and N > 1:
                    for q in range(N - 1):
                        qml.CNOT(wires=[q, q + 1])
                    qml.CNOT(wires=[N - 1, 0])
                    noise()
            return [qml.expval(obs_map[m](q)) for m in self.measure for q in wires]

        if shots is not None:
            circuit = qml.set_shots(circuit, shots=shots)
        self.circuit = circuit
        self.device_name, self.noise_p, self.shots = device_name, noise_p, shots

    def forward(self, z):
        dt = z.dtype
        with torch.device(z.device):  # default.qubit allocates its state on the default device
            out = self.circuit(z, self.weights)
        return torch.stack(list(out), dim=-1).to(dt)  # [B, D]; default.qubit returns float64


# =========================================================
# full model: shared true-fusion head
# =========================================================
class FusionModel(nn.Module):
    def __init__(self, variant, n_classes):
        super().__init__()
        self.variant = variant
        N = args.n_qubits
        D = args.branch_dim or len(args.measure) * N
        self.backbone = ResNet18Backbone(args.resnet_input) if variant.startswith("resnet18") else TSRCNNBackbone()
        F = self.backbone.out_dim
        self.to_branch = BottleneckProjector(F, N)
        if variant in QUANTUM_VARIANTS:
            self.branch = QuantumBranch(N, args.n_layers, args.measure,
                                        reupload=not args.no_reupload, entangle=not args.no_entangle)
        elif variant in ("cnn_mlp", "resnet18_mlp"):
            self.branch = MLPBranch(N, D)
        elif variant == "cnn_se":
            self.branch = SEBranch(N, D)
        elif variant == "fourier1":
            self.branch = FourierBranch(N, 1)
        elif variant == "fourier2":
            self.branch = FourierBranch(N, 2)
        else:  # cnn, resnet18
            self.branch = ZeroBranch(D)
        Q = self.branch.out_dim
        self.feat_norm = nn.LayerNorm(F)
        self.q_norm = nn.LayerNorm(Q)
        self.q_post = nn.Sequential(nn.Linear(Q, Q), nn.GELU(), nn.Dropout(0.10))
        self.q_scale = nn.Parameter(torch.tensor(1.0))
        self.classifier = nn.Sequential(nn.BatchNorm1d(F + Q), nn.Linear(F + Q, 256), nn.GELU(),
                                        nn.Dropout(0.20), nn.Linear(256, n_classes))

    def forward(self, x):
        feat = self.backbone(x)
        q = self.branch(self.to_branch(feat))
        fused = torch.cat([self.feat_norm(feat), self.q_scale * self.q_post(self.q_norm(q))], dim=1)
        return self.classifier(fused)


def build_optimizer(model):
    lr = args.lr
    groups = [
        {"params": list(model.backbone.parameters()), "lr": lr},
        {"params": list(model.to_branch.parameters()), "lr": lr * 1.25},
        {"params": list(model.branch.parameters()), "lr": lr * 1.5},
        {"params": list(model.feat_norm.parameters()) + list(model.q_norm.parameters())
                   + list(model.q_post.parameters()) + [model.q_scale]
                   + list(model.classifier.parameters()), "lr": lr},
    ]
    groups = [g for g in groups if len(g["params"]) > 0]
    n_opt = sum(t.numel() for g in groups for t in g["params"])
    assert n_opt == count_params(model), f"optimizer covers {n_opt} of {count_params(model)} params"
    return torch.optim.AdamW(groups, weight_decay=args.wd)


# =========================================================
# train / eval
# =========================================================
@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        logits.append(model(x.to(device, non_blocking=True)).float().cpu())
        labels.append(y)
    return torch.cat(logits).numpy(), torch.cat(labels).numpy()


def metrics_from_logits(logits, labels, criterion_cpu, n_classes):
    loss = float(criterion_cpu(torch.from_numpy(logits), torch.from_numpy(labels)).item())
    pred = logits.argmax(1)
    acc, f1 = acc_macro_f1(labels, pred, n_classes)
    return {"loss": loss, "acc": acc, "macro_f1": f1}


@torch.no_grad()
def measure_latency(model, device, n_warm=10, n_rep=50):
    model.eval()
    out = {}
    for bs in (1, 64):
        x = torch.randn(bs, 3, IMG_SIZE, IMG_SIZE, device=device)
        for _ in range(n_warm):
            model(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_rep):
            model(x)
        torch.cuda.synchronize()
        out[f"ms_per_batch_bs{bs}"] = 1000 * (time.perf_counter() - t0) / n_rep
        out[f"ms_per_sample_bs{bs}"] = out[f"ms_per_batch_bs{bs}"] / bs
    return out


def main():
    summary_path = os.path.join(OUT_DIR, "summary.json")
    if os.path.exists(summary_path) and not args.overwrite:
        print(f"[skip] {summary_path} exists")
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    set_all_seeds(args.seed)

    # ---------------- data ----------------
    t0 = time.time()
    train_s, val_s, dev_s, test_s, class_names = build_splits(args.seed)
    n_classes = len(class_names)
    counts = {k: np.bincount([y for _, y in s], minlength=n_classes).tolist()
              for k, s in (("train", train_s), ("val", val_s), ("dev", dev_s), ("test", test_s))}
    print(f"[run] {RUN_NAME} seed={args.seed} -> {OUT_DIR}")
    for c in range(n_classes):
        print(f"  {c} {class_names[c]:42s} train={counts['train'][c]:5d} val={counts['val'][c]:4d} "
              f"dev={counts['dev'][c]:5d} test={counts['test'][c]:6d}")
    train_ds = InMemoryJPEGCrops(train_s, augment=True)
    val_ds, dev_ds, test_ds = (InMemoryJPEGCrops(s) for s in (val_s, dev_s, test_s))
    train_ld = make_loader(train_ds, args.batch_size, True)
    eval_bs = max(256, args.batch_size * 2)
    val_ld, dev_ld, test_ld = (make_loader(d, eval_bs, False) for d in (val_ds, dev_ds, test_ds))
    print(f"[data] loaded in {time.time() - t0:.1f}s")

    # ---------------- model ----------------
    criterion = nn.CrossEntropyLoss(weight=ce_weights(train_s, n_classes, device), label_smoothing=args.label_smooth)
    criterion_cpu = nn.CrossEntropyLoss(weight=criterion.weight.cpu(), label_smoothing=args.label_smooth)
    model = FusionModel(args.variant, n_classes).to(device)
    params = {
        "total": count_params(model), "backbone": count_params(model.backbone),
        "to_branch": count_params(model.to_branch), "branch": count_params(model.branch),
        "fusion_head": count_params(model) - count_params(model.backbone)
                       - count_params(model.to_branch) - count_params(model.branch),
    }
    print(f"[params] {params}")
    optimizer = build_optimizer(model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ---------------- train ----------------
    hist = defaultdict(list)
    best = {"score": -1.0, "epoch": -1, "state": None}
    wait = 0
    torch.cuda.reset_peak_memory_stats(device)
    for ep in range(1, args.epochs + 1):
        model.train()
        torch.cuda.synchronize()
        te = time.perf_counter()
        tot, n, yt, yp = 0.0, 0, [], []
        for bi, (x, y) in enumerate(train_ld):
            if args.max_train_batches and bi >= args.max_train_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tot += loss.item() * x.size(0)
            n += x.size(0)
            yt.append(y.cpu())
            yp.append(logits.argmax(1).cpu())
        torch.cuda.synchronize()
        epoch_time = time.perf_counter() - te
        scheduler.step()
        tr_acc, tr_f1 = acc_macro_f1(torch.cat(yt).numpy(), torch.cat(yp).numpy(), n_classes)

        tv = time.perf_counter()
        m_val = metrics_from_logits(*predict(model, val_ld, device), criterion_cpu, n_classes)
        m_dev = metrics_from_logits(*predict(model, dev_ld, device), criterion_cpu, n_classes)
        eval_time = time.perf_counter() - tv

        hist["epoch"].append(ep)
        hist["train_loss"].append(tot / max(n, 1))
        hist["train_acc"].append(tr_acc)
        hist["train_macro_f1"].append(tr_f1)
        for k, v in m_val.items():
            hist[f"val_{k}"].append(v)
        for k, v in m_dev.items():
            hist[f"dev_{k}"].append(v)
        hist["epoch_train_time_s"].append(epoch_time)
        hist["epoch_eval_time_s"].append(eval_time)
        hist["q_scale"].append(float(model.q_scale.detach()))
        print(f"ep {ep:02d} | train {hist['train_loss'][-1]:.4f}/{tr_acc:.4f}/{tr_f1:.4f} | "
              f"val {m_val['acc']:.4f}/{m_val['macro_f1']:.4f} | dev {m_dev['acc']:.4f}/{m_dev['macro_f1']:.4f} | "
              f"{epoch_time:.1f}s+{eval_time:.1f}s", flush=True)

        score = (m_dev if args.select_on == "dev" else m_val)["macro_f1"]
        if score > best["score"]:
            best = {"score": score, "epoch": ep, "state": deepcopy(model.state_dict())}
            wait = 0
        else:
            wait += 1
            if wait >= args.early_stop:
                print(f"[early stop] no {args.select_on} Macro-F1 improvement for {args.early_stop} epochs")
                break
    peak_mem_mb = torch.cuda.max_memory_allocated(device) / 2**20

    # ---------------- final evaluation ----------------
    model.load_state_dict(best["state"])
    dev_logits, dev_y = predict(model, dev_ld, device)
    test_logits, test_y = predict(model, test_ld, device)
    m_dev = metrics_from_logits(dev_logits, dev_y, criterion_cpu, n_classes)
    m_test = metrics_from_logits(test_logits, test_y, criterion_cpu, n_classes)
    latency = measure_latency(model, device)
    print(f"[best ep {best['epoch']}] dev acc={m_dev['acc']:.4f} f1={m_dev['macro_f1']:.4f} | "
          f"TEST acc={m_test['acc']:.4f} f1={m_test['macro_f1']:.4f} loss={m_test['loss']:.4f}")

    summary = {
        "run_name": RUN_NAME, "variant": args.variant, "seed": args.seed, "args": vars(args),
        "class_names": class_names, "selected_classes": SELECTED_CLASSES, "counts": counts,
        "best_epoch": best["epoch"], "epochs_run": len(hist["epoch"]),
        "dev": m_dev, "test": m_test,
        "dev_per_class_f1": per_class_f1(dev_y, dev_logits.argmax(1), n_classes).tolist(),
        "test_per_class_f1": per_class_f1(test_y, test_logits.argmax(1), n_classes).tolist(),
        "params": params,
        "quantum_params": count_params(model.branch) if args.variant in QUANTUM_VARIANTS else 0,
        "mean_epoch_train_time_s": float(np.mean(hist["epoch_train_time_s"])),
        "mean_epoch_eval_time_s": float(np.mean(hist["epoch_eval_time_s"])),
        "peak_gpu_mem_mb": peak_mem_mb, "latency": latency,
        "env": {"torch": torch.__version__, "pennylane": qml.__version__,
                "gpu": torch.cuda.get_device_name(0), "q_backend": "default.qubit/backprop/broadcast"},
    }
    with open(os.path.join(OUT_DIR, "history.json"), "w") as f:
        json.dump(hist, f, indent=1)
    np.savez_compressed(os.path.join(OUT_DIR, "arrays.npz"), dev_logits=dev_logits, dev_y=dev_y,
                        test_logits=test_logits, test_y=test_y)
    torch.save(best["state"], os.path.join(OUT_DIR, "best_model.pt"))
    with open(summary_path, "w") as f:  # written last: its presence marks a finished run
        json.dump(summary, f, indent=1)
    print(f"[saved] {OUT_DIR}")


if __name__ == "__main__":
    main()
