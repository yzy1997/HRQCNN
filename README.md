# HRQCNN: Hybrid Quantum-Classical Feature Enhancement via Data Re-Uploading

Core training and evaluation pipeline for the multi-seed MTSD experiments in the paper
*Hybrid Quantum-Classical Feature Enhancement via Data Re-Uploading*.

HRQCNN runs a shallow data re-uploading (RU) parameterized quantum circuit in parallel with a
convolutional backbone. The Pauli expectation values of the circuit are concatenated with the
classical features and passed to a fusion head. All baselines share the same pipeline and differ
only in the side branch, so the quantum branch can be compared directly with classical branches
of the same output dimension.

## Pipeline

```
MTSD (official release)
  └─ build_mtsd_subset.py   crop and cache the 10-class long-tailed subset (64x64 JPEG crops)
      └─ make_tasks.py      generate one argument line per run (variant, seed, circuit config)
          └─ train_mtsd.py  train one model, select on the DEV set, evaluate on the test set
              └─ paired_ttest.py   two-sided paired t-test over seeds
```

| File | Purpose |
|---|---|
| `build_mtsd_subset.py` | Builds the 10-class subset (MTSD class ids 7, 11, 15, 89, 90, 151, 165, 198, 272, 328) from the official MTSD annotations and splits. |
| `train_mtsd.py` | Trains and evaluates one variant for one seed. Writes `summary.json`, `history.json`, `arrays.npz` and `best_model.pt`. |
| `make_tasks.py` | Generates the experiment grid of the paper: configuration search, main comparison, ablations and depth ablation. |
| `paired_ttest.py` | Paired t-test on test Macro-F1 between two runs, paired by seed. |
| `run_example.sh` | Minimal end-to-end example. |

### Variants (`--variant`)

| Variant | Backbone | Side branch |
|---|---|---|
| `cnn` | small CNN | none |
| `cnn_mlp` | small CNN | MLP |
| `cnn_se` | small CNN | SE gate (CNN + SENet) |
| `hrqcnn` | small CNN | data re-uploading PQC (proposed) |
| `fourier1` / `fourier2` | small CNN | fixed first- / second-order Fourier features of the angles |
| `resnet18` / `resnet18_q` / `resnet18_mlp` | ImageNet ResNet-18 | none / PQC / MLP |

Circuit options: `--n_qubits`, `--n_layers`, `--measure` (e.g. `ZXZ`, `ZY`, `XYZ`),
`--no_reupload` (single encoding), `--no_entangle` (remove the CNOT ring).
The defaults are the configuration reported in the paper: N = 6 qubits, L = 2 layers, `ZXZ` readout.

## Requirements

Python 3.10+ and a CUDA GPU. The paper's experiments used PyTorch 2.13 (CUDA 12.6),
torchvision 0.28 and PennyLane 0.45.

```
pip install -r requirements.txt
```

## Data

Download the datasets from their official sources:

- MTSD: https://www.mapillary.com/dataset/trafficsign
- GTSRB: https://benchmark.ini.rub.de/gtsrb_dataset.html
- CTSDB: https://nlpr.ia.ac.cn/pal/trafficdata/recognition.html

This repository covers the MTSD experiments. Place the fully annotated MTSD release as

```
data/mtsd/
  images/
  mtsd_v2_fully_annotated/annotations/
  mtsd_v2_fully_annotated/splits/{train,val}.txt
```

and build the subset:

```
python build_mtsd_subset.py --root data/mtsd --img_size 64
```

The official MTSD validation split is used as the test set. Model selection uses a held-out
development set built from the training data, so the test set is never used for selection.

## Reproducing the paper

```
# main comparison and ablations at the selected configuration (5 or 3 seeds per run)
python make_tasks.py --stage 1 --q 6 --l 2 --m ZXZ
# depth ablation: RU and entanglement at L = 3, 4
python make_tasks.py --stage 2 --q 6 --m ZXZ

# run every line of a task file, e.g. sequentially:
while read -r args; do python train_mtsd.py $args; done < tasks/stage1.txt

# paired t-test, e.g. HRQCNN versus CNN-only
python paired_ttest.py runs_unified/hrqcnn_q6_l2_ZXZ_ru1_ent1 runs_unified/cnn
```

Runs whose `summary.json` already exists are skipped, so an interrupted grid can be resumed.
GPU kernels are not fully deterministic, so repeated runs with the same seed can differ slightly.
