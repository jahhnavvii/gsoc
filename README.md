# Sparse Neural Networks for Particle Jet Classification

### Efficient point-cloud and graph-based deep learning for high-energy physics image data

**Devarpalli Jahnavi** · [jahhnavvii@gmail.com](mailto:jahhnavvii@gmail.com) · [github.com/jahhnavvii](https://github.com/jahhnavvii)

---

## Overview

CMS (Compact Muon Solenoid) calorimeter images are 125×125 pixels across 8 detector channels — but on average only **2-3% of pixels carry any energy signal**. Dense neural networks process all 125,000 values per image regardless of content, spending the overwhelming majority of their computation on empty regions. At LHC production data rates, this isn't just an efficiency nicety — it's a real bottleneck.

This project builds a two-phase deep learning pipeline for **quark vs. gluon jet classification** that converts these sparse images into point clouds and processes only the active regions. The result is an architecture that is simultaneously **smaller, faster, and more accurate** than a dense CNN-style baseline.

| Model | Test AUC | FLOPS | vs. Baseline |
|---|---|---|---|
| PointNet++ (Phase 1, dense baseline) | 0.7648 | 24.6M | baseline |
| **SparseMLP (Phase 2)** | **0.7955** | **5.9M** | **4.2× fewer FLOPS, +3.9% AUC** |
| DGCNN (Phase 2) | 0.7738 | 8.2M | 3.0× fewer FLOPS, +1.2% AUC |

**Key finding:** SparseMLP at 50% pruning (AUC 0.7969) still outperforms the unpruned dense baseline (AUC 0.7648) — the sparse architecture has better inductive bias for this data, not just fewer parameters.

---

## Motivation: Why Sparse Representations, and Why Quadtrees

Particle jets deposit energy in small, localized clusters within a 125×125 grid — most of the image is empty by physical necessity, not noise. Treating it as a dense image forces a CNN to "search" the whole grid for signal that occupies a tiny fraction of it.

Converting each image to a **point cloud of only its active pixels** removes this waste at the input level: 125,000 values become roughly 900, a ~140× compression with zero information loss.

The next question was *how* a model should process that point cloud. The approach here uses a **quadtree** — a recursive spatial decomposition that subdivides the image into quadrants and immediately discards any quadrant with no signal. What remains is a tree whose leaves correspond exactly to the energy-carrying regions of the jet.

This isn't an arbitrary choice of data structure. The **anti-kt jet clustering algorithm** — the standard benchmark for jet reconstruction at CMS — clusters particles in a hierarchical, tree-like manner based on proximity and momentum. A quadtree decomposition mirrors that same hierarchical structure. The representation and the underlying physics are aligned, which is part of why the sparse models outperform the dense baseline rather than just matching it more cheaply.

A second, smaller but impactful design decision: most of the early pipeline collapsed all 8 detector channels into a single energy map. Channel 1 (`track_pT`) measures **charged particle momentum**, which is physically distinct from energy deposition. Adding it as a separate 4th feature in the point cloud improved all three models, with DGCNN benefiting most (AUC 0.707 → 0.774).

---

## Dataset

The dataset consists of simulated CMS calorimeter images:

- **Unlabelled set:** 60,000 events, shape `(60000, 125, 125, 8)`, channels-last — used for unsupervised pretraining.
- **Labelled set:** 10,000 events with binary labels (`quark = 0`, `gluon = 1`) — used for supervised fine-tuning and evaluation.

Each event is an 8-channel "image" representing energy deposits and track information across the calorimeter. Channel activity varies enormously — channel 4 (the dominant calorimeter layer) averages ~725 active pixels per event, while channel 0 averages only ~45 — which is why the channels are combined carefully (via max-pooling for the energy map, with `track_pT` kept separate) rather than collapsed naively.

On average, **quark jets activate ~3.9% of pixels and gluon jets ~5.9%** — gluon jets are measurably "busier," which is part of the physical signal the models learn to pick up on.

> Data source: simulated CMS open-data-style calorimeter images (HDF5 format), distributed for the ML4SCI "End-to-End Event Classification" research task.

---

## Papers This Project Builds On

**[1] FoldingNet: Point Cloud Auto-encoder via Deep Grid Deformation** — Yang, Feng, Shen, Tian (2018). [arXiv:1712.07262](https://arxiv.org/abs/1712.07262)
Introduces a decoder that reconstructs a point cloud by "folding" a fixed 2D grid through learned transformations conditioned on a latent code, rather than generating points independently. Used here as `FoldingDecoder` to reconstruct jet point clouds from a 128-d latent vector during unsupervised pretraining — the reconstruction loss (Chamfer Distance) teaches the PointNet++ encoder to produce representations that capture the geometric structure of a jet without needing any labels.

**[2] Submanifold Sparse Convolutional Networks** — Graham & van der Maaten (2017). [arXiv:1706.01307](https://arxiv.org/abs/1706.01307)
Establishes the core principle behind sparse convolutional networks: restrict computation to locations where input data actually exists, rather than computing (and wasting effort on) zero-valued regions. This project doesn't implement the full sparse-convolution machinery (hardware-level sparse convs via MinkowskiEngine were attempted but hit a CUDA 12.8 incompatibility — see Limitations), but `SparseMLP` implements the same *principle* in pure PyTorch: a shared MLP applied only to active-pixel coordinates, with multi-scale max-pooling standing in for the multi-resolution feature aggregation that sparse convolutions provide.

**PointNet++** (Qi et al., 2017) — the baseline encoder architecture, using Set Abstraction layers (farthest-point sampling + ball-query grouping + local PointNet) to build a hierarchical point cloud representation. Used as the Phase 1 dense-baseline encoder for comparison against the Phase 2 sparse architectures.

**DGCNN / Dynamic Graph CNN** (Wang et al., 2019) — used as the second Phase 2 encoder. Builds a k-nearest-neighbour graph over the active points and applies edge convolutions, rebuilding the graph in feature space after every layer so deeper layers group points by learned semantic similarity rather than raw spatial proximity.

**anti-kt jet clustering algorithm** (Cacciari, Salam, Soyez, 2008) — the standard sequential recombination algorithm for jet reconstruction at CMS/ATLAS. Referenced here as the physical justification for the quadtree's hierarchical spatial decomposition (see Motivation above).

---

## How It Works

### 1. Input Representation
Every 125×125×8 image is converted to a point cloud before entering any model. Only non-zero pixels are extracted. Each active pixel becomes a 4-dimensional point:

```
(row_norm, col_norm, energy_norm, track_pT_norm)
```

- **energy** = max across all 8 detector channels (captures the dominant signal at each pixel)
- **track_pT** = channel 1, kept separate (captures charged particle momentum)
- Coordinates and values normalised to [0, 1], points sorted by energy descending, padded to a fixed size of 512.

### 2. Phase 1 — PointNet++ Baseline
- **Unsupervised pretraining** on the 60,000-event unlabelled set using Chamfer Distance loss between the input point cloud and a FoldingNet-style reconstruction. Loss decreased from 0.053 (epoch 1) to 0.011 (epoch 50), indicating the encoder learns meaningful jet geometry without labels.
- **Supervised fine-tuning** on the 10,000-event labelled set. Early experiments showed a val/test AUC gap of ~0.039 (overfitting on ~8,000 training samples). This was addressed with BatchNorm in the classifier head, increased dropout (0.3 → 0.5), and data augmentation (random rotation in the detector plane, energy jitter, point dropout), closing the gap to under 0.005.

### 3. Phase 2 — Quadtree-Guided Sparse Architectures
The quadtree recursively subdivides each image and prunes empty quadrants, leaving only the jet-dense regions for the model to process (see Motivation above).

- **SparseMLP** — a three-layer shared MLP applied only to active-pixel coordinates from the quadtree's surviving regions, with multi-scale max-pooling at each layer depth to capture fine, mid, and coarse jet structure. Implements the core principle of [2].
- **DGCNN** — treats active pixels as graph nodes with dynamic k-nearest-neighbour edges (k=10), rebuilt after every layer in feature space.

Both encoders share the same interface as the Phase 1 encoder: `(B, N, 4) → (B, 128)`, feeding into a shared `JetClassifier` head (Linear → BN → ReLU → Dropout, ×2, → Linear(2)).

### 4. Pruning Analysis
Global L1 magnitude pruning was applied at ratios from 0% to 90% across all three models, with FLOPS and classification error tracked at each ratio (Phase 1 and Phase 2 FLOPS measured via `fvcore` profiling; DGCNN's graph operations aren't traceable by `fvcore`, so its FLOPS figure is an estimate pending a custom counter).

---

## Engineering Notes

A few implementation details worth highlighting:

- **1000× training speedup via caching.** Initial Phase 2 training took ~10 minutes/epoch because the quadtree decomposition was being recomputed on every sample, every epoch. Pre-computing all point clouds once at dataset initialisation (`CachedLabelledDataset`) dropped per-batch time from 5.9s to 0.006s.
- **MinkowskiEngine compatibility.** Hardware-level sparse convolutions via MinkowskiEngine failed to compile against CUDA 12.8 (incompatible Thrust API calls in v0.5.4). The sparse operations were reimplemented in pure PyTorch using scatter-based pooling, producing the same mathematical result. A Linux-based MinkowskiEngine integration is a planned follow-up.
- **Environment debugging.** On Windows, `torch-cluster` (required by DGCNN's `DynamicEdgeConv`) silently installed into the system Python instead of the active conda environment, producing a misleading `.pyd` path error. Resolved by running all training from an explicitly-activated `cms_sparse` conda environment.

---

## Repository Structure

```
sparse-jet-classification/
│
├── utils/
│   └── sparse.py               # image_to_points() — converts image to (512, 4) point cloud
│
├── datasets/
│   └── jet_dataset.py          # UnlabelledJetDataset, LabelledJetDataset, CachedLabelledDataset
│
├── models/
│   ├── pointnet.py             # FPS, ball query, Set Abstraction, PointNetPPEncoder
│   ├── autoencoder.py          # FoldingDecoder, JetAutoencoder, chamfer_loss
│   └── classifier.py           # JetClassifier — shared head for any encoder
│
├── phase2/
│   ├── quadtree.py              # Recursive quadtree — prunes empty image regions
│   ├── sparse_encoder.py        # SparseMLP + DGCNNEncoder — both output (B, 128)
│   └── train_hybrid.py          # Phase 2 training script
│
├── notebooks/
│   ├── Phase1_Results.ipynb     # Phase 1 evaluation — ROC, confusion matrix, pruning
│   └── Phase2_Results.ipynb     # Phase 2 evaluation — all 3 models compared
│
├── plots/
│   ├── flops_vs_error_all_models.png
│   ├── roc_comparison_all_models.png
│   └── confusion_all_models.png
│
├── train_pretrain.py            # Unsupervised pretraining — Chamfer Distance loss
├── train_finetune.py            # Supervised fine-tuning — augmentation + cosine LR
└── prune_and_plot.py            # Pruning sweep + FLOPS vs error plot
```

---

## Reproduce

### Setup
```bash
conda create -n cms_sparse python=3.10
conda activate cms_sparse
pip install torch==2.6.0+cu118 -f https://download.pytorch.org/whl/torch_stable.html
pip install torch-geometric torch-scatter torch-sparse torch-cluster \
    -f https://data.pyg.org/whl/torch-2.6.0+cu118.html
pip install h5py scikit-learn matplotlib seaborn pandas fvcore
```

### Data
Place datasets in:
```
data/unlabelled/Dataset_Specific_Unlabelled.h5
data/labelled/Dataset_Specific_labelled_full_only_for_2i.h5
```

### Training
```bash
# Phase 1 — pretrain encoder
python train_pretrain.py --data_dir ./data/unlabelled --epochs 50 --batch_size 32

# Phase 1 — fine-tune classifier
python train_finetune.py --data_dir ./data/labelled \
    --checkpoint ./checkpoints/encoder_best.pt \
    --epochs 50 --batch_size 16

# Phase 2 — SparseMLP
python phase2/train_hybrid.py --model sparse_mlp \
    --data_dir ./data/labelled --epochs 50 --batch_size 16

# Phase 2 — DGCNN
python phase2/train_hybrid.py --model dgcnn \
    --data_dir ./data/labelled --epochs 50 --batch_size 16

# Pruning analysis (FLOPS vs error)
python prune_and_plot.py
```

### Notebooks
```bash
jupyter notebook notebooks/Phase1_Results.ipynb
jupyter notebook notebooks/Phase2_Results.ipynb
```

---

## Results in Detail

| Metric | Before fixes | After fixes |
|---|---|---|
| Val AUC | 0.777 | 0.791 |
| Test AUC | 0.739 | 0.765 |
| Val/test gap | 0.039 | 0.004 |

| Model | Test AUC | FLOPS | Notes |
|---|---|---|---|
| PointNet++ (Phase 1) | 0.765 | 24.6M | Dense baseline |
| SparseMLP (Phase 2) | 0.796 | 5.9M | 4.2× fewer FLOPS, higher AUC than baseline |
| DGCNN (Phase 2) | 0.774 | 8.2M | 3.0× fewer FLOPS, higher AUC than baseline (FLOPS estimated) |

---

## Limitations & Future Work

- **DGCNN FLOPS are estimated**, not measured — `fvcore` cannot trace dynamic graph operations. A custom FLOPS counter for `DynamicEdgeConv` would make the Phase 1 vs. Phase 2 comparison fully rigorous.
- **MinkowskiEngine integration** for true hardware-accelerated sparse convolutions remains unimplemented (CUDA 12.8 incompatibility); the current `SparseMLP` achieves the same compute-reduction principle in pure PyTorch but without kernel-level speedups.
- **Multi-class extension** (top quark / W boson / QCD jets) would test whether the efficiency gains generalise beyond binary quark/gluon discrimination.
- **Full unlabelled dataset and ONNX/TorchScript export** for deployment-ready inference are natural next steps.

---

## Tech Stack

PyTorch 2.6 · PyTorch Geometric · CUDA 12.8 · h5py · scikit-learn · fvcore · Python 3.10
