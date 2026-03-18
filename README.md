# GSoC 2025 — ML4SCI / CMS: End-to-End Event Classification with Sparse Neural Networks

## Phase 1 — PointNet++ Baseline Pipeline

Binary classification of quark vs gluon jets from sparse 125×125 calorimeter images using a PointNet++ encoder with unsupervised pretraining and pruning analysis.

### Architecture

```
125×125 Calorimeter Image
        │
        ▼
image_to_points()          ── sparse image → (N, 3) point cloud
        │
        ▼
PointNetPPEncoder          ── 2× Set Abstraction → global max pool → (B, 128)
        │
  ┌─────┴──────┐
  ▼            ▼
FoldingDecoder   JetClassifier
(pretrain)       (fine-tune)
```

### Project Structure

```
E2E/
├── utils/sparse.py           # image_to_points() converter
├── datasets/jet_dataset.py   # HDF5 dataset classes
├── models/
│   ├── pointnet.py           # SA layers + PointNetPPEncoder
│   ├── autoencoder.py        # FoldingDecoder + chamfer_loss
│   └── classifier.py         # JetClassifier head
├── train_pretrain.py         # Stage 1: unsupervised pretraining
├── train_finetune.py         # Stage 2: classification fine-tuning
├── prune_and_plot.py         # Pruning sweep + FLOPS vs error plot
├── tests/smoke_test.py       # Shape / import verification
└── requirements.txt
```

### Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Pretrain encoder (unsupervised)
python train_pretrain.py --data_dir ./data/unlabelled --epochs 50

# 3. Fine-tune classifier
python train_finetune.py --data_dir ./data/labelled --checkpoint ./checkpoints/encoder_best.pt --epochs 30

# 4. Pruning sweep
python prune_and_plot.py --data_dir ./data/labelled --checkpoint ./checkpoints/classifier_best.pt
```

### Deliverables

| Deliverable | File |
|---|---|
| Pretrained encoder | `checkpoints/encoder_best.pt` |
| Fine-tuned classifier | `checkpoints/classifier_best.pt` |
| FLOPS vs error plot | `plots/flops_vs_error.png` |

### Phase 2 Integration

Phase 2 replaces `PointNetPPEncoder` with `QuadtreeSparseEncoder`. Both share the same `(B, N, 3) → (B, 128)` interface — change one import line in `train_finetune.py`:

```python
# Phase 1:
from models.pointnet import PointNetPPEncoder as Encoder
# Phase 2:
from phase2.sparse_encoder import QuadtreeSparseEncoder as Encoder
```

## References

- [1] FoldingNet (Yang et al. 2017) — our `FoldingDecoder` in `models/autoencoder.py` implements the folding-based reconstruction from this paper.
- [2] Submanifold Sparse CNN (Graham & van der Maaten 2017) — our pipeline operates strictly on active pixel coordinates, never on empty space.

