# prune_and_plot.py
import torch, copy, argparse, os
import torch.nn.utils.prune as prune
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fvcore.nn import FlopCountAnalysis
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from datasets.jet_dataset import LabelledJetDataset
from models.pointnet import PointNetPPEncoder
from models.classifier import JetClassifier


def compute_flops(model, max_points=512, device='cpu'):
    """Estimate FLOPS for one forward pass."""
    dummy = torch.zeros(1, max_points, 3).to(device)
    flops = FlopCountAnalysis(model, dummy)
    return flops.total()


def evaluate(model, loader, device):
    """Return AUC-ROC and accuracy on loader."""
    model.eval()
    probs_all, labels_all, correct, total = [], [], 0, 0
    with torch.no_grad():
        for pts, labels in loader:
            pts, labels = pts.to(device), labels.to(device)
            logits = model(pts)
            probs  = logits.softmax(-1)[:, 1].cpu()
            preds  = logits.argmax(-1)
            correct      += (preds == labels).sum().item()
            total        += labels.size(0)
            probs_all.extend(probs.tolist())
            labels_all.extend(labels.cpu().tolist())
    acc = correct / total
    auc = roc_auc_score(labels_all, probs_all)
    return 1 - acc, auc   # return error (not accuracy)


def prune_model(model, ratio):
    """Apply global magnitude pruning at given ratio. Returns pruned copy."""
    m = copy.deepcopy(model)
    params_to_prune = [
        (mod, 'weight') for mod in m.modules()
        if isinstance(mod, (torch.nn.Linear, torch.nn.Conv2d))
    ]
    if ratio > 0 and len(params_to_prune) > 0:
        prune.global_unstructured(
            params_to_prune,
            pruning_method=prune.L1Unstructured,
            amount=ratio
        )
        # make pruning permanent
        for mod, name in params_to_prune:
            prune.remove(mod, name)
    return m


def run(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    test_loader = DataLoader(
        LabelledJetDataset(args.data_dir, 'test', args.max_points),
        batch_size=64, shuffle=False, num_workers=4
    )

    encoder = PointNetPPEncoder(args.latent_dim)
    model   = JetClassifier(encoder, args.latent_dim)
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu'))
    model.to(device)

    ratios  = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    results = []

    for ratio in ratios:
        pruned      = prune_model(model, ratio).to(device)
        flops       = compute_flops(pruned, args.max_points, device)
        error, auc  = evaluate(pruned, test_loader, device)
        results.append({'ratio': ratio, 'flops': flops,
                         'error': error, 'auc': auc})
        print(f'ratio={ratio:.0%}  FLOPS={flops/1e6:.1f}M  error={error:.4f}  AUC={auc:.4f}')

    # ── plot ─────────────────────────────────────────
    flops_list = [r['flops']/1e6 for r in results]
    error_list = [r['error']     for r in results]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(flops_list, error_list, 'o-', linewidth=2,
            markersize=7, color='#2E75B6', label='PointNet++ (Phase 1)')
    for r in results:
        ax.annotate(f"{r['ratio']:.0%}",
                    (r['flops']/1e6, r['error']),
                    textcoords='offset points', xytext=(6, 4), fontsize=8)
    ax.set_xlabel('FLOPS (millions)', fontsize=12)
    ax.set_ylabel('Classification error (1 - accuracy)', fontsize=12)
    ax.set_title('Pruning: FLOPS vs Error — PointNet++ Baseline', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    os.makedirs('plots', exist_ok=True)
    plt.savefig('plots/flops_vs_error.png', dpi=150)
    print('Plot saved to plots/flops_vs_error.png')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir',   required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--max_points', type=int, default=512)
    p.add_argument('--latent_dim', type=int, default=128)
    run(p.parse_args())
