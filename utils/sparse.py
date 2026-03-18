# utils/sparse.py
import torch
import numpy as np


def image_to_points(img: torch.Tensor, max_points: int = 512) -> torch.Tensor:
    """
    img shape: (H, W, 8)  — channels last, 8 channels
    Strategy: take max across all 8 channels — captures full jet energy
    """
    energy_map = img.max(dim=-1).values        # (H, W) ← max across all 8 channels
    H, W = energy_map.shape

    rows, cols = torch.where(energy_map > 0)         # active pixel coords

    if len(rows) == 0:
        return torch.zeros(max_points, 3)            # safeguard

    energy = energy_map[rows, cols]

    # Normalise all dimensions to [0, 1]
    rows_n   = rows.float()   / (H - 1)
    cols_n   = cols.float()   / (W - 1)
    energy_n = energy         / (energy.max() + 1e-8)

    points = torch.stack([rows_n, cols_n, energy_n], dim=1)  # (N, 3)

    N = points.shape[0]
    if N >= max_points:
        # keep highest-energy points — most physically meaningful
        idx    = torch.argsort(energy_n, descending=True)[:max_points]
        points = points[idx]
    else:
        # zero-pad to fixed size
        pad    = torch.zeros(max_points - N, 3)
        points = torch.cat([points, pad], dim=0)

    return points                                     # (max_points, 3)
