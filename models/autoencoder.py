# models/autoencoder.py
import torch
import torch.nn as nn
from models.pointnet import PointNetPPEncoder, square_distance


class FoldingDecoder(nn.Module):
    """Folding-based decoder. Expands latent → point cloud. Discarded after pretraining."""
    def __init__(self, latent_dim=128, num_points=512):
        super().__init__()
        self.num_points = num_points
        import math
        g = math.ceil(num_points**0.5)           # ceil so g*g >= num_points
        xs, ys = torch.meshgrid(
            torch.linspace(0, 1, g),
            torch.linspace(0, 1, g),
            indexing='ij'
        )
        grid = torch.stack([xs.flatten(), ys.flatten()], 1)
        self.register_buffer('grid', grid[:num_points])  # truncate to exact size
        self.fold = nn.Sequential(
            nn.Linear(latent_dim + 2, 128), nn.ReLU(inplace=True),
            nn.Linear(128, 128),             nn.ReLU(inplace=True),
            nn.Linear(128, 3)                # row, col, energy
        )

    def forward(self, z):
        B    = z.shape[0]
        grid = self.grid.unsqueeze(0).expand(B, -1, -1)         # (B, N, 2)
        z_   = z.unsqueeze(1).expand(-1, self.num_points, -1)   # (B, N, D)
        return self.fold(torch.cat([z_, grid], dim=-1))          # (B, N, 3)


class JetAutoencoder(nn.Module):
    def __init__(self, latent_dim=128, num_points=512):
        super().__init__()
        self.encoder = PointNetPPEncoder(latent_dim)
        self.decoder = FoldingDecoder(latent_dim, num_points)

    def forward(self, points):
        z = self.encoder(points)
        return self.decoder(z), z


def chamfer_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Chamfer Distance — symmetric reconstruction loss for point clouds.
    For each point in pred: find nearest in target (and vice versa).
    pred, target: (B, N, 3)
    """
    dist = square_distance(pred, target)    # (B, N, N)
    return dist.min(dim=2)[0].mean() + dist.min(dim=1)[0].mean()
