# models/pointnet.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


# ── geometry helpers ─────────────────────────────────

def square_distance(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Pairwise squared L2 distance. src,dst: (B,N,3) → (B,N,M)"""
    dist  = -2 * torch.bmm(src, dst.permute(0, 2, 1))
    dist +=  (src**2).sum(-1, keepdim=True)
    dist +=  (dst**2).sum(-1).unsqueeze(1)
    return dist


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather points by index. idx: (B,...) → (B,...,C)"""
    B   = points.shape[0]
    vs  = [B] + [1]*(idx.dim()-1)
    rs  = [1] + list(idx.shape[1:])
    bi  = torch.arange(B, device=points.device).view(vs).repeat(rs)
    return points[bi, idx, :]


def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """FPS: pick npoint maximally spread centroids. (B,N,3) → (B,npoint)"""
    B, N, _   = xyz.shape
    device    = xyz.device
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=device)
    distance  = torch.full((B, N), 1e10, device=device)
    farthest  = torch.randint(0, N, (B,), device=device)
    for i in range(npoint):
        centroids[:, i] = farthest
        c        = xyz[torch.arange(B, device=device), farthest].unsqueeze(1)
        dist     = ((xyz - c)**2).sum(-1)
        distance = torch.minimum(distance, dist)
        farthest = distance.argmax(-1)
    return centroids


def ball_query(radius: float, nsample: int,
               xyz: torch.Tensor, new_xyz: torch.Tensor) -> torch.Tensor:
    """Find nsample neighbours within radius for each centroid."""
    B, N, _ = xyz.shape
    S       = new_xyz.shape[1]
    device  = xyz.device
    idx     = torch.arange(N, device=device).view(1, 1, N).expand(B, S, N).clone()
    sq      = square_distance(new_xyz, xyz)
    idx[sq > radius**2] = N                          # sentinel
    idx     = idx.sort(dim=2)[0][:, :, :nsample]
    first   = idx[:, :, 0:1].expand_as(idx)
    idx[idx == N] = first[idx == N]
    return idx


# ── Set Abstraction ──────────────────────────────────

class PointNetSetAbstraction(nn.Module):
    """
    PointNet++ Set Abstraction Layer.
    1. Sample npoint centroids via FPS
    2. Group nsample neighbours within radius
    3. Apply PointNet MLP to each group
    4. Max-pool → one feature vector per centroid
    """
    def __init__(self, npoint, radius, nsample, in_channel, mlp):
        super().__init__()
        self.npoint  = npoint
        self.radius  = radius
        self.nsample = nsample
        layers, last = [], in_channel + 3   # +3 for relative xyz
        for out_c in mlp:
            layers += [nn.Conv2d(last, out_c, 1, bias=False),
                       nn.BatchNorm2d(out_c), nn.ReLU(inplace=True)]
            last = out_c
        self.mlp_convs  = nn.Sequential(*layers)
        self.out_channels = last

    def forward(self, xyz, points=None):
        B, N, _ = xyz.shape
        fps_idx  = farthest_point_sample(xyz, self.npoint)    # (B, npoint)
        new_xyz  = index_points(xyz, fps_idx)                  # (B, npoint, 3)
        idx      = ball_query(self.radius, self.nsample, xyz, new_xyz)
        g_xyz    = index_points(xyz, idx)                      # (B, np, ns, 3)
        g_xyz   -= new_xyz.unsqueeze(2)                        # relative coords
        if points is not None:
            grouped = torch.cat([g_xyz, index_points(points, idx)], -1)
        else:
            grouped = g_xyz
        grouped  = self.mlp_convs(grouped.permute(0, 3, 2, 1))  # (B, C, ns, np)
        new_pts  = grouped.max(dim=2)[0].permute(0, 2, 1)       # (B, np, C)
        return new_xyz, new_pts


# ── Encoder ──────────────────────────────────────────

class PointNetPPEncoder(nn.Module):
    """
    PointNet++ encoder for sparse CMS jet images.
    Interface: (B, N, 3) point cloud  →  (B, 128) latent vector.

    Phase 2 will replace this with QuadtreeSparseEncoder
    using the identical interface — zero downstream changes.
    """
    def __init__(self, latent_dim: int = 128):
        super().__init__()
        # SA1: 64 centroids, radius 0.2, 32 neighbours, xyz only
        self.sa1 = PointNetSetAbstraction(
            npoint=64, radius=0.2, nsample=32, in_channel=0, mlp=[32, 32, 64])
        # SA2: 16 centroids, radius 0.4, 64 neighbours, uses SA1 features
        self.sa2 = PointNetSetAbstraction(
            npoint=16, radius=0.4, nsample=64, in_channel=64, mlp=[64, 64, 128])
        self.proj = nn.Sequential(
            nn.Linear(128, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.ReLU(inplace=True)
        )
        self.latent_dim = latent_dim

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """points: (B, N, 3)  →  latent: (B, latent_dim)"""
        xyz          = points[..., :3]
        xyz1, feat1  = self.sa1(xyz)           # (B, 64, 3), (B, 64, 64)
        xyz2, feat2  = self.sa2(xyz1, feat1)   # (B, 16, 3), (B, 16, 128)
        global_feat  = feat2.max(dim=1)[0]     # (B, 128) global max pool
        return self.proj(global_feat)           # (B, latent_dim)
