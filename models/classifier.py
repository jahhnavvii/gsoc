# models/classifier.py
import torch.nn as nn


class JetClassifier(nn.Module):
    """
    Plug-and-play classifier. Works with ANY encoder that outputs (B, latent_dim).
    Swap PointNetPPEncoder for QuadtreeSparseEncoder in Phase 2 with zero changes here.
    """
    def __init__(self, encoder, latent_dim=128, num_classes=2, freeze_encoder=False):
        super().__init__()
        self.encoder = encoder
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
        self.head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, points):
        return self.head(self.encoder(points))
