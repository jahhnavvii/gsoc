# tests/smoke_test.py
"""
Smoke test - verifies all modules import and produce correct tensor shapes.
Run: python tests/smoke_test.py   (from the E2E root directory)
No HDF5 data required.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
print('='*60)
print('SMOKE TEST - Phase 1 Pipeline')
print('='*60)

# -- 1. image_to_points --
print('\n[1/5] image_to_points()')
from utils.sparse import image_to_points

img = torch.rand(4, 125, 125) * (torch.rand(4, 125, 125) > 0.97).float()
pts = image_to_points(img, max_points=512)
assert pts.shape == (512, 3), f'Expected (512,3), got {pts.shape}'
print(f'  OK  shape = {tuple(pts.shape)}')

# -- 2. PointNetPPEncoder --
print('\n[2/5] PointNetPPEncoder')
from models.pointnet import PointNetPPEncoder

encoder = PointNetPPEncoder(latent_dim=128)
batch = torch.rand(2, 512, 3)
latent = encoder(batch)
assert latent.shape == (2, 128), f'Expected (2,128), got {latent.shape}'
print(f'  OK  shape = {tuple(latent.shape)}')

# -- 3. JetAutoencoder + chamfer_loss --
print('\n[3/5] JetAutoencoder + chamfer_loss')
from models.autoencoder import JetAutoencoder, chamfer_loss

ae = JetAutoencoder(latent_dim=128, num_points=512)
recon, z = ae(batch)
assert recon.shape == (2, 512, 3), f'Expected (2,512,3), got {recon.shape}'
loss = chamfer_loss(recon, batch)
assert loss.dim() == 0, 'chamfer_loss should return a scalar'
print(f'  OK  recon shape = {tuple(recon.shape)}, loss = {loss.item():.4f}')

# -- 4. JetClassifier --
print('\n[4/5] JetClassifier')
from models.classifier import JetClassifier

enc2 = PointNetPPEncoder(128)
clf  = JetClassifier(enc2, latent_dim=128, num_classes=2)
logits = clf(batch)
assert logits.shape == (2, 2), f'Expected (2,2), got {logits.shape}'
print(f'  OK  shape = {tuple(logits.shape)}')

# -- 5. prune_model --
print('\n[5/5] prune_model')
from prune_and_plot import prune_model

pruned = prune_model(clf, ratio=0.5)
logits2 = pruned(batch)
assert logits2.shape == (2, 2), f'Expected (2,2), got {logits2.shape}'
print(f'  OK  pruned model forward -> shape {tuple(logits2.shape)}')

print('\n' + '='*60)
print('ALL SMOKE TESTS PASSED')
print('='*60)
