import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score
from datasets.jet_dataset import LabelledJetDataset
from models.pointnet import PointNetPPEncoder
from models.classifier import JetClassifier
from phase2.sparse_encoder import SparseMLP

device = torch.device('cuda')
test_ld = DataLoader(LabelledJetDataset('./data/labelled/', 'test'), batch_size=64)

def test_auc(model):
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for pts, lbl in test_ld:
            p = model(pts.to(device)).softmax(-1)[:,1].cpu().tolist()
            probs.extend(p)
            labels.extend([int(x) for x in lbl.tolist()])
    return roc_auc_score(labels, probs)

m1 = JetClassifier(PointNetPPEncoder(128), 128).to(device)
m1.load_state_dict(torch.load('./checkpoints/classifier_best.pt', map_location='cpu'))
print(f'PointNet++ test AUC: {test_auc(m1):.4f}')

m2 = JetClassifier(SparseMLP(128), 128).to(device)
m2.load_state_dict(torch.load('./checkpoints/sparse_mlp_best.pt', map_location='cpu'))
print(f'SparseMLP  test AUC: {test_auc(m2):.4f}')
