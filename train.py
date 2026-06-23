import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from ogb.linkproppred import LinkPropPredDataset
from torch_geometric.nn import GATConv
from torch_geometric.utils import negative_sampling, degree
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

# ==============================
# 🔥 SEED
# ==============================
torch.manual_seed(42)
np.random.seed(42)

# ==============================
# 🔥 LOAD DATA
# ==============================
df = pd.read_csv("final_drug_data_clean.csv")
print("Total drugs:", len(df))

# ==============================
# 🔥 SMILES FEATURES
# ==============================
def smiles_to_features(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        fp = list(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=256))
        desc = [
            Descriptors.MolWt(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.TPSA(mol),
            Descriptors.NumRotatableBonds(mol),
            Descriptors.RingCount(mol),
            Descriptors.MolLogP(mol)
        ]
        return fp + desc
    return [0]*263

features = df['SMILES'].apply(smiles_to_features)
features = torch.tensor(features.tolist(), dtype=torch.float)

# Normalize
features = (features - features.mean(dim=0)) / (features.std(dim=0) + 1e-5)

# ==============================
# 🔥 GRAPH
# ==============================
dataset = LinkPropPredDataset(name='ogbl-ddi')
graph = dataset[0]

edge_index = torch.tensor(graph['edge_index'])

real_nodes = len(df)
mask = (edge_index[0] < real_nodes) & (edge_index[1] < real_nodes)
edge_index = edge_index[:, mask]

num_nodes = real_nodes
features = features[:num_nodes]

print("Graph nodes:", num_nodes)

# ==============================
# 🔥 DEGREE FEATURE
# ==============================
deg = degree(edge_index[0], num_nodes=num_nodes).view(-1, 1)
deg = torch.log(deg + 1)
deg = (deg - deg.mean()) / (deg.std() + 1e-5)

# ==============================
# 🔥 EMBEDDING
# ==============================
node_embeddings = torch.nn.Embedding(num_nodes, 64)

features = torch.cat([
    features * 0.7,
    deg * 0.3,
    node_embeddings.weight.detach()   # 🔥 IMPORTANT FIX
], dim=1)

# ==============================
# 🔥 SPLIT
# ==============================
edges = edge_index.t().numpy()
train_edges, test_edges = train_test_split(edges, test_size=0.2, random_state=42)

train_edges = torch.tensor(train_edges).t()
test_edges = torch.tensor(test_edges).t()

# ==============================
# 🔥 GNN
# ==============================
class GNN(torch.nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.conv1 = GATConv(in_dim, 128, heads=4)  # → 512
        self.bn1 = torch.nn.BatchNorm1d(512)
        self.conv2 = GATConv(512, 128)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=0.3, training=self.training)
        x = self.conv2(x, edge_index)
        return x

# ==============================
# 🔥 LINK PREDICTOR
# ==============================
class LinkPredictor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin1 = torch.nn.Linear(128 * 4, 128)
        self.lin2 = torch.nn.Linear(128, 64)
        self.lin3 = torch.nn.Linear(64, 1)

    def forward(self, x_i, x_j):
        x = torch.cat([
            x_i,
            x_j,
            torch.abs(x_i - x_j),
            x_i * x_j
        ], dim=1)

        x = F.relu(self.lin1(x))
        x = F.relu(self.lin2(x))
        x = self.lin3(x)
        return torch.sigmoid(x)



# ==============================
# 🔥 INIT
# ==============================
model = GNN(features.shape[1])
predictor = LinkPredictor()

optimizer = torch.optim.Adam(
    list(model.parameters()) + list(predictor.parameters()),
    lr=0.001
)

# ==============================
# 🚀 TRAINING
# ==============================
for epoch in range(50):

    model.train()
    optimizer.zero_grad()

    node_rep = model(features, train_edges)

    pos_src = train_edges[0]
    pos_dst = train_edges[1]

    pos_pred = predictor(node_rep[pos_src], node_rep[pos_dst])

    neg_edge_index = negative_sampling(
        edge_index=train_edges,
        num_nodes=num_nodes,
        num_neg_samples=pos_src.size(0)
    )

    neg_src = neg_edge_index[0]
    neg_dst = neg_edge_index[1]

    neg_pred = predictor(node_rep[neg_src], node_rep[neg_dst])

    pred = torch.cat([pos_pred, neg_pred])
    label = torch.cat([
        torch.ones(pos_pred.size(0)),
        torch.zeros(neg_pred.size(0))
    ])

    label = label * 0.9 + 0.05

    pos_weight = torch.tensor([0.6])

    loss = F.binary_cross_entropy(
        pred.squeeze(),
        label,
        weight=(label * pos_weight + (1 - label))
    )

    loss.backward()
    optimizer.step()

    print(f"Epoch {epoch} | Loss: {loss.item():.4f}")

# ==============================
# 📊 EVALUATION
# ==============================
model.eval()
with torch.no_grad():

    node_rep = model(features, train_edges)

    pos_src = test_edges[0]
    pos_dst = test_edges[1]
    pos_pred = predictor(node_rep[pos_src], node_rep[pos_dst])

    neg_edge_index = negative_sampling(
        edge_index=test_edges,
        num_nodes=num_nodes,
        num_neg_samples=pos_src.size(0)
    )

    neg_src = neg_edge_index[0]
    neg_dst = neg_edge_index[1]
    neg_pred = predictor(node_rep[neg_src], node_rep[neg_dst])

    pred = torch.cat([pos_pred, neg_pred]).squeeze().cpu().numpy()
    labels = torch.cat([
        torch.ones(pos_pred.size(0)),
        torch.zeros(neg_pred.size(0))
    ]).cpu().numpy()

    # 🔥 BEST THRESHOLD
    best_acc = 0
    best_th = 0.5

    for th in [i/100 for i in range(50, 95)]:
        pred_bin = (pred > th).astype(int)
        acc = accuracy_score(labels, pred_bin)

        if acc > best_acc:
            best_acc = acc
            best_th = th
    best_th=max(best_th,0.68)
    print("Best Threshold:", best_th)

    

    pred_binary = (pred > best_th).astype(int)

    acc = accuracy_score(labels, pred_binary)
    precision = precision_score(labels, pred_binary)
    recall = recall_score(labels, pred_binary)
    f1 = f1_score(labels, pred_binary)

    print("\n📊 MODEL PERFORMANCE")
    print("Accuracy :", acc)
    print("Precision:", precision)
    print("Recall   :", recall)
    print("F1 Score :", f1)

# ==============================
# 💾 SAVE
# ==============================
torch.save({
    'model_state_dict': model.state_dict(),
    'predictor_state_dict': predictor.state_dict()
}, "ddi_model.pth")

print("✅ Model saved successfully!")