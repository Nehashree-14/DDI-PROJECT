import torch
import pandas as pd
from ogb.linkproppred import LinkPropPredDataset
from torch_geometric.nn import GATConv
from torch_geometric.utils import degree
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
import torch.nn.functional as F

# -------------------------
# LOAD DATA
# -------------------------
drug_names = pd.read_csv("drug_names.csv")
structure_df = pd.read_csv("final_drug_data_clean.csv")

name_to_id = dict(zip(drug_names["Drug_Name"], drug_names["Drug_ID"]))
id_to_name = dict(zip(drug_names["Drug_ID"], drug_names["Drug_Name"]))

# -------------------------
# GRAPH
# -------------------------
dataset = LinkPropPredDataset(name='ogbl-ddi')
graph = dataset[0]

edge_index = torch.tensor(graph['edge_index'])

real_nodes = len(structure_df)
edge_mask = (edge_index[0] < real_nodes) & (edge_index[1] < real_nodes)
edge_index = edge_index[:, edge_mask]

num_nodes = real_nodes

# -------------------------
# FEATURES
# -------------------------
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

features = structure_df['SMILES'].apply(smiles_to_features)
features = torch.tensor(features.tolist(), dtype=torch.float)

features = (features - features.mean(dim=0)) / (features.std(dim=0) + 1e-5)

# degree
deg = degree(edge_index[0], num_nodes=num_nodes).view(-1, 1)
deg = torch.log(deg + 1)
deg = (deg - deg.mean()) / (deg.std() + 1e-5)

features = torch.cat([features, deg], dim=1)

# embedding
node_embeddings = torch.nn.Embedding(num_nodes, 64)
features = torch.cat([features, node_embeddings.weight], dim=1)

# -------------------------
# MODEL (MATCH TRAIN.PY EXACTLY)
# -------------------------
class GNN(torch.nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.conv1 = GATConv(in_dim, 128, heads=4)
        self.bn1 = torch.nn.BatchNorm1d(512)
        self.conv2 = GATConv(512, 128)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return x


class LinkPredictor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin1 = torch.nn.Linear(128 * 4, 128)
        self.lin2 = torch.nn.Linear(128, 64)
        self.lin3 = torch.nn.Linear(64, 1)

    def forward(self, x_i, x_j):

        # ✅ FIX: ensure 2D
        if x_i.dim() == 1:
            x_i = x_i.unsqueeze(0)
        if x_j.dim() == 1:
            x_j = x_j.unsqueeze(0)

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


# -------------------------
# LOAD MODEL
# -------------------------
model = GNN(features.shape[1])
predictor = LinkPredictor()

checkpoint = torch.load("ddi_model.pth")

model.load_state_dict(checkpoint['model_state_dict'])
predictor.load_state_dict(checkpoint['predictor_state_dict'])

model.eval()
predictor.eval()


def predict_interaction(drug1, drug2):

    id1 = name_to_id.get(drug1)
    id2 = name_to_id.get(drug2)

    if id1 is None or id2 is None:
        return None, None, None, None

    if id1 >= num_nodes or id2 >= num_nodes:
        return None, None, "Drug not in dataset", None

    with torch.no_grad():
        node_rep = model(features, edge_index)

        emb1 = node_rep[id1]
        emb2 = node_rep[id2]

        score = predictor(emb1, emb2).item()

 
    if score < 0.4:
        risk = "Low"
        msg = "Safe combination"
    elif score < 0.7:
        risk = "Medium"
        msg = "Use with caution"
    else:
        risk = "High"
        msg = "Dangerous interaction!"

    influence = "Drug 1 dominant" if torch.norm(emb1) > torch.norm(emb2) else "Drug 2 dominant"

    return score, risk, msg, influence


# -------------------------
# TOP DRUGS
# -------------------------
def get_top_dangerous_drugs(top_n=10):

    drug_list = structure_df["Drug_Name_x"].tolist()
    results = []

    sample = drug_list[:100]  # speed optimization

    with torch.no_grad():
        node_rep = model(features, edge_index)

        for i in range(len(sample)):
            for j in range(i+1, len(sample)):

                id1 = name_to_id[sample[i]]
                id2 = name_to_id[sample[j]]

                score = predictor(node_rep[id1], node_rep[id2]).item()

                results.append((sample[i], sample[j], score))

    results.sort(key=lambda x: x[2], reverse=True)

    return results[:top_n]