from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, Linear, SAGEConv


def repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "data").is_dir():
            return parent
    raise FileNotFoundError("Could not locate repository data directory.")


def data_path(filename: str) -> str:
    return str(repo_root() / "data" / filename)


def output_path(path: str | Path) -> Path:
    return repo_root() / Path(path)


def load_onehot_graph(device):
    herb_ingredient_file = data_path("ingredient_shuru.xlsx")
    ingr_tgt_pred_file = data_path("ingredients_target_predict_final.xlsx")
    ingr_tgt_known_file = data_path("ingredient_target_known_final.xlsx")
    compatibility_file = data_path("com_shuru.xlsx")

    df_hi = pd.read_excel(herb_ingredient_file)
    df_ip = pd.read_excel(ingr_tgt_pred_file)
    df_ik = pd.read_excel(ingr_tgt_known_file)
    df_ingredient_target = pd.concat([df_ip, df_ik], ignore_index=True)
    df_com = pd.read_excel(compatibility_file)

    herbs = pd.unique(df_hi["herb"])
    ingredients = pd.unique(df_hi["ingredient"])
    targets = pd.unique(df_ingredient_target["target"])

    herb2id = {name: i for i, name in enumerate(herbs)}
    ingr2id = {name: i for i, name in enumerate(ingredients)}
    tgt2id = {name: i for i, name in enumerate(targets)}

    data = HeteroData()
    data["herb"].x = torch.eye(len(herbs), dtype=torch.float)
    data["ingredient"].x = torch.eye(len(ingredients), dtype=torch.float)
    data["target"].x = torch.eye(len(targets), dtype=torch.float)

    src = df_hi["herb"].map(herb2id).values
    dst = df_hi["ingredient"].map(ingr2id).values
    edge_hi = np.vstack([src, dst]).astype(np.int64)
    data["herb", "has", "ingredient"].edge_index = torch.tensor(edge_hi, dtype=torch.long)
    data["ingredient", "rev_has", "herb"].edge_index = torch.tensor(
        edge_hi[::-1].copy(), dtype=torch.long
    )

    edge_it_df = df_ingredient_target[["ingredient", "target"]].dropna().copy()
    edge_it_df = edge_it_df[
        edge_it_df["ingredient"].isin(ingr2id) & edge_it_df["target"].isin(tgt2id)
    ]
    src = edge_it_df["ingredient"].map(ingr2id).values
    dst = edge_it_df["target"].map(tgt2id).values
    edge_it = np.vstack([src, dst]).astype(np.int64)
    data["ingredient", "hits", "target"].edge_index = torch.tensor(
        edge_it, dtype=torch.long
    )
    data["target", "rev_hits", "ingredient"].edge_index = torch.tensor(
        edge_it[::-1].copy(), dtype=torch.long
    )

    herb_pairs, compat_labels = [], []
    for _, row in df_com.iterrows():
        h1, h2, cij = row["Herb1"], row["Herb2"], row["Cij"]
        if h1 in herb2id and h2 in herb2id:
            herb_pairs.append((herb2id[h1], herb2id[h2]))
            compat_labels.append(float(cij))

    if not herb_pairs:
        raise ValueError("No valid herb pairs found in compatibility file.")

    herb_pairs = torch.tensor(herb_pairs, dtype=torch.long).T
    compat_labels = torch.tensor(compat_labels, dtype=torch.float)

    data = data.to(device)
    herb_pairs = herb_pairs.to(device)
    compat_labels = compat_labels.to(device)
    return data, herb_pairs, compat_labels


def random_pair_split(num_pairs, test_size=0.1, random_state=66):
    all_indices = np.arange(num_pairs)
    return train_test_split(all_indices, test_size=test_size, random_state=random_state)


class HerbEncoder(torch.nn.Module):
    def __init__(self, hidden_channels):
        super().__init__()
        self.conv1 = HeteroConv(
            {
                ("herb", "has", "ingredient"): SAGEConv((-1, -1), hidden_channels),
                ("ingredient", "hits", "target"): SAGEConv((-1, -1), hidden_channels),
                ("ingredient", "rev_has", "herb"): SAGEConv((-1, -1), hidden_channels),
                ("target", "rev_hits", "ingredient"): SAGEConv((-1, -1), hidden_channels),
            },
            aggr="sum",
        )
        self.conv2 = HeteroConv(
            {
                ("herb", "has", "ingredient"): SAGEConv(hidden_channels, hidden_channels),
                ("ingredient", "hits", "target"): SAGEConv(hidden_channels, hidden_channels),
                ("ingredient", "rev_has", "herb"): SAGEConv(hidden_channels, hidden_channels),
                ("target", "rev_hits", "ingredient"): SAGEConv(hidden_channels, hidden_channels),
            },
            aggr="sum",
        )
        self.lin = Linear(hidden_channels, hidden_channels)

    def forward(self, x_dict, edge_index_dict):
        x_dict = self.conv1(x_dict, edge_index_dict)
        x_dict = {k: F.relu(v) for k, v in x_dict.items()}
        x_dict = self.conv2(x_dict, edge_index_dict)
        x_dict = {k: F.relu(v) for k, v in x_dict.items()}
        x_dict["herb"] = self.lin(x_dict["herb"])
        return x_dict


class CompatibilityPredictor(nn.Module):
    def __init__(self, hidden_channels):
        super().__init__()
        self.encoder = HerbEncoder(hidden_channels)
        self.predictor = nn.Sequential(
            nn.Linear(2 * hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, 1),
        )

    def forward(self, data, herb_pairs):
        x_dict = self.encoder(data.x_dict, data.edge_index_dict)
        h1 = x_dict["herb"][herb_pairs[0]]
        h2 = x_dict["herb"][herb_pairs[1]]
        pair = torch.cat([h1, h2], dim=1)
        return self.predictor(pair).squeeze()


def train_model(hidden_channels, lr, epochs, data, train_pairs, train_labels, device):
    model = CompatibilityPredictor(hidden_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    losses = []

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        pred = model(data, train_pairs)
        loss = criterion(pred, train_labels)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    return model, losses


def evaluate_model(model, data, eval_pairs, eval_labels):
    model.eval()
    with torch.no_grad():
        pred = model(data, eval_pairs)
        y_true = eval_labels.cpu().numpy()
        y_pred = pred.cpu().numpy()

    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return float(mse), rmse, float(mae), float(r2), y_true, y_pred
