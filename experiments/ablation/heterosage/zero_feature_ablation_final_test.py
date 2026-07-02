from pathlib import Path


def repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "data").is_dir():
            return parent
    raise FileNotFoundError("Could not locate repository data directory.")


def data_path(filename: str) -> str:
    return str(repo_root() / "data" / filename)


def full_model_output_path(ingredient_feat_type: str, target_feat_type: str) -> Path:
    return repo_root() / "results" / "semi_cold_start" / "heterosage" / f"{ingredient_feat_type}_{target_feat_type}"


def ablation_output_path(ingredient_feat_type: str, target_feat_type: str, output_suffix: str) -> Path:
    return repo_root() / "results" / "ablation" / "heterosage" / f"{ingredient_feat_type}_{target_feat_type}" / output_suffix
import argparse
import json
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, Linear, SAGEConv


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_pair_dataframe(df_com, herb2id):
    pair_records = []
    for _, row in df_com.iterrows():
        h1, h2, cij = row['Herb1'], row['Herb2'], row['Cij']
        if h1 in herb2id and h2 in herb2id:
            pair_records.append({
                'h1_name': h1,
                'h2_name': h2,
                'h1_id': herb2id[h1],
                'h2_id': herb2id[h2],
                'label': float(cij)
            })
    if not pair_records:
        raise ValueError("No valid herb pairs found in compatibility file.")
    return pd.DataFrame(pair_records)


def build_node_features(node_names, node2id, feature_df, id_col, use_zero=False, node_type_name='node'):
    if feature_df is None:
        raise ValueError(f'feature_df for {node_type_name} cannot be None.')

    if id_col not in feature_df.columns:
        raise ValueError(f"Expected id column '{id_col}' in {node_type_name} feature file.")

    feature_dim = feature_df.shape[1] - 1

    if use_zero:
        features = np.zeros((len(node_names), feature_dim), dtype=np.float32)
        print(f'{node_type_name} features: using ZERO ablation, dim={feature_dim}')
        return features, feature_dim

    features = np.zeros((len(node_names), feature_dim), dtype=np.float32)
    for _, row in feature_df.iterrows():
        node_name = row[id_col]
        if node_name in node2id:
            features[node2id[node_name]] = row.drop(id_col).values.astype(np.float32)

    print(f'{node_type_name} features: using feature file, dim={feature_dim}')
    return features, feature_dim


class HerbEncoder(torch.nn.Module):
    def __init__(self, hidden_channels, herb_dim, ingredient_dim, target_dim):
        super().__init__()
        self.herb_lin = Linear(herb_dim, hidden_channels)
        self.ingredient_lin = Linear(ingredient_dim, hidden_channels)
        self.target_lin = Linear(target_dim, hidden_channels)

        self.conv1 = HeteroConv({
            ('herb', 'has', 'ingredient'): SAGEConv((-1, -1), hidden_channels),
            ('ingredient', 'hits', 'target'): SAGEConv((-1, -1), hidden_channels),
            ('ingredient', 'rev_has', 'herb'): SAGEConv((-1, -1), hidden_channels),
            ('target', 'rev_hits', 'ingredient'): SAGEConv((-1, -1), hidden_channels),
        }, aggr='mean')

        self.conv2 = HeteroConv({
            ('herb', 'has', 'ingredient'): SAGEConv(hidden_channels, hidden_channels),
            ('ingredient', 'hits', 'target'): SAGEConv(hidden_channels, hidden_channels),
            ('ingredient', 'rev_has', 'herb'): SAGEConv(hidden_channels, hidden_channels),
            ('target', 'rev_hits', 'ingredient'): SAGEConv(hidden_channels, hidden_channels),
        }, aggr='mean')
        self.lin = Linear(hidden_channels, hidden_channels)

    def forward(self, x_dict, edge_index_dict):
        x_dict['herb'] = self.herb_lin(x_dict['herb'])
        x_dict['ingredient'] = self.ingredient_lin(x_dict['ingredient'])
        x_dict['target'] = self.target_lin(x_dict['target'])

        x_dict = self.conv1(x_dict, edge_index_dict)
        x_dict = {k: F.relu(v) for k, v in x_dict.items()}
        x_dict = self.conv2(x_dict, edge_index_dict)
        x_dict = {k: F.relu(v) for k, v in x_dict.items()}
        x_dict['herb'] = self.lin(x_dict['herb'])
        return x_dict


class CompatibilityPredictor(nn.Module):
    def __init__(self, hidden_channels, herb_dim, ingredient_dim, target_dim):
        super().__init__()
        self.encoder = HerbEncoder(hidden_channels, herb_dim, ingredient_dim, target_dim)
        self.predictor = nn.Sequential(
            nn.Linear(2 * hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Linear(hidden_channels // 2, 1)
        )

    def forward(self, data, herb_pairs):
        x_dict = self.encoder(data.x_dict, data.edge_index_dict)
        h1 = x_dict['herb'][herb_pairs[0]]
        h2 = x_dict['herb'][herb_pairs[1]]
        pair = torch.cat([h1, h2], dim=1)
        return self.predictor(pair).squeeze()


def train_model(hidden_channels, lr, epochs, data, train_pairs, train_labels,
                herb_dim, ingredient_dim, target_dim, device):
    model = CompatibilityPredictor(hidden_channels, herb_dim, ingredient_dim, target_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    losses = []

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        pred = model(data, train_pairs)
        loss = criterion(pred, train_labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        losses.append(loss.item())

        if epoch % 50 == 0 or epoch == epochs:
            print(f"Epoch {epoch}/{epochs}, Training Loss: {loss.item():.4f}")

    return model, losses


def evaluate_model(model, data, eval_pairs, eval_labels):
    model.eval()
    with torch.no_grad():
        pred = model(data, eval_pairs)
        y_true = eval_labels.cpu().numpy()
        y_pred = pred.cpu().numpy()

        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)

    return mse, rmse, mae, r2, y_true, y_pred


def plot_training_loss_curve(losses, epochs, output_dir):
    plt.rcParams['font.family'] = 'Arial'
    plt.rcParams['font.sans-serif'] = ['Arial']

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, epochs + 1), losses, label='Training Loss')
    plt.xlabel("Epochs", fontsize=20, fontweight="bold")
    plt.ylabel("Loss", fontsize=20, fontweight="bold")

    plt.xlim(0, epochs)
    plt.ylim(0, max(losses) * 1.1 if len(losses) > 0 else 1.0)
    plt.legend(fontsize=12)
    plt.tick_params(axis='both', labelsize=16)

    loss_plot_path = os.path.join(output_dir, "training_loss_curve.png")
    plt.savefig(loss_plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Training loss curve saved to '{loss_plot_path}'")


def plot_test_regression(train_true, train_pred, test_true, test_pred, test_r2, output_dir):
    plt.rcParams['font.family'] = 'Arial'
    plt.rcParams['font.sans-serif'] = ['Arial']

    plt.figure(figsize=(5, 5))
    plt.scatter(train_true, train_pred, color='#1f77b4', alpha=0.3, label='Train')
    plt.scatter(test_true, test_pred, color='green', alpha=0.4, label='Test')

    min_val = min(train_true.min(), test_true.min(), train_pred.min(), test_pred.min())
    max_val = max(train_true.max(), test_true.max(), train_pred.max(), test_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], color='red', linewidth=2)

    upper = max_val * 1.05 if max_val > 0 else 1.0
    plt.xlim(0, upper)
    plt.ylim(0, upper)
    ticks = np.arange(0, upper, 2)
    if len(ticks) > 0:
        plt.xticks(ticks)
        plt.yticks(ticks)

    plt.xlabel("Ground Truth", fontsize=20, fontweight="bold")
    plt.ylabel("Prediction", fontsize=20, fontweight="bold")
    plt.tick_params(axis='both', labelsize=16)
    plt.legend(fontsize=12)

    plt.text(
        0.05,
        0.95,
        f"$R^2$ = {test_r2:.3f}",
        transform=plt.gca().transAxes,
        verticalalignment='top',
        fontsize=18
    )

    plot_path = os.path.join(output_dir, "final_regression.png")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Regression plot saved to '{plot_path}'")


def main():
    parser = argparse.ArgumentParser(
        description="Herb compatibility prediction with full-graph transductive grouped pair split."
    )
    parser.add_argument("--ingredient_feats", type=str, choices=["maccs", "morgan", "rdkit"], default="maccs")
    parser.add_argument("--target_feats", type=str, choices=["esm", "probert"], default="esm")
    parser.add_argument(
        '--zero_features',
        nargs='*',
        choices=['herb', 'ingredient', 'target'],
        default=[],
        help='Set one or more node types to ZERO features, e.g. --zero_features herb ingredient'
    )
    parser.add_argument("--test_size", type=float, default=0.05)
    parser.add_argument("--random_state", type=int, default=66)
    parser.add_argument(
        "--save_plot",
        action="store_true",
        help="Whether to save training loss curve and test regression plot. Intended for first run only."
    )
    args = parser.parse_args()

    set_seed(args.random_state)

    ingredient_feature_type = args.ingredient_feats
    target_feature_type = args.target_feats
    zero_features = set(args.zero_features)
    test_size = args.test_size
    random_state = args.random_state
    save_plot = args.save_plot

    herb_ingredient_file = data_path("ingredient_shuru.xlsx")
    ingr_tgt_pred_file = data_path("ingredients_target_predict_final.xlsx")
    ingr_tgt_known_file = data_path("ingredient_target_known_final.xlsx")
    compatibility_file = data_path("com_shuru.xlsx")
    herb_feature_file = data_path("herb_features.csv")

    ingredient_feature_files = {
        "maccs": data_path("ingredient_features_maccs.csv"),
        "morgan": data_path("ingredient_features_morgan.csv"),
        "rdkit": data_path("ingredient_features_rdkit.csv")
    }
    target_feature_files = {
        "esm": data_path("target_features_esm.csv"),
        "probert": data_path("target_features_probert.csv")
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print(f"Ingredient features: {ingredient_feature_type}, Target features: {target_feature_type}")
    print(f'Zeroed node types: {sorted(zero_features) if zero_features else "none"}')
    print(f"Split mode: grouped pair split on full graph, test_size={test_size}, random_state={random_state}")
    print(f"Save plot: {save_plot}")

    df_hi = pd.read_excel(herb_ingredient_file)
    df_ip = pd.read_excel(ingr_tgt_pred_file)
    df_ik = pd.read_excel(ingr_tgt_known_file)
    df_ingredient_target = pd.concat([df_ip, df_ik], ignore_index=True)
    df_com = pd.read_excel(compatibility_file)
    df_herb_features = pd.read_csv(herb_feature_file)

    df_ingredient_features = pd.read_csv(ingredient_feature_files[ingredient_feature_type])
    df_target_features = pd.read_csv(target_feature_files[target_feature_type])

    #  build_node_features
    if df_herb_features.columns[0] != 'herb':
        df_herb_features.rename(columns={df_herb_features.columns[0]: 'herb'}, inplace=True)
    if df_ingredient_features.columns[0] != 'ingredient':
        df_ingredient_features.rename(columns={df_ingredient_features.columns[0]: 'ingredient'}, inplace=True)
    if df_target_features.columns[0] != 'target':
        df_target_features.rename(columns={df_target_features.columns[0]: 'target'}, inplace=True)

    output_suffix = 'feat' if not zero_features else 'zero_' + '_'.join(sorted(zero_features))
    output_dir = ablation_output_path(ingredient_feature_type, target_feature_type, output_suffix)
    os.makedirs(output_dir, exist_ok=True)

    data = HeteroData()

    herbs = pd.unique(df_hi['herb'])
    ingredients = pd.unique(df_hi['ingredient'])
    targets = pd.unique(df_ingredient_target['target'])

    herb2id = {name: i for i, name in enumerate(herbs)}
    ingr2id = {name: i for i, name in enumerate(ingredients)}
    tgt2id = {name: i for i, name in enumerate(targets)}

    #  build_node_features 
    herb_features, herb_dim = build_node_features(
        node_names=herbs,
        node2id=herb2id,
        feature_df=df_herb_features,
        id_col='herb',
        use_zero='herb' in zero_features,
        node_type_name='herb'
    )
    data['herb'].x = torch.tensor(herb_features, dtype=torch.float)

    ingredient_features, ingredient_dim = build_node_features(
        node_names=ingredients,
        node2id=ingr2id,
        feature_df=df_ingredient_features,
        id_col='ingredient',
        use_zero='ingredient' in zero_features,
        node_type_name='ingredient'
    )
    data['ingredient'].x = torch.tensor(ingredient_features, dtype=torch.float)

    target_features, target_dim = build_node_features(
        node_names=targets,
        node2id=tgt2id,
        feature_df=df_target_features,
        id_col='target',
        use_zero='target' in zero_features,
        node_type_name='target'
    )
    data['target'].x = torch.tensor(target_features, dtype=torch.float)

    src = df_hi['herb'].map(herb2id).values
    dst = df_hi['ingredient'].map(ingr2id).values
    edge_hi = np.vstack([src, dst]).astype(np.int64)
    data['herb', 'has', 'ingredient'].edge_index = torch.tensor(edge_hi, dtype=torch.long)
    data['ingredient', 'rev_has', 'herb'].edge_index = torch.tensor(edge_hi[::-1].copy(), dtype=torch.long)

    src = df_ingredient_target['ingredient'].map(ingr2id).dropna().astype(int).values
    dst = df_ingredient_target['target'].map(tgt2id).dropna().astype(int).values
    edge_it = np.vstack([src, dst]).astype(np.int64)
    data['ingredient', 'hits', 'target'].edge_index = torch.tensor(edge_it, dtype=torch.long)
    data['target', 'rev_hits', 'ingredient'].edge_index = torch.tensor(edge_it[::-1].copy(), dtype=torch.long)

    pair_df = build_pair_dataframe(df_com, herb2id)

    all_pair_herbs = sorted(set(pair_df["h1_name"]).union(set(pair_df["h2_name"])))
    _, test_anchor_herbs = train_test_split(
        all_pair_herbs,
        test_size=test_size,
        random_state=random_state
    )
    test_anchor_herbs = set(test_anchor_herbs)

    is_test = pair_df["h1_name"].isin(test_anchor_herbs) | pair_df["h2_name"].isin(test_anchor_herbs)

    test_pair_df = pair_df[is_test].copy()
    train_pair_df = pair_df[~is_test].copy()

    if len(train_pair_df) == 0:
        raise ValueError("No training pairs remain after grouped split. Try smaller test_size.")
    if len(test_pair_df) == 0:
        raise ValueError("No test pairs remain after grouped split. Try larger test_size.")

    print(f"Total herbs appearing in pairs: {len(all_pair_herbs)}")
    print(f"Test anchor herbs: {len(test_anchor_herbs)}")
    print(f"Train pairs: {len(train_pair_df)}")
    print(f"Test pairs: {len(test_pair_df)}")

    train_pair_herbs = set(train_pair_df["h1_name"]).union(set(train_pair_df["h2_name"]))
    test_pair_herbs = set(test_pair_df["h1_name"]).union(set(test_pair_df["h2_name"]))
    shared_herbs = train_pair_herbs.intersection(test_pair_herbs)

    print(f"Unique herbs in train pairs: {len(train_pair_herbs)}")
    print(f"Unique herbs in test pairs : {len(test_pair_herbs)}")
    print(f"Shared herbs between train/test pairs: {len(shared_herbs)}")
    print("Note: full graph is retained; split is on pair labels, grouped by test anchor herbs.")

    train_pairs = torch.tensor(
        train_pair_df[["h1_id", "h2_id"]].values.T.astype(np.int64),
        dtype=torch.long
    ).to(device)
    train_labels = torch.tensor(
        train_pair_df["label"].values.astype(np.float32),
        dtype=torch.float
    ).to(device)

    test_pairs = torch.tensor(
        test_pair_df[["h1_id", "h2_id"]].values.T.astype(np.int64),
        dtype=torch.long
    ).to(device)
    test_labels = torch.tensor(
        test_pair_df["label"].values.astype(np.float32),
        dtype=torch.float
    ).to(device)

    data = data.to(device)

    results_dir = full_model_output_path(ingredient_feature_type, target_feature_type)
    json_path = os.path.join(results_dir, "epoch_search_results.json")
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Hyperparameter file not found: {json_path}")

    with open(json_path, "r") as f:
        search_results = json.load(f)

    hidden_channels = int(search_results.get("Hidden_Channels", 256))
    learning_rate = float(search_results.get("Learning_Rate", 0.001))
    epochs = int(
        search_results.get(
            "Selected_Epoch",
            search_results.get("Average_Best_Epoch", search_results.get("Epochs", 300))
        )
    )

    print(f"Loaded hyperparameters from {json_path}:")
    print(f"  Hidden_Channels = {hidden_channels}")
    print(f"  Learning_Rate   = {learning_rate}")
    print(f"  Epochs          = {epochs}")

    model, losses = train_model(
        hidden_channels=hidden_channels,
        lr=learning_rate,
        epochs=epochs,
        data=data,
        train_pairs=train_pairs,
        train_labels=train_labels,
        herb_dim=herb_dim,
        ingredient_dim=ingredient_dim,
        target_dim=target_dim,
        device=device
    )

    train_mse, train_rmse, train_mae, train_r2, train_true, train_pred = evaluate_model(
        model, data, train_pairs, train_labels
    )
    test_mse, test_rmse, test_mae, test_r2, test_true, test_pred = evaluate_model(
        model, data, test_pairs, test_labels
    )

    print(
        f"Grouped Split Test MSE: {test_mse:.4f}, "
        f"RMSE: {test_rmse:.4f}, MAE: {test_mae:.4f}, R2: {test_r2:.4f}"
    )

    if save_plot:
        plot_training_loss_curve(losses=losses, epochs=epochs, output_dir=output_dir)
        plot_test_regression(
            train_true=train_true,
            train_pred=train_pred,
            test_true=test_true,
            test_pred=test_pred,
            test_r2=test_r2,
            output_dir=output_dir
        )

    results = {
        'Split_Mode': 'full_graph_grouped_pair_split',
        'Ingredient_Feature': ingredient_feature_type,
        'Target_Feature': target_feature_type,
        'Zero_Features': sorted(list(zero_features)),
        'Hidden_Channels': hidden_channels,
        'Learning_Rate': learning_rate,
        'Epochs': epochs,
        'Random_State': random_state,
        'Test_Size': test_size,
        'Save_Plot': bool(save_plot),
        'Herb_Dim': int(herb_dim),
        'Ingredient_Dim': int(ingredient_dim),
        'Target_Dim': int(target_dim),
        'Num_All_Pairs': int(len(pair_df)),
        'Num_Test_Anchor_Herbs': int(len(test_anchor_herbs)),
        'Num_Train_Pairs': int(train_pairs.shape[1]),
        'Num_Test_Pairs': int(test_pairs.shape[1]),
        'Num_Train_Pair_Herbs': int(len(train_pair_herbs)),
        'Num_Test_Pair_Herbs': int(len(test_pair_herbs)),
        'Num_Shared_Herbs_Between_Train_Test_Pairs': int(len(shared_herbs)),
        'Train_MSE': float(train_mse),
        'Train_RMSE': float(train_rmse),
        'Train_MAE': float(train_mae),
        'Train_R2': float(train_r2),
        'Test_MSE': float(test_mse),
        'Test_RMSE': float(test_rmse),
        'Test_MAE': float(test_mae),
        'Test_R2': float(test_r2)
    }

    save_path = os.path.join(output_dir, "test_results.json")
    with open(save_path, "w") as f:
        json.dump(results, f, indent=4)

    print(f"Saved results to {save_path}")


if __name__ == "__main__":
    main()
