from pathlib import Path


def repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "data").is_dir():
            return parent
    raise FileNotFoundError("Could not locate repository data directory.")


def data_path(filename: str) -> str:
    return str(repo_root() / "data" / filename)


def output_path(ingredient_feat_type: str, target_feat_type: str) -> Path:
    return repo_root() / "results" / "semi_cold_start" / "hgt" / f"{ingredient_feat_type}_{target_feat_type}"
import argparse
import json
import os
import random

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from torch_geometric.data import HeteroData
from torch_geometric.nn import Linear, HGTConv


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
        raise ValueError('No valid herb pairs found in compatibility file.')
    return pd.DataFrame(pair_records)


def get_pair_herbs(pair_df):
    return sorted(set(pair_df['h1_name']).union(set(pair_df['h2_name'])))


def count_unique_pair_herbs(pair_df):
    return len(set(pair_df['h1_name']).union(set(pair_df['h2_name'])))


def split_pairs_by_anchor_herbs(pair_df, anchor_herbs):
    anchor_herbs = set(anchor_herbs)
    is_selected = pair_df['h1_name'].isin(anchor_herbs) | pair_df['h2_name'].isin(anchor_herbs)
    selected_df = pair_df[is_selected].copy()
    residual_df = pair_df[~is_selected].copy()
    return residual_df, selected_df


def grouped_train_test_split(pair_df, test_size=0.05, random_state=66):
    all_pair_herbs = get_pair_herbs(pair_df)
    if len(all_pair_herbs) < 2:
        raise ValueError('Too few herbs to split.')

    _, test_anchor_herbs = train_test_split(
        all_pair_herbs,
        test_size=test_size,
        random_state=random_state
    )
    test_anchor_herbs = sorted(test_anchor_herbs)

    dev_pair_df, test_pair_df = split_pairs_by_anchor_herbs(pair_df, test_anchor_herbs)

    if len(dev_pair_df) == 0:
        raise ValueError('No dev pairs remain after grouped test split. Try smaller test_size.')
    if len(test_pair_df) == 0:
        raise ValueError('No test pairs remain after grouped test split. Try larger test_size.')

    split_info = {
        'num_all_pair_herbs': len(all_pair_herbs),
        'num_test_anchor_herbs': len(test_anchor_herbs),
        'num_dev_pairs': int(len(dev_pair_df)),
        'num_test_pairs': int(len(test_pair_df)),
        'dev_pair_herbs': int(count_unique_pair_herbs(dev_pair_df)),
        'test_pair_herbs': int(count_unique_pair_herbs(test_pair_df)),
        'test_anchor_herbs': test_anchor_herbs,
    }
    return dev_pair_df, test_pair_df, split_info


def try_build_one_fold(dev_pair_df, dev_herbs, target_min_ratio, target_max_ratio, rng):
    herbs = list(dev_herbs)
    rng.shuffle(herbs)

    val_anchor_herbs = []
    best = None

    for herb in herbs:
        val_anchor_herbs.append(herb)
        train_pair_df, val_pair_df = split_pairs_by_anchor_herbs(dev_pair_df, val_anchor_herbs)

        if len(val_pair_df) == 0 or len(train_pair_df) == 0:
            continue

        ratio = len(train_pair_df) / len(val_pair_df)
        candidate = {
            'val_anchor_herbs': sorted(set(val_anchor_herbs)),
            'train_pair_df': train_pair_df,
            'val_pair_df': val_pair_df,
            'ratio': ratio,
        }

        if target_min_ratio <= ratio <= target_max_ratio:
            return candidate

        if best is None:
            best = candidate
        else:
            def distance_to_range(x):
                if x < target_min_ratio:
                    return target_min_ratio - x
                if x > target_max_ratio:
                    return x - target_max_ratio
                return 0.0

            if distance_to_range(candidate['ratio']) < distance_to_range(best['ratio']):
                best = candidate

        if ratio < target_min_ratio:
            break

    return best


def generate_grouped_five_folds(
    dev_pair_df,
    n_folds=5,
    min_train_val_ratio=4.0,
    max_train_val_ratio=8.0,
    random_state=42,
    max_global_attempts=200,
):
    dev_herbs = get_pair_herbs(dev_pair_df)
    if len(dev_herbs) < 2:
        raise ValueError('Too few herbs in dev set for validation split.')

    folds = []
    used_anchor_sets = set()

    for attempt in range(max_global_attempts):
        if len(folds) >= n_folds:
            break

        rng = random.Random(random_state + attempt)
        fold_candidate = try_build_one_fold(
            dev_pair_df=dev_pair_df,
            dev_herbs=dev_herbs,
            target_min_ratio=min_train_val_ratio,
            target_max_ratio=max_train_val_ratio,
            rng=rng,
        )

        if fold_candidate is None:
            continue

        anchor_tuple = tuple(fold_candidate['val_anchor_herbs'])
        if anchor_tuple in used_anchor_sets:
            continue

        used_anchor_sets.add(anchor_tuple)
        train_pair_df = fold_candidate['train_pair_df']
        val_pair_df = fold_candidate['val_pair_df']
        ratio = fold_candidate['ratio']

        folds.append({
            'fold': len(folds) + 1,
            'train_pair_df': train_pair_df,
            'val_pair_df': val_pair_df,
            'val_anchor_herbs': fold_candidate['val_anchor_herbs'],
            'num_val_anchor_herbs': len(fold_candidate['val_anchor_herbs']),
            'num_train_pairs': int(len(train_pair_df)),
            'num_val_pairs': int(len(val_pair_df)),
            'train_val_ratio': float(ratio),
            'train_pair_herbs': int(count_unique_pair_herbs(train_pair_df)),
            'val_pair_herbs': int(count_unique_pair_herbs(val_pair_df)),
        })

    if len(folds) < n_folds:
        raise ValueError(
            f'Only generated {len(folds)} valid folds under ratio constraint '
            f'[{min_train_val_ratio}, {max_train_val_ratio}]. '
            f'Try relaxing the ratio range or increasing max_global_attempts.'
        )

    return folds


class HerbEncoder(torch.nn.Module):
    def __init__(self, hidden_channels, herb_dim, ingredient_dim, target_dim, metadata, num_heads):
        super().__init__()
        self.herb_lin = Linear(herb_dim, hidden_channels)
        self.ingredient_lin = Linear(ingredient_dim, hidden_channels)
        self.target_lin = Linear(target_dim, hidden_channels)
        self.hgt_conv = HGTConv(
            in_channels=hidden_channels,
            out_channels=hidden_channels,
            metadata=metadata,
            heads=num_heads
        )
        self.lin = Linear(hidden_channels, hidden_channels)

    def forward(self, x_dict, edge_index_dict):
        x_dict = {
            'herb': self.herb_lin(x_dict['herb']),
            'ingredient': self.ingredient_lin(x_dict['ingredient']),
            'target': self.target_lin(x_dict['target']),
        }
        x_dict = self.hgt_conv(x_dict, edge_index_dict)
        x_dict = {k: F.relu(v) for k, v in x_dict.items()}
        x_dict['herb'] = self.lin(x_dict['herb'])
        return x_dict


class CompatibilityPredictor(nn.Module):
    def __init__(self, hidden_channels, herb_dim, ingredient_dim, target_dim, metadata, num_heads):
        super().__init__()
        self.encoder = HerbEncoder(hidden_channels, herb_dim, ingredient_dim, target_dim, metadata, num_heads)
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


def plot_fold_regression(train_true, train_pred, val_true, val_pred, val_r2, fold, epoch, output_dir):
    plt.rcParams['font.family'] = 'Arial'
    plt.rcParams['font.sans-serif'] = ['Arial']

    plt.figure(figsize=(5, 5))
    plt.scatter(train_true, train_pred, color='#1f77b4', alpha=0.3, label='Train')
    plt.scatter(val_true, val_pred, color='#ff7f0e', alpha=0.3, label='Validation')

    min_val = min(train_true.min(), val_true.min(), train_pred.min(), val_pred.min())
    max_val = max(train_true.max(), val_true.max(), train_pred.max(), val_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], color='red', linewidth=2)
    plt.xlim(0, max_val * 1.05)
    plt.ylim(0, max_val * 1.05)
    ticks = np.arange(0, max_val * 1.05, 2)
    plt.xticks(ticks)
    plt.yticks(ticks)

    plt.xlabel('Ground Truth', fontsize=20, fontweight='bold')
    plt.ylabel('Prediction', fontsize=20, fontweight='bold')
    plt.tick_params(axis='both', labelsize=16)
    plt.legend(fontsize=12)
    plt.text(
        0.05,
        0.95,
        f'$R^2$ = {val_r2:.3f}',
        transform=plt.gca().transAxes,
        verticalalignment='top',
        fontsize=18,
    )

    plot_path = os.path.join(output_dir, f'fold_{fold}_epoch_{epoch}_regression.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"    Regression plot saved to '{plot_path}'")


def train_fixed_epochs(
    hidden_channels,
    lr,
    epochs,
    num_heads,
    data,
    train_pairs,
    train_labels,
    val_pairs,
    val_labels,
    herb_dim,
    ingredient_dim,
    target_dim,
    metadata,
    device,
):
    model = CompatibilityPredictor(
        hidden_channels=hidden_channels,
        herb_dim=herb_dim,
        ingredient_dim=ingredient_dim,
        target_dim=target_dim,
        metadata=metadata,
        num_heads=num_heads
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        pred = model(data, train_pairs)
        train_loss = criterion(pred, train_labels)
        train_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if epoch % 50 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                val_pred = model(data, val_pairs)
                val_mse = criterion(val_pred, val_labels).item()
            print(
                f'Epoch {epoch}/{epochs}, Train Loss: {train_loss.item():.4f}, '
                f'Val MSE: {val_mse:.4f}'
            )

    model.eval()
    with torch.no_grad():
        train_pred = model(data, train_pairs).cpu().numpy()
        val_pred = model(data, val_pairs).cpu().numpy()
        train_true = train_labels.cpu().numpy()
        val_true = val_labels.cpu().numpy()
        final_val_mse = ((val_true - val_pred) ** 2).mean()
        final_val_r2 = r2_score(val_true, val_pred)

    return model, float(final_val_mse), float(final_val_r2), train_true, train_pred, val_true, val_pred


def run_epoch_grid_search(
    ingredient_feat_type,
    target_feat_type,
    test_size=0.05,
    n_folds=5,
    min_train_val_ratio=4.0,
    max_train_val_ratio=8.0,
    split_random_state=66,
    cv_random_state=66,
    epoch_candidates=None,
):
    if epoch_candidates is None:
        epoch_candidates = [500, 600, 700, 800]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    print(f'Ingredient features: {ingredient_feat_type}, Target features: {target_feat_type}')
    print(
        f'Split mode: fixed grouped test split + {n_folds} grouped validation folds, '
        f'train/val ratio in [{min_train_val_ratio}, {max_train_val_ratio}], '
        f'test_size={test_size}, split_random_state={split_random_state}, cv_random_state={cv_random_state}'
    )
    print(f'Epoch grid: {epoch_candidates}')

    input_dir = output_path(ingredient_feat_type, target_feat_type)
    output_dir = output_path(ingredient_feat_type, target_feat_type)
    os.makedirs(output_dir, exist_ok=True)
    print(f"Results will be saved in: '{output_dir}/'")

    herb_ingredient_file = data_path("ingredient_shuru.xlsx")
    ingr_tgt_pred_file = data_path("ingredients_target_predict_final.xlsx")
    ingr_tgt_known_file = data_path("ingredient_target_known_final.xlsx")
    compatibility_file = data_path("com_shuru.xlsx")
    herb_feature_file = data_path("herb_features.csv")

    feature_files = {
        'ingredient': {
            'maccs': data_path("ingredient_features_maccs.csv"),
            'morgan': data_path("ingredient_features_morgan.csv"),
            'rdkit': data_path("ingredient_features_rdkit.csv"),
        },
        'target': {
            'esm': data_path("target_features_esm.csv"),
            'probert': data_path("target_features_probert.csv"),
        },
    }

    ingredient_feature_file = feature_files['ingredient'][ingredient_feat_type]
    target_feature_file = feature_files['target'][target_feat_type]

    print(f"Loading ingredient features: {ingredient_feature_file}")
    print(f"Loading target features: {target_feature_file}")

    df_hi = pd.read_excel(herb_ingredient_file)
    df_ip = pd.read_excel(ingr_tgt_pred_file)
    df_ik = pd.read_excel(ingr_tgt_known_file)
    df_ingredient_target = pd.concat([df_ip, df_ik], ignore_index=True)
    df_com = pd.read_excel(compatibility_file)
    df_herb_features = pd.read_csv(herb_feature_file)
    df_ingredient_features = pd.read_csv(ingredient_feature_file)
    df_target_features = pd.read_csv(target_feature_file)

    df_ingredient_features.rename(columns={df_ingredient_features.columns[0]: 'ingredient'}, inplace=True)
    df_target_features.rename(columns={df_target_features.columns[0]: 'target'}, inplace=True)

    data = HeteroData()
    herbs = pd.unique(df_hi['herb'])
    ingredients = pd.unique(df_hi['ingredient'])
    targets = pd.unique(df_ingredient_target['target'])

    herb2id = {name: i for i, name in enumerate(herbs)}
    ingr2id = {name: i for i, name in enumerate(ingredients)}
    tgt2id = {name: i for i, name in enumerate(targets)}

    herb_dim = df_herb_features.shape[1] - 1
    ingredient_dim = df_ingredient_features.shape[1] - 1
    target_dim = df_target_features.shape[1] - 1

    herb_features = np.zeros((len(herbs), herb_dim), dtype=np.float32)
    for _, row in df_herb_features.iterrows():
        herb_name = row['herb']
        if herb_name in herb2id:
            herb_features[herb2id[herb_name]] = row.drop('herb').values
    data['herb'].x = torch.tensor(herb_features, dtype=torch.float)

    ingredient_features = np.zeros((len(ingredients), ingredient_dim), dtype=np.float32)
    for _, row in df_ingredient_features.iterrows():
        ingr_name = row['ingredient']
        if ingr_name in ingr2id:
            ingredient_features[ingr2id[ingr_name]] = row.drop('ingredient').values
    data['ingredient'].x = torch.tensor(ingredient_features, dtype=torch.float)

    target_features = np.zeros((len(targets), target_dim), dtype=np.float32)
    for _, row in df_target_features.iterrows():
        tgt_name = row['target']
        if tgt_name in tgt2id:
            target_features[tgt2id[tgt_name]] = row.drop('target').values
    data['target'].x = torch.tensor(target_features, dtype=torch.float)

    print(f"Herb feature dimension: {data['herb'].x.shape}")
    print(f"Ingredient feature dimension: {data['ingredient'].x.shape}")
    print(f"Target feature dimension: {data['target'].x.shape}")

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
    dev_pair_df, test_pair_df, split_info = grouped_train_test_split(
        pair_df,
        test_size=test_size,
        random_state=split_random_state,
    )
    folds = generate_grouped_five_folds(
        dev_pair_df=dev_pair_df,
        n_folds=n_folds,
        min_train_val_ratio=min_train_val_ratio,
        max_train_val_ratio=max_train_val_ratio,
        random_state=cv_random_state,
    )

    print(f'Total pairs: {len(pair_df)}')
    print(f"Dev pairs: {len(dev_pair_df)} | Test pairs (held out only): {len(test_pair_df)}")
    print(f"Dev herbs: {count_unique_pair_herbs(dev_pair_df)} | Test herbs: {count_unique_pair_herbs(test_pair_df)}")
    print('Validation folds summary:')
    for fold in folds:
        print(
            f"  Fold {fold['fold']}: Train={fold['num_train_pairs']}, "
            f"Val={fold['num_val_pairs']}, Train/Val={fold['train_val_ratio']:.3f}, "
            f"Val anchor herbs={fold['num_val_anchor_herbs']}"
        )
    print('Epoch grid search uses only dev folds. Test set is completely held out.')

    metadata = data.metadata()
    data = data.to(device)

    best_params_path = os.path.join(input_dir, 'best_params.json')
    if not os.path.exists(best_params_path):
        raise FileNotFoundError(
            f'Best hyperparameter file not found: {best_params_path}. '
            'Please run the corresponding 01_grouped_hyperparameter_search.py search first.'
        )

    with open(best_params_path, 'r') as f:
        best_params = json.load(f)

    hidden_channels = int(best_params.get('Hidden', 256))
    lr = float(best_params.get('LR', 0.001))
    num_heads = int(best_params.get('Heads', 4))
    base_search_epochs = int(best_params.get('Epochs', 800))

    print(f'Loaded best hyperparameters from {best_params_path}:')
    print(f'  Hidden_Channels    = {hidden_channels}')
    print(f'  Learning_Rate      = {lr}')
    print(f'  Heads              = {num_heads}')
    print(f'  Base_Search_Epochs = {base_search_epochs}')

    grid_results = []
    best_epoch = None
    best_epoch_fold_results = None
    best_epoch_mean_r2 = None
    best_epoch_mean_mse = None

    print('\n--- Starting grouped approximate 5-fold HGT epoch grid search ---')
    for epoch_candidate in epoch_candidates:
        print(f'=== Epoch Candidate: {epoch_candidate} ===')
        candidate_fold_results = []

        for fold in folds:
            print(f"--- Fold {fold['fold']}/{n_folds}, Epoch={epoch_candidate} ---")
            train_pair_df = fold['train_pair_df']
            val_pair_df = fold['val_pair_df']

            train_pairs = torch.tensor(
                train_pair_df[['h1_id', 'h2_id']].values.T.astype(np.int64),
                dtype=torch.long,
            ).to(device)
            train_labels = torch.tensor(
                train_pair_df['label'].values.astype(np.float32),
                dtype=torch.float,
            ).to(device)
            val_pairs = torch.tensor(
                val_pair_df[['h1_id', 'h2_id']].values.T.astype(np.int64),
                dtype=torch.long,
            ).to(device)
            val_labels = torch.tensor(
                val_pair_df['label'].values.astype(np.float32),
                dtype=torch.float,
            ).to(device)

            _, val_mse, val_r2, _, _, _, _ = train_fixed_epochs(
                hidden_channels=hidden_channels,
                lr=lr,
                epochs=epoch_candidate,
                num_heads=num_heads,
                data=data,
                train_pairs=train_pairs,
                train_labels=train_labels,
                val_pairs=val_pairs,
                val_labels=val_labels,
                herb_dim=herb_dim,
                ingredient_dim=ingredient_dim,
                target_dim=target_dim,
                metadata=metadata,
                device=device,
            )

            candidate_fold_results.append({
                'Fold': fold['fold'],
                'Epoch': int(epoch_candidate),
                'Val_MSE': float(val_mse),
                'Val_R2': float(val_r2),
                'Num_Train_Pairs': fold['num_train_pairs'],
                'Num_Val_Pairs': fold['num_val_pairs'],
                'Train_Val_Ratio': float(fold['train_val_ratio']),
                'Num_Val_Anchor_Herbs': int(fold['num_val_anchor_herbs']),
            })
            print(
                f"Fold {fold['fold']} Finished. Epoch: {epoch_candidate}, "
                f"Val MSE: {val_mse:.4f}, Val R2: {val_r2:.4f}"
            )

        candidate_mean_mse = float(np.mean([x['Val_MSE'] for x in candidate_fold_results]))
        candidate_std_mse = float(np.std([x['Val_MSE'] for x in candidate_fold_results]))
        candidate_mean_r2 = float(np.mean([x['Val_R2'] for x in candidate_fold_results]))
        candidate_std_r2 = float(np.std([x['Val_R2'] for x in candidate_fold_results]))

        grid_results.append({
            'Epoch': int(epoch_candidate),
            'CV_MSE_Mean': candidate_mean_mse,
            'CV_MSE_Std': candidate_std_mse,
            'CV_R2_Mean': candidate_mean_r2,
            'CV_R2_Std': candidate_std_r2,
        })
        print(
            f"Epoch {epoch_candidate} Summary: "
            f"CV MSE={candidate_mean_mse:.4f}, "
            f"CV R2={candidate_mean_r2:.4f}"
        )

        if best_epoch is None or (candidate_mean_r2 > best_epoch_mean_r2) or (
            np.isclose(candidate_mean_r2, best_epoch_mean_r2) and candidate_mean_mse < best_epoch_mean_mse
        ):
            best_epoch = int(epoch_candidate)
            best_epoch_fold_results = candidate_fold_results
            best_epoch_mean_r2 = candidate_mean_r2
            best_epoch_mean_mse = candidate_mean_mse

    print('\n--- Best Epoch Selected by CV Mean ---')
    print(f'Best Epoch: {best_epoch}')
    print(f'Best CV Mean MSE: {best_epoch_mean_mse:.4f}')
    print(f'Best CV Mean R2: {best_epoch_mean_r2:.4f}')

    print('\n--- Re-training best epoch on each fold for plotting ---')
    plot_fold_results = []
    for fold in folds:
        print(f"--- Plot Fold {fold['fold']}/{n_folds}, Epoch={best_epoch} ---")
        train_pair_df = fold['train_pair_df']
        val_pair_df = fold['val_pair_df']

        train_pairs = torch.tensor(
            train_pair_df[['h1_id', 'h2_id']].values.T.astype(np.int64),
            dtype=torch.long,
        ).to(device)
        train_labels = torch.tensor(
            train_pair_df['label'].values.astype(np.float32),
            dtype=torch.float,
        ).to(device)
        val_pairs = torch.tensor(
            val_pair_df[['h1_id', 'h2_id']].values.T.astype(np.int64),
            dtype=torch.long,
        ).to(device)
        val_labels = torch.tensor(
            val_pair_df['label'].values.astype(np.float32),
            dtype=torch.float,
        ).to(device)

        _, val_mse, val_r2, train_true, train_pred, val_true, val_pred = train_fixed_epochs(
            hidden_channels=hidden_channels,
            lr=lr,
            epochs=best_epoch,
            num_heads=num_heads,
            data=data,
            train_pairs=train_pairs,
            train_labels=train_labels,
            val_pairs=val_pairs,
            val_labels=val_labels,
            herb_dim=herb_dim,
            ingredient_dim=ingredient_dim,
            target_dim=target_dim,
            metadata=metadata,
            device=device,
        )

        plot_fold_regression(
            train_true=train_true,
            train_pred=train_pred,
            val_true=val_true,
            val_pred=val_pred,
            val_r2=val_r2,
            fold=fold['fold'],
            epoch=best_epoch,
            output_dir=output_dir,
        )

        plot_fold_results.append({
            'Fold': fold['fold'],
            'Epoch': int(best_epoch),
            'Val_MSE': float(val_mse),
            'Val_R2': float(val_r2),
            'Num_Train_Pairs': fold['num_train_pairs'],
            'Num_Val_Pairs': fold['num_val_pairs'],
            'Train_Val_Ratio': float(fold['train_val_ratio']),
            'Num_Val_Anchor_Herbs': int(fold['num_val_anchor_herbs']),
        })

    avg_best_epoch = int(best_epoch)
    avg_mse = float(np.mean([x['Val_MSE'] for x in best_epoch_fold_results]))
    avg_r2 = float(np.mean([x['Val_R2'] for x in best_epoch_fold_results]))

    grid_results_path = os.path.join(output_dir, 'epoch_grid_results.csv')
    pd.DataFrame(grid_results).sort_values(
        by=['CV_R2_Mean', 'CV_MSE_Mean'],
        ascending=[False, True]
    ).to_csv(grid_results_path, index=False)
    print(f"Epoch grid results saved to '{grid_results_path}'")

    results = {
        'Split_Mode': 'fixed_grouped_test_plus_grouped_repeated_5fold_validation',
        'Model_Type': 'HGT',
        'Hidden_Channels': hidden_channels,
        'Learning_Rate': lr,
        'Heads': num_heads,
        'Selected_Epoch': avg_best_epoch,
        'Average_Val_MSE': avg_mse,
        'Average_Val_R2': avg_r2,
        'Epoch_Candidates': [int(x) for x in epoch_candidates],
        'Base_Search_Epochs': base_search_epochs,
        'Test_Size': test_size,
        'Num_Folds': n_folds,
        'Min_Train_Val_Ratio': min_train_val_ratio,
        'Max_Train_Val_Ratio': max_train_val_ratio,
        'Split_Random_State': split_random_state,
        'CV_Random_State': cv_random_state,
        'Split_Info': split_info,
        'Grid_Results': grid_results,
        'Fold_Results': best_epoch_fold_results,
        'Plot_Fold_Results': plot_fold_results,
    }

    results_path = os.path.join(output_dir, 'epoch_search_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"\nEpoch search results saved to '{results_path}'")
    print('Experiment completed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Run HGT epoch grid search with fixed grouped test split and grouped approximate 5-fold validation.'
    )
    parser.add_argument('--ingredient_feats', type=str, default='maccs', choices=['maccs', 'morgan', 'rdkit'])
    parser.add_argument('--target_feats', type=str, default='esm', choices=['esm', 'probert'])
    parser.add_argument('--test_size', type=float, default=0.05, help='Outer held-out test anchor herb ratio.')
    parser.add_argument('--n_folds', type=int, default=5, help='Number of grouped validation folds on dev.')
    parser.add_argument('--min_train_val_ratio', type=float, default=4.0, help='Minimum allowed train/val pair ratio.')
    parser.add_argument('--max_train_val_ratio', type=float, default=8.0, help='Maximum allowed train/val pair ratio.')
    parser.add_argument('--split_random_state', type=int, default=66, help='Random seed for outer held-out test split.')
    parser.add_argument('--cv_random_state', type=int, default=66, help='Random seed for grouped CV fold generation on dev.')
    parser.add_argument('--epoch_candidates', type=int, nargs='+', default=[300, 400, 500, 600, 700, 800], help='Epoch grid candidates.')
    args = parser.parse_args()

    run_epoch_grid_search(
        ingredient_feat_type=args.ingredient_feats,
        target_feat_type=args.target_feats,
        test_size=args.test_size,
        n_folds=args.n_folds,
        min_train_val_ratio=args.min_train_val_ratio,
        max_train_val_ratio=args.max_train_val_ratio,
        split_random_state=args.split_random_state,
        cv_random_state=args.cv_random_state,
        epoch_candidates=args.epoch_candidates,
    )
