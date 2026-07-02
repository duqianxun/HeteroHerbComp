from pathlib import Path


def repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "data").is_dir():
            return parent
    raise FileNotFoundError("Could not locate repository data directory.")


def data_path(filename: str) -> str:
    return str(repo_root() / "data" / filename)


def output_path(ingredient_feat_type: str, target_feat_type: str) -> Path:
    return repo_root() / "results" / "semi_cold_start" / "heterosage" / f"{ingredient_feat_type}_{target_feat_type}"
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv, Linear
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from itertools import product
import json
import os
import argparse
import math
import random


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
    """
    Any pair touching any herb in anchor_herbs goes to selected set.
    Others remain in residual set.
    """
    anchor_herbs = set(anchor_herbs)
    is_selected = pair_df['h1_name'].isin(anchor_herbs) | pair_df['h2_name'].isin(anchor_herbs)
    selected_df = pair_df[is_selected].copy()
    residual_df = pair_df[~is_selected].copy()
    return residual_df, selected_df


def grouped_train_test_split(pair_df, test_size=0.05, random_state=66):
    """
    Fixed test split by herb anchors:
    Any pair touching a test anchor herb -> test
    Remaining pairs -> dev
    """
    all_pair_herbs = get_pair_herbs(pair_df)
    if len(all_pair_herbs) < 2:
        raise ValueError('Too few herbs to split.')

    dev_anchor_herbs, test_anchor_herbs = train_test_split(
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


def build_pair_count_by_herb(dev_pair_df, dev_herbs):
    """
    Count how many pairs each herb touches in dev_pair_df.
    """
    herb_to_count = {h: 0 for h in dev_herbs}
    for _, row in dev_pair_df[['h1_name', 'h2_name']].iterrows():
        herb_to_count[row['h1_name']] += 1
        herb_to_count[row['h2_name']] += 1
    return herb_to_count


def try_build_one_fold(
    dev_pair_df,
    dev_herbs,
    target_min_ratio,
    target_max_ratio,
    rng
):
    """
    Build one fold by selecting val anchor herbs until train/val ratio falls into [min_ratio, max_ratio].
    Ratio means: len(train_pairs) / len(val_pairs)
    """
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

        # Exact acceptable range
        if target_min_ratio <= ratio <= target_max_ratio:
            return candidate

        # Track closest candidate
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

        # Once val is too large, adding more herbs only makes ratio smaller.
        # If already below min ratio, stop.
        if ratio < target_min_ratio:
            break

    return best


def generate_grouped_five_folds(
    dev_pair_df,
    n_folds=5,
    min_train_val_ratio=4.0,
    max_train_val_ratio=8.0,
    random_state=66,
    max_global_attempts=200
):
    """
    Generate n_folds validation splits on dev data.
    Each fold:
      - val is created by herb anchors
      - any pair touching val herb goes to val
      - train/val pair ratio should be roughly within [4, 8]

    This is not strict partition CV. It is repeated grouped holdout with 5 folds,
    matching your desired ratio constraint better.
    """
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
            rng=rng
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

        fold_info = {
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
        }
        folds.append(fold_info)

    if len(folds) < n_folds:
        raise ValueError(
            f'Only generated {len(folds)} valid folds under ratio constraint '
            f'[{min_train_val_ratio}, {max_train_val_ratio}]. '
            f'Try relaxing the ratio range or increasing max_global_attempts.'
        )

    return folds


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
        x_dict = {
            'herb': self.herb_lin(x_dict['herb']),
            'ingredient': self.ingredient_lin(x_dict['ingredient']),
            'target': self.target_lin(x_dict['target']),
        }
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


def train_one_fold(model, data, train_pairs, train_labels, val_pairs, val_labels, lr, epochs):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        pred = model(data, train_pairs)
        loss = criterion(pred, train_labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

    model.eval()
    with torch.no_grad():
        val_pred = model(data, val_pairs)
        mse = criterion(val_pred, val_labels).item()
        r2 = r2_score(val_labels.cpu().numpy(), val_pred.cpu().numpy())

    return mse, r2


def run_hyperparameter_search(
    ingredient_feat_type,
    target_feat_type,
    test_size=0.05,
    n_folds=5,
    min_train_val_ratio=4.0,
    max_train_val_ratio=8.0,
    random_state=66
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    print(f'Ingredient features: {ingredient_feat_type}, Target features: {target_feat_type}')
    print(
        f'Split mode: fixed grouped test split + {n_folds} grouped validation folds, '
        f'train/val ratio in [{min_train_val_ratio}, {max_train_val_ratio}], '
        f'test_size={test_size}, random_state={random_state}'
    )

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
            'rdkit': data_path("ingredient_features_rdkit.csv")
        },
        'target': {
            'esm': data_path("target_features_esm.csv"),
            'probert': data_path("target_features_probert.csv")
        }
    }

    ingredient_feature_file = feature_files['ingredient'][ingredient_feat_type]
    target_feature_file = feature_files['target'][target_feat_type]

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
        random_state=random_state,
    )

    folds = generate_grouped_five_folds(
        dev_pair_df=dev_pair_df,
        n_folds=n_folds,
        min_train_val_ratio=min_train_val_ratio,
        max_train_val_ratio=max_train_val_ratio,
        random_state=random_state,
    )

    print(f"Total pairs: {len(pair_df)}")
    print(f"Dev pairs: {len(dev_pair_df)} | Test pairs (held out only): {len(test_pair_df)}")
    print(f"Dev herbs: {count_unique_pair_herbs(dev_pair_df)} | Test herbs: {count_unique_pair_herbs(test_pair_df)}")
    print('Validation folds summary:')
    for fold in folds:
        print(
            f"  Fold {fold['fold']}: "
            f"Train={fold['num_train_pairs']}, Val={fold['num_val_pairs']}, "
            f"Train/Val={fold['train_val_ratio']:.3f}, "
            f"Val anchor herbs={fold['num_val_anchor_herbs']}"
        )
    print('Hyperparameter search uses only dev folds. Test set is completely held out.')

    data = data.to(device)

    learning_rates = [0.01, 0.001, 0.0001]
    hidden_channels_list = [64, 128, 256, 512]
    epochs_list = [800]

    results = []
    print('\n--- Starting Hyperparameter Search on fixed-test + grouped 5-fold validation ---')

    for lr, hidden_channels, epochs in product(learning_rates, hidden_channels_list, epochs_list):
        fold_metrics = []

        for fold in folds:
            train_pair_df = fold['train_pair_df']
            val_pair_df = fold['val_pair_df']

            train_pairs = torch.tensor(
                train_pair_df[['h1_id', 'h2_id']].values.T.astype(np.int64),
                dtype=torch.long
            ).to(device)
            train_labels = torch.tensor(
                train_pair_df['label'].values.astype(np.float32),
                dtype=torch.float
            ).to(device)

            val_pairs = torch.tensor(
                val_pair_df[['h1_id', 'h2_id']].values.T.astype(np.int64),
                dtype=torch.long
            ).to(device)
            val_labels = torch.tensor(
                val_pair_df['label'].values.astype(np.float32),
                dtype=torch.float
            ).to(device)

            model = CompatibilityPredictor(hidden_channels, herb_dim, ingredient_dim, target_dim).to(device)
            mse, r2 = train_one_fold(
                model=model,
                data=data,
                train_pairs=train_pairs,
                train_labels=train_labels,
                val_pairs=val_pairs,
                val_labels=val_labels,
                lr=lr,
                epochs=epochs
            )
            fold_metrics.append({
                'fold': fold['fold'],
                'mse': mse,
                'r2': r2
            })

        mean_mse = float(np.mean([m['mse'] for m in fold_metrics]))
        std_mse = float(np.std([m['mse'] for m in fold_metrics]))
        mean_r2 = float(np.mean([m['r2'] for m in fold_metrics]))
        std_r2 = float(np.std([m['r2'] for m in fold_metrics]))

        results.append({
            'LR': lr,
            'Hidden': hidden_channels,
            'Epochs': epochs,
            'CV_MSE_Mean': mean_mse,
            'CV_MSE_Std': std_mse,
            'CV_R2_Mean': mean_r2,
            'CV_R2_Std': std_r2,
            'Test_Size': test_size,
            'Num_Folds': n_folds,
            'Min_Train_Val_Ratio': min_train_val_ratio,
            'Max_Train_Val_Ratio': max_train_val_ratio,
            'Random_State': random_state,
        })

        print(
            f'LR={lr}, Hidden={hidden_channels}, Epochs={epochs}, '
            f'CV MSE={mean_mse:.4f}, '
            f'CV R2={mean_r2:.4f}'
        )

    results_df = pd.DataFrame(results).sort_values(
        by=['CV_R2_Mean', 'CV_MSE_Mean'],
        ascending=[False, True]
    )

    results_path = os.path.join(output_dir, 'hyperparameter_results.csv')
    results_df.to_csv(results_path, index=False)
    print(f"Hyperparameter search results saved to '{results_path}'")

    fold_summary = []
    for fold in folds:
        fold_summary.append({
            'fold': fold['fold'],
            'num_train_pairs': fold['num_train_pairs'],
            'num_val_pairs': fold['num_val_pairs'],
            'train_val_ratio': fold['train_val_ratio'],
            'num_val_anchor_herbs': fold['num_val_anchor_herbs'],
            'train_pair_herbs': fold['train_pair_herbs'],
            'val_pair_herbs': fold['val_pair_herbs'],
        })

    best_params = results_df.iloc[0].to_dict()
    for key, value in list(best_params.items()):
        if isinstance(value, np.generic):
            best_params[key] = value.item()

    best_params.update({
        'Split_Mode': 'fixed_grouped_test_plus_grouped_repeated_5fold_validation',
        'Split_Info': split_info,
        'Fold_Summary': fold_summary,
    })

    best_params_path = os.path.join(output_dir, 'best_params.json')
    with open(best_params_path, 'w') as f:
        json.dump(best_params, f, indent=4)

    print(f"Best parameters saved to '{best_params_path}'")
    print('Experiment completed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Run Hyperparameter Search for Herb Compatibility Prediction with fixed grouped test split and grouped 5-fold validation.'
    )
    parser.add_argument('--ingredient_feats', type=str, default='maccs', choices=['maccs', 'morgan', 'rdkit'])
    parser.add_argument('--target_feats', type=str, default='esm', choices=['esm', 'probert'])
    parser.add_argument('--test_size', type=float, default=0.05, help='Outer held-out test anchor herb ratio.')
    parser.add_argument('--n_folds', type=int, default=5, help='Number of grouped validation folds on dev.')
    parser.add_argument('--min_train_val_ratio', type=float, default=4.0, help='Minimum allowed train/val pair ratio.')
    parser.add_argument('--max_train_val_ratio', type=float, default=8.0, help='Maximum allowed train/val pair ratio.')
    parser.add_argument('--random_state', type=int, default=66, help='Random seed for reproducible grouped splitting.')

    args = parser.parse_args()

    run_hyperparameter_search(
        ingredient_feat_type=args.ingredient_feats,
        target_feat_type=args.target_feats,
        test_size=args.test_size,
        n_folds=args.n_folds,
        min_train_val_ratio=args.min_train_val_ratio,
        max_train_val_ratio=args.max_train_val_ratio,
        random_state=args.random_state,
    )
