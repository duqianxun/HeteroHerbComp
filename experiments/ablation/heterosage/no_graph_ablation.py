from pathlib import Path


def repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "data").is_dir():
            return parent
    raise FileNotFoundError("Could not locate repository data directory.")


def data_path(filename: str) -> str:
    return str(repo_root() / "data" / filename)
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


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


def grouped_anchor_split(pair_df, split_size=0.05, random_state=66, split_name='test'):
    all_pair_herbs = get_pair_herbs(pair_df)
    if len(all_pair_herbs) < 2:
        raise ValueError(f'Too few herbs to build {split_name} split.')

    _, selected_anchor_herbs = train_test_split(
        all_pair_herbs,
        test_size=split_size,
        random_state=random_state
    )
    selected_anchor_herbs = sorted(selected_anchor_herbs)

    remain_pair_df, selected_pair_df = split_pairs_by_anchor_herbs(pair_df, selected_anchor_herbs)

    if len(remain_pair_df) == 0:
        raise ValueError(f'No remaining pairs after grouped {split_name} split. Try smaller split_size.')
    if len(selected_pair_df) == 0:
        raise ValueError(f'No selected pairs after grouped {split_name} split. Try larger split_size.')

    split_info = {
        'split_name': split_name,
        'split_size': split_size,
        'random_state': random_state,
        'num_all_pair_herbs': len(all_pair_herbs),
        f'num_{split_name}_anchor_herbs': len(selected_anchor_herbs),
        f'num_remain_pairs_after_{split_name}': int(len(remain_pair_df)),
        f'num_{split_name}_pairs': int(len(selected_pair_df)),
        f'remain_pair_herbs_after_{split_name}': int(count_unique_pair_herbs(remain_pair_df)),
        f'{split_name}_pair_herbs': int(count_unique_pair_herbs(selected_pair_df)),
        f'{split_name}_anchor_herbs': selected_anchor_herbs,
    }
    return remain_pair_df, selected_pair_df, split_info


def build_herb_features(herb_names, herb2id, feature_df, id_col='herb'):
    if feature_df is None:
        raise ValueError('Herb feature file cannot be None.')
    if id_col not in feature_df.columns:
        raise ValueError(f"Expected id column '{id_col}' in herb feature file.")

    feature_dim = feature_df.shape[1] - 1
    if feature_dim <= 0:
        raise ValueError('Herb feature dimension must be > 0.')

    features = np.zeros((len(herb_names), feature_dim), dtype=np.float32)

    matched = 0
    for _, row in feature_df.iterrows():
        herb_name = row[id_col]
        if herb_name in herb2id:
            features[herb2id[herb_name]] = row.drop(id_col).values.astype(np.float32)
            matched += 1

    print(f'herb features: dim={feature_dim}, matched herbs={matched}/{len(herb_names)}')
    return features, feature_dim


class HerbMLPEncoder(nn.Module):
    def __init__(self, herb_dim, hidden_channels, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(herb_dim, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU()
        )

    def forward(self, herb_x):
        return self.net(herb_x)


class CompatibilityPredictor(nn.Module):
    def __init__(self, herb_dim, hidden_channels, dropout):
        super().__init__()
        self.encoder = HerbMLPEncoder(herb_dim, hidden_channels, dropout)
        pair_dim = hidden_channels * 4
        self.predictor = nn.Sequential(
            nn.Linear(pair_dim, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Linear(hidden_channels // 2, 1)
        )

    def forward(self, herb_x, herb_pairs):
        herb_emb = self.encoder(herb_x)
        h1 = herb_emb[herb_pairs[0]]
        h2 = herb_emb[herb_pairs[1]]

        pair_feature = torch.cat([
            h1,
            h2,
            torch.abs(h1 - h2),
            h1 * h2
        ], dim=1)
        return self.predictor(pair_feature).squeeze(-1)


def train_model(model, herb_x, train_pairs, train_labels, lr, epochs):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.MSELoss()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        pred = model(herb_x, train_pairs)
        loss = criterion(pred, train_labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if epoch % 50 == 0 or epoch == epochs:
            print(f'Epoch {epoch}/{epochs}, Training Loss: {loss.item():.4f}')

    return model


def evaluate_model(model, herb_x, eval_pairs, eval_labels):
    model.eval()
    with torch.no_grad():
        pred = model(herb_x, eval_pairs)
        y_true = eval_labels.detach().cpu().numpy()
        y_pred = pred.detach().cpu().numpy()

        mse = mean_squared_error(y_true, y_pred)
        rmse = float(np.sqrt(mse))
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)

    return {
        'MSE': float(mse),
        'RMSE': float(rmse),
        'MAE': float(mae),
        'R2': float(r2),
        'y_true': y_true,
        'y_pred': y_pred
    }


def df_to_pair_tensors(pair_df, device):
    pairs = torch.tensor(
        pair_df[['h1_id', 'h2_id']].values.T.astype(np.int64),
        dtype=torch.long,
        device=device
    )
    labels = torch.tensor(
        pair_df['label'].values.astype(np.float32),
        dtype=torch.float,
        device=device
    )
    return pairs, labels


def run_grid_search(
    herb_x,
    herb_dim,
    train_pair_df,
    val_pair_df,
    device,
    output_dir,
    hidden_grid,
    lr_grid,
    dropout_grid,
    epochs_grid
):
    train_pairs, train_labels = df_to_pair_tensors(train_pair_df, device)
    val_pairs, val_labels = df_to_pair_tensors(val_pair_df, device)

    results = []

    print('\n--- Starting small grid search on train/val split ---')
    for hidden_channels in hidden_grid:
        for learning_rate in lr_grid:
            for dropout in dropout_grid:
                for epochs in epochs_grid:
                    print(
                        f'\n[Grid] Hidden={hidden_channels}, '
                        f'LR={learning_rate}, Dropout={dropout}, Epochs={epochs}'
                    )

                    model = CompatibilityPredictor(
                        herb_dim=herb_dim,
                        hidden_channels=hidden_channels,
                        dropout=dropout
                    ).to(device)

                    model = train_model(
                        model=model,
                        herb_x=herb_x,
                        train_pairs=train_pairs,
                        train_labels=train_labels,
                        lr=learning_rate,
                        epochs=epochs
                    )

                    train_metrics = evaluate_model(model, herb_x, train_pairs, train_labels)
                    val_metrics = evaluate_model(model, herb_x, val_pairs, val_labels)

                    result = {
                        'Hidden_Channels': int(hidden_channels),
                        'Learning_Rate': float(learning_rate),
                        'Dropout': float(dropout),
                        'Epochs': int(epochs),
                        'Train_MSE': train_metrics['MSE'],
                        'Train_RMSE': train_metrics['RMSE'],
                        'Train_MAE': train_metrics['MAE'],
                        'Train_R2': train_metrics['R2'],
                        'Val_MSE': val_metrics['MSE'],
                        'Val_RMSE': val_metrics['RMSE'],
                        'Val_MAE': val_metrics['MAE'],
                        'Val_R2': val_metrics['R2']
                    }
                    results.append(result)

                    print(
                        f"Train R2={train_metrics['R2']:.4f}, "
                        f"Val R2={val_metrics['R2']:.4f}, "
                        f"Val RMSE={val_metrics['RMSE']:.4f}"
                    )

    results_df = pd.DataFrame(results).sort_values(
        by=['Val_R2', 'Val_RMSE'],
        ascending=[False, True]
    )
    csv_path = os.path.join(output_dir, 'grid_search_results.csv')
    results_df.to_csv(csv_path, index=False)
    print(f"\nGrid search results saved to '{csv_path}'")

    best_row = results_df.iloc[0].to_dict()
    for key, value in list(best_row.items()):
        if isinstance(value, np.generic):
            best_row[key] = value.item()

    best_json_path = os.path.join(output_dir, 'best_hyperparameters.json')
    with open(best_json_path, 'w') as f:
        json.dump(best_row, f, indent=4)
    print(f"Best hyperparameters saved to '{best_json_path}'")

    return best_json_path, results_df


def train_final_10_runs(
    herb_x,
    herb_dim,
    dev_pair_df,
    test_pair_df,
    device,
    output_dir,
    best_json_path
):
    with open(best_json_path, 'r') as f:
        best_params = json.load(f)

    hidden_channels = int(best_params['Hidden_Channels'])
    learning_rate = float(best_params['Learning_Rate'])
    dropout = float(best_params['Dropout'])
    epochs = int(best_params['Epochs'])

    print('\n--- Final training on dev(train+val), repeated 10 times ---')
    print(f'Using best hyperparameters from: {best_json_path}')
    print(f'Hidden={hidden_channels}, LR={learning_rate}, Dropout={dropout}, Epochs={epochs}')

    dev_pairs, dev_labels = df_to_pair_tensors(dev_pair_df, device)
    test_pairs, test_labels = df_to_pair_tensors(test_pair_df, device)

    summary_records = []

    for run_idx in range(1, 11):
        print(f'\n===== Final Run {run_idx}/10 =====')

        model = CompatibilityPredictor(
            herb_dim=herb_dim,
            hidden_channels=hidden_channels,
            dropout=dropout
        ).to(device)

        model = train_model(
            model=model,
            herb_x=herb_x,
            train_pairs=dev_pairs,
            train_labels=dev_labels,
            lr=learning_rate,
            epochs=epochs
        )

        dev_metrics = evaluate_model(model, herb_x, dev_pairs, dev_labels)
        test_metrics = evaluate_model(model, herb_x, test_pairs, test_labels)

        result = {
            'Run_Index': int(run_idx),
            'Split_Mode': 'grouped_train_val_test_split_herb_only',
            'Use_Graph': False,
            'Use_Ingredient_Target': False,
            'Use_Only_Herb_Features': True,
            'Hidden_Channels': hidden_channels,
            'Learning_Rate': learning_rate,
            'Dropout': dropout,
            'Epochs': epochs,
            'Num_Dev_Pairs': int(len(dev_pair_df)),
            'Num_Test_Pairs': int(len(test_pair_df)),
            'Num_Dev_Pair_Herbs': int(count_unique_pair_herbs(dev_pair_df)),
            'Num_Test_Pair_Herbs': int(count_unique_pair_herbs(test_pair_df)),
            'Dev_MSE': dev_metrics['MSE'],
            'Dev_RMSE': dev_metrics['RMSE'],
            'Dev_MAE': dev_metrics['MAE'],
            'Dev_R2': dev_metrics['R2'],
            'Test_MSE': test_metrics['MSE'],
            'Test_RMSE': test_metrics['RMSE'],
            'Test_MAE': test_metrics['MAE'],
            'Test_R2': test_metrics['R2']
        }

        save_name = f'test_result{run_idx:02d}.json'
        save_path = os.path.join(output_dir, save_name)
        with open(save_path, 'w') as f:
            json.dump(result, f, indent=4)

        summary_records.append(result)

        print(
            f"Saved {save_name} | "
            f"Dev R2={dev_metrics['R2']:.4f}, Test R2={test_metrics['R2']:.4f}"
        )

    summary_df = pd.DataFrame(summary_records)
    summary_path = os.path.join(output_dir, 'final_10_runs_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"\nFinal 10-run summary saved to '{summary_path}'")


def main():
    parser = argparse.ArgumentParser(
        description='Herb-only ablation: grouped test split + grouped val split + small grid search + 10 final runs.'
    )
    parser.add_argument('--test_size', type=float, default=0.05, help='Outer grouped test split ratio by herb anchors.')
    parser.add_argument('--val_size', type=float, default=0.10, help='Inner grouped validation split ratio by herb anchors on dev set.')
    parser.add_argument('--split_seed', type=int, default=66, help='Seed for grouped test split.')
    parser.add_argument('--val_seed', type=int, default=66, help='Seed for grouped validation split.')

    parser.add_argument('--hidden_grid', type=int, nargs='*', default=[128, 256, 512])
    parser.add_argument('--lr_grid', type=float, nargs='*', default=[0.001, 0.0005, 0.0001])
    parser.add_argument('--dropout_grid', type=float, nargs='*', default=[0.0, 0.3])
    parser.add_argument('--epochs_grid', type=int, nargs='*', default=[200, 300, 500])

    parser.add_argument('--output_dir', type=str, default='herb_only_no_graph_search_66')
    args = parser.parse_args()

    compatibility_file = data_path("com_shuru.xlsx")
    herb_feature_file = data_path("herb_features.csv")

    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device:', device)
    print('Mode: herb-only prediction (NO graph structure)')
    print(f'Outer grouped test split seed={args.split_seed}, test_size={args.test_size}')
    print(f'Inner grouped val split seed={args.val_seed}, val_size={args.val_size}')
    print('Training initialization: NOT fixed')
    print(f'Output dir: {args.output_dir}')

    df_com = pd.read_excel(compatibility_file)
    df_herb_features = pd.read_csv(herb_feature_file)

    if df_herb_features.columns[0] != 'herb':
        df_herb_features.rename(columns={df_herb_features.columns[0]: 'herb'}, inplace=True)

    herbs = pd.unique(df_herb_features['herb'])
    herb2id = {name: i for i, name in enumerate(herbs)}

    herb_features, herb_dim = build_herb_features(
        herb_names=herbs,
        herb2id=herb2id,
        feature_df=df_herb_features,
        id_col='herb'
    )
    herb_x = torch.tensor(herb_features, dtype=torch.float, device=device)

    pair_df = build_pair_dataframe(df_com, herb2id)

    dev_pair_df, test_pair_df, test_split_info = grouped_anchor_split(
        pair_df=pair_df,
        split_size=args.test_size,
        random_state=args.split_seed,
        split_name='test'
    )

    train_pair_df, val_pair_df, val_split_info = grouped_anchor_split(
        pair_df=dev_pair_df,
        split_size=args.val_size,
        random_state=args.val_seed,
        split_name='val'
    )

    print('\n--- Split Summary ---')
    print(f'Total pairs: {len(pair_df)}')
    print(f'Dev pairs:   {len(dev_pair_df)}')
    print(f'Test pairs:  {len(test_pair_df)}')
    print(f'Train pairs: {len(train_pair_df)}')
    print(f'Val pairs:   {len(val_pair_df)}')
    print(f'Dev herbs:   {count_unique_pair_herbs(dev_pair_df)}')
    print(f'Test herbs:  {count_unique_pair_herbs(test_pair_df)}')
    print(f'Train herbs: {count_unique_pair_herbs(train_pair_df)}')
    print(f'Val herbs:   {count_unique_pair_herbs(val_pair_df)}')

    split_info = {
        'Split_Mode': 'grouped_test_split_then_grouped_val_split',
        'Test_Split_Info': test_split_info,
        'Val_Split_Info': val_split_info,
        'Num_All_Pairs': int(len(pair_df)),
        'Num_Dev_Pairs': int(len(dev_pair_df)),
        'Num_Test_Pairs': int(len(test_pair_df)),
        'Num_Train_Pairs': int(len(train_pair_df)),
        'Num_Val_Pairs': int(len(val_pair_df)),
        'Num_All_Pair_Herbs': int(count_unique_pair_herbs(pair_df)),
        'Num_Dev_Pair_Herbs': int(count_unique_pair_herbs(dev_pair_df)),
        'Num_Test_Pair_Herbs': int(count_unique_pair_herbs(test_pair_df)),
        'Num_Train_Pair_Herbs': int(count_unique_pair_herbs(train_pair_df)),
        'Num_Val_Pair_Herbs': int(count_unique_pair_herbs(val_pair_df)),
    }

    split_info_path = os.path.join(args.output_dir, 'split_info.json')
    with open(split_info_path, 'w') as f:
        json.dump(split_info, f, indent=4)
    print(f"Split info saved to '{split_info_path}'")

    best_json_path, _ = run_grid_search(
        herb_x=herb_x,
        herb_dim=herb_dim,
        train_pair_df=train_pair_df,
        val_pair_df=val_pair_df,
        device=device,
        output_dir=args.output_dir,
        hidden_grid=args.hidden_grid,
        lr_grid=args.lr_grid,
        dropout_grid=args.dropout_grid,
        epochs_grid=args.epochs_grid
    )

    with open(best_json_path, 'r') as f:
        best_params = json.load(f)

    best_params.update({
        'Split_Mode': 'grouped_test_split_then_grouped_val_split',
        'Test_Size': args.test_size,
        'Val_Size': args.val_size,
        'Split_Seed': args.split_seed,
        'Val_Seed': args.val_seed,
        'Training_Seed_Fixed': False,
        'Herb_Dim': int(herb_dim),
        'Split_Info_File': split_info_path
    })

    with open(best_json_path, 'w') as f:
        json.dump(best_params, f, indent=4)

    print(f"Best hyperparameter file updated with split metadata: '{best_json_path}'")

    train_final_10_runs(
        herb_x=herb_x,
        herb_dim=herb_dim,
        dev_pair_df=dev_pair_df,
        test_pair_df=test_pair_df,
        device=device,
        output_dir=args.output_dir,
        best_json_path=best_json_path
    )

    print('\nAll done.')


if __name__ == '__main__':
    main()
