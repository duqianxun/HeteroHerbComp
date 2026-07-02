import argparse
import json
from itertools import product

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold

from common import (
    evaluate_model,
    load_onehot_graph,
    output_path,
    random_pair_split,
    train_model,
)


def train_and_evaluate(hidden_channels, lr, epochs, data, pairs, labels, train_idx, val_idx, device):
    train_pairs = pairs[:, train_idx]
    train_labels = labels[train_idx]
    val_pairs = pairs[:, val_idx]
    val_labels = labels[val_idx]

    model, _ = train_model(hidden_channels, lr, epochs, data, train_pairs, train_labels, device)
    mse, rmse, mae, r2, _, _ = evaluate_model(model, data, val_pairs, val_labels)
    return mse, rmse, mae, r2


def main():
    parser = argparse.ArgumentParser(description="One-hot GNN baseline hyperparameter search.")
    parser.add_argument("--test_size", type=float, default=0.1)
    parser.add_argument("--split_random_state", type=int, default=66)
    parser.add_argument("--cv_random_state", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="baseline_onehot_random_split")
    args = parser.parse_args()

    learning_rates = [0.01, 0.001, 0.0001]
    hidden_channels_list = [64, 128, 256, 512]
    epochs_list = [500]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    data, herb_pairs, compat_labels = load_onehot_graph(device)
    trainval_idx, _ = random_pair_split(
        herb_pairs.shape[1], test_size=args.test_size, random_state=args.split_random_state
    )
    trainval_pairs = herb_pairs[:, trainval_idx]
    trainval_labels = compat_labels[trainval_idx]

    out_dir = output_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    kf = KFold(n_splits=5, shuffle=True, random_state=args.cv_random_state)
    for lr, hidden_channels, epochs in product(learning_rates, hidden_channels_list, epochs_list):
        fold_mse, fold_rmse, fold_mae, fold_r2 = [], [], [], []
        for fold, (train_idx, val_idx) in enumerate(kf.split(np.arange(trainval_pairs.shape[1])), start=1):
            mse, rmse, mae, r2 = train_and_evaluate(
                hidden_channels,
                lr,
                epochs,
                data,
                trainval_pairs,
                trainval_labels,
                train_idx,
                val_idx,
                device,
            )
            fold_mse.append(mse)
            fold_rmse.append(rmse)
            fold_mae.append(mae)
            fold_r2.append(r2)
            print(
                f"Fold {fold}, LR={lr}, Hidden={hidden_channels}, Epochs={epochs}, "
                f"MSE={mse:.4f}, R2={r2:.4f}"
            )

        record = {
            "LR": lr,
            "Hidden": hidden_channels,
            "Epochs": epochs,
            "Avg_MSE": float(np.mean(fold_mse)),
            "Avg_RMSE": float(np.mean(fold_rmse)),
            "Avg_MAE": float(np.mean(fold_mae)),
            "Avg_R2": float(np.mean(fold_r2)),
        }
        results.append(record)
        print(f"Average: {record}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(out_dir / "hyperparameter_results.csv", index=False)

    best_params = results_df.loc[results_df["Avg_R2"].idxmax()].to_dict()
    with open(out_dir / "best_params.json", "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=4)
    print("Best parameters:", best_params)


if __name__ == "__main__":
    main()
