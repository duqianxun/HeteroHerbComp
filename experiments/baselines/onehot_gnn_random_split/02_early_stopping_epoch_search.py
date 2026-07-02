import argparse
import copy
import json

import numpy as np
import torch
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold

from common import CompatibilityPredictor, load_onehot_graph, output_path, random_pair_split


def train_with_early_stopping(
    hidden_channels,
    lr,
    max_epochs,
    patience,
    min_epochs,
    data,
    pairs,
    labels,
    train_idx,
    val_idx,
    device,
):
    model = CompatibilityPredictor(hidden_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.MSELoss()

    train_pairs = pairs[:, train_idx]
    train_labels = labels[train_idx]
    val_pairs = pairs[:, val_idx]
    val_labels = labels[val_idx]

    best_val_mse = float("inf")
    best_epoch = 0
    patience_counter = 0
    best_model_state = None

    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        pred = model(data, train_pairs)
        train_loss = criterion(pred, train_labels)
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(data, val_pairs)
            val_mse = criterion(val_pred, val_labels).item()

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch >= min_epochs and patience_counter >= patience:
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    model.eval()
    with torch.no_grad():
        val_pred = model(data, val_pairs)
        y_true = val_labels.cpu().numpy()
        y_pred = val_pred.cpu().numpy()
        val_mse = mean_squared_error(y_true, y_pred)
        val_r2 = r2_score(y_true, y_pred)

    return best_epoch, float(val_mse), float(val_r2)


def main():
    parser = argparse.ArgumentParser(description="One-hot GNN baseline epoch search.")
    parser.add_argument("--test_size", type=float, default=0.1)
    parser.add_argument("--split_random_state", type=int, default=66)
    parser.add_argument("--cv_random_state", type=int, default=42)
    parser.add_argument("--max_epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--min_epochs", type=int, default=80)
    parser.add_argument("--output_dir", type=str, default="baseline_onehot_random_split")
    args = parser.parse_args()

    out_dir = output_path(args.output_dir)
    best_params_path = out_dir / "best_params.json"
    if not best_params_path.exists():
        raise FileNotFoundError(f"Hyperparameter file not found: {best_params_path}")

    with open(best_params_path, "r", encoding="utf-8") as f:
        best_params = json.load(f)

    hidden_channels = int(best_params["Hidden"])
    lr = float(best_params["LR"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print(f"Hidden channels: {hidden_channels}, learning rate: {lr}")

    data, herb_pairs, compat_labels = load_onehot_graph(device)
    trainval_idx, _ = random_pair_split(
        herb_pairs.shape[1], test_size=args.test_size, random_state=args.split_random_state
    )
    trainval_pairs = herb_pairs[:, trainval_idx]
    trainval_labels = compat_labels[trainval_idx]

    kf = KFold(n_splits=5, shuffle=True, random_state=args.cv_random_state)
    best_epochs, fold_mse, fold_r2 = [], [], []
    for fold, (train_idx, val_idx) in enumerate(kf.split(np.arange(trainval_pairs.shape[1])), start=1):
        epoch, mse, r2 = train_with_early_stopping(
            hidden_channels,
            lr,
            args.max_epochs,
            args.patience,
            args.min_epochs,
            data,
            trainval_pairs,
            trainval_labels,
            train_idx,
            val_idx,
            device,
        )
        best_epochs.append(epoch)
        fold_mse.append(mse)
        fold_r2.append(r2)
        print(f"Fold {fold}, Best Epoch: {epoch}, Val MSE: {mse:.4f}, Val R2: {r2:.4f}")

    results = {
        "Hidden_Channels": hidden_channels,
        "Learning_Rate": lr,
        "Average_Best_Epoch": int(np.mean(best_epochs)),
        "Average_Val_MSE": float(np.mean(fold_mse)),
        "Average_Val_R2": float(np.mean(fold_r2)),
        "Max_Epochs": args.max_epochs,
        "Patience": args.patience,
        "Minimum_Epochs": args.min_epochs,
        "Fold_Results": [
            {"Fold": i + 1, "Best_Epoch": int(e), "Val_MSE": float(m), "Val_R2": float(r)}
            for i, (e, m, r) in enumerate(zip(best_epochs, fold_mse, fold_r2))
        ],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "epoch_search_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    with open(out_dir / "early_stopping_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    print("Saved epoch search results.")


if __name__ == "__main__":
    main()
