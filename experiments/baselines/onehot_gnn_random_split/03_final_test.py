import argparse
import json

import torch

from common import evaluate_model, load_onehot_graph, output_path, random_pair_split, train_model


def main():
    parser = argparse.ArgumentParser(description="One-hot GNN baseline final random-split test.")
    parser.add_argument("--test_size", type=float, default=0.1)
    parser.add_argument("--split_random_state", type=int, default=66)
    parser.add_argument("--output_dir", type=str, default="baseline_onehot_random_split")
    args = parser.parse_args()

    out_dir = output_path(args.output_dir)
    epoch_path = out_dir / "epoch_search_results.json"
    best_params_path = out_dir / "best_params.json"
    if not epoch_path.exists():
        raise FileNotFoundError(f"Epoch search file not found: {epoch_path}")
    if not best_params_path.exists():
        raise FileNotFoundError(f"Hyperparameter file not found: {best_params_path}")

    with open(epoch_path, "r", encoding="utf-8") as f:
        epoch_results = json.load(f)
    with open(best_params_path, "r", encoding="utf-8") as f:
        best_params = json.load(f)

    hidden_channels = int(epoch_results.get("Hidden_Channels", best_params["Hidden"]))
    lr = float(epoch_results.get("Learning_Rate", best_params["LR"]))
    epochs = int(epoch_results.get("Average_Best_Epoch", best_params.get("Epochs", 500)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print(f"Hidden channels: {hidden_channels}, learning rate: {lr}, epochs: {epochs}")

    data, herb_pairs, compat_labels = load_onehot_graph(device)
    train_idx, test_idx = random_pair_split(
        herb_pairs.shape[1], test_size=args.test_size, random_state=args.split_random_state
    )

    train_pairs = herb_pairs[:, train_idx]
    train_labels = compat_labels[train_idx]
    test_pairs = herb_pairs[:, test_idx]
    test_labels = compat_labels[test_idx]

    model, _ = train_model(hidden_channels, lr, epochs, data, train_pairs, train_labels, device)
    train_mse, train_rmse, train_mae, train_r2, _, _ = evaluate_model(
        model, data, train_pairs, train_labels
    )
    test_mse, test_rmse, test_mae, test_r2, _, _ = evaluate_model(
        model, data, test_pairs, test_labels
    )

    results = {
        "Model": "OneHot_GNN_Baseline",
        "Split_Mode": "random_pair_split",
        "Hidden_Channels": hidden_channels,
        "Learning_Rate": lr,
        "Epochs": epochs,
        "Split_Random_State": args.split_random_state,
        "Test_Size": args.test_size,
        "Num_Train_Pairs": int(train_pairs.shape[1]),
        "Num_Test_Pairs": int(test_pairs.shape[1]),
        "Train_MSE": train_mse,
        "Train_RMSE": train_rmse,
        "Train_MAE": train_mae,
        "Train_R2": train_r2,
        "Test_MSE": test_mse,
        "Test_RMSE": test_rmse,
        "Test_MAE": test_mae,
        "Test_R2": test_r2,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "test_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print(
        f"Test MSE: {test_mse:.4f}, RMSE: {test_rmse:.4f}, "
        f"MAE: {test_mae:.4f}, R2: {test_r2:.4f}"
    )
    print(f"Saved: {out_dir / 'test_results.json'}")


if __name__ == "__main__":
    main()
