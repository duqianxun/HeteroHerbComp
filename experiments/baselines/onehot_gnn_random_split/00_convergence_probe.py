import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import train_test_split

from common import CompatibilityPredictor, load_onehot_graph, output_path, random_pair_split


def main():
    parser = argparse.ArgumentParser(description="One-hot GNN baseline convergence probe.")
    parser.add_argument("--hidden_channels", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--test_size", type=float, default=0.1)
    parser.add_argument("--split_random_state", type=int, default=66)
    parser.add_argument("--val_random_state", type=int, default=66)
    parser.add_argument("--output_dir", type=str, default="baseline_onehot_random_split_probe")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    data, herb_pairs, compat_labels = load_onehot_graph(device)
    trainval_idx, _ = random_pair_split(
        herb_pairs.shape[1], test_size=args.test_size, random_state=args.split_random_state
    )
    train_idx, val_idx = train_test_split(
        trainval_idx, test_size=0.1, random_state=args.val_random_state
    )

    train_pairs = herb_pairs[:, train_idx]
    train_labels = compat_labels[train_idx]
    val_pairs = herb_pairs[:, val_idx]
    val_labels = compat_labels[val_idx]

    model = CompatibilityPredictor(args.hidden_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = torch.nn.MSELoss()
    train_losses = []
    val_losses = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        pred = model(data, train_pairs)
        train_loss = criterion(pred, train_labels)
        train_loss.backward()
        optimizer.step()
        train_losses.append(train_loss.item())

        model.eval()
        with torch.no_grad():
            val_pred = model(data, val_pairs)
            val_loss = criterion(val_pred, val_labels).item()
        val_losses.append(val_loss)

        if epoch % 50 == 0:
            print(
                f"Epoch {epoch:03d}, Train Loss={train_loss.item():.4f}, "
                f"Val Loss={val_loss:.4f}"
            )

    out_dir = output_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams["font.family"] = "Arial"
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, args.epochs + 1), train_losses, label="Training Loss")
    plt.plot(range(1, args.epochs + 1), val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.legend()
    plt.grid(True)
    plot_path = out_dir / "loss_plot.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {plot_path}")


if __name__ == "__main__":
    main()
