import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from bots.alphazero_mcts import AlphaZeroNet


def train_alphazero_sl(
    data_path: str = "data/train_dataset.npz",
    out_path: str = "weights/alphazero_net.pt",
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 1e-3,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Pre-training AlphaZeroNet (Supervised) on {device}")

    raw = np.load(data_path)
    planes = torch.from_numpy(raw["planes"]).float()
    moves = torch.from_numpy(raw["moves"]).long()
    outcomes = torch.from_numpy(raw["outcomes"]).float()

    dataset = TensorDataset(planes, moves, outcomes)
    val_size = int(0.1 * len(dataset))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=True)

    model = AlphaZeroNet().to(device)
    policy_loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    value_loss_fn = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for p_b, m_b, o_b in train_loader:
            p_b = p_b.to(device, non_blocking=True)
            m_b = m_b.to(device, non_blocking=True)
            o_b = o_b.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits, val = model(p_b)
            loss = policy_loss_fn(logits, m_b) + value_loss_fn(val, o_b)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * p_b.size(0)

        scheduler.step()
        train_loss /= train_size

        model.eval()
        val_loss = 0.0
        top1_correct = 0
        with torch.no_grad():
            for p_b, m_b, o_b in val_loader:
                p_b = p_b.to(device, non_blocking=True)
                m_b = m_b.to(device, non_blocking=True)
                o_b = o_b.to(device, non_blocking=True)

                logits, val = model(p_b)
                loss = policy_loss_fn(logits, m_b) + value_loss_fn(val, o_b)
                val_loss += loss.item() * p_b.size(0)
                top1_correct += (logits.argmax(dim=-1) == m_b).sum().item()

        val_loss /= val_size
        top1_acc = top1_correct / val_size * 100.0
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Policy Top-1: {top1_acc:.2f}%"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), out_path)

    print(f"Saved pre-trained AlphaZeroNet (Best Val Loss: {best_val_loss:.4f}) to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/train_dataset.npz")
    parser.add_argument("--out", type=str, default="weights/alphazero_net.pt")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    train_alphazero_sl(
        data_path=args.data,
        out_path=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )