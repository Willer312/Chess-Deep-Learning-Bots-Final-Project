import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from bots.transformer_bot import ChessTransformer


def train_transformer(
    data_path: str = "data/train_dataset.npz",
    out_path: str = "weights/chess_transformer.pt",
    epochs: int = 15,
    batch_size: int = 256,
    lr: float = 5e-4,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training ChessTransformer on {device}")

    raw = np.load(data_path)
    tokens = torch.from_numpy(raw["tokens"]).long()
    move_targets = torch.from_numpy(raw["moves"]).long()
    outcome_targets = torch.from_numpy(raw["outcomes"]).float()

    vocab_size = max(32, int(tokens.max().item()) + 1)
    seq_len = tokens.shape[1]

    dataset = TensorDataset(tokens, move_targets, outcome_targets)
    val_size = int(0.1 * len(dataset))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=True)

    model = ChessTransformer(vocab_size=vocab_size, seq_len=seq_len).to(device)
    policy_criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    value_criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc = 0.0
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for tok_b, move_b, out_b in train_loader:
            tok_b = tok_b.to(device, non_blocking=True)
            move_b = move_b.to(device, non_blocking=True)
            out_b = out_b.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits, val_pred = model(tok_b)
            loss = policy_criterion(logits, move_b) + 0.25 * value_criterion(val_pred, out_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item() * tok_b.size(0)

        scheduler.step()
        train_loss /= train_size

        model.eval()
        val_loss = 0.0
        top1_correct = 0
        top3_correct = 0
        with torch.no_grad():
            for tok_b, move_b, out_b in val_loader:
                tok_b = tok_b.to(device, non_blocking=True)
                move_b = move_b.to(device, non_blocking=True)
                out_b = out_b.to(device, non_blocking=True)

                logits, val_pred = model(tok_b)
                loss = policy_criterion(logits, move_b) + 0.25 * value_criterion(val_pred, out_b)
                val_loss += loss.item() * tok_b.size(0)

                top1_correct += (logits.argmax(dim=-1) == move_b).sum().item()
                top3_preds = logits.topk(3, dim=-1).indices
                top3_correct += (top3_preds == move_b.unsqueeze(-1)).any(dim=-1).sum().item()

        val_loss /= val_size
        top1_acc = top1_correct / val_size * 100.0
        top3_acc = top3_correct / val_size * 100.0

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Top-1 Acc: {top1_acc:.2f}% | Top-3 Acc: {top3_acc:.2f}%"
        )

        if top1_acc > best_val_acc:
            best_val_acc = top1_acc
            torch.save(model.state_dict(), out_path)

    print(f"Saved best ChessTransformer (Val Top-1: {best_val_acc:.2f}%) to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/train_dataset.npz")
    parser.add_argument("--out", type=str, default="weights/chess_transformer.pt")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    args = parser.parse_args()

    train_transformer(
        data_path=args.data,
        out_path=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )