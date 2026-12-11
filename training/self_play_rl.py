import argparse
from pathlib import Path
import chess
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from bots.alphazero_mcts import AlphaZeroMCTSBot
from core.board_encoder import encode_board_planes
from core.move_vocab import ACTION_SPACE_SIZE, move_to_index


def play_self_play_game(bot: AlphaZeroMCTSBot, max_plies: int = 120) -> list[tuple[np.ndarray, np.ndarray, float]]:
    board = chess.Board()
    history: list[tuple[np.ndarray, np.ndarray, chess.Color]] = []

    while not board.is_game_over() and board.ply() < max_plies:
        temp = 1.0 if board.ply() < 16 else 0.15
        move, visit_dist, _, _ = bot.run_mcts(board, time_limit_ms=600, temperature=temp)

        pi = np.zeros(ACTION_SPACE_SIZE, dtype=np.float32)
        for mv, prob in visit_dist.items():
            idx = move_to_index(mv, board.turn)
            if 0 <= idx < ACTION_SPACE_SIZE:
                pi[idx] = prob

        planes = encode_board_planes(board)
        history.append((planes, pi, board.turn))
        board.push(move)

    outcome = board.outcome()
    if outcome is None or outcome.winner is None:
        winner = None
    else:
        winner = outcome.winner

    samples = []
    for planes, pi, turn in history:
        if winner is None:
            z = 0.0
        elif winner == turn:
            z = 1.0
        else:
            z = -1.0
        samples.append((planes, pi, z))

    return samples


def run_self_play_rl(
    weights_path: str = "weights/alphazero_net.pt",
    games: int = 40,
    simulations: int = 48,
    train_epochs: int = 4,
    batch_size: int = 64,
    lr: float = 2e-4,
):
    bot = AlphaZeroMCTSBot(weights_path=weights_path, num_simulations=simulations)
    device = bot.device
    print(f"Running AlphaZero Self-Play RL ({games} games, {simulations} sims/move) on {device}")

    replay_planes = []
    replay_pis = []
    replay_zs = []

    wins_w, wins_b, draws = 0, 0, 0
    for g in range(1, games + 1):
        game_samples = play_self_play_game(bot)
        if not game_samples:
            continue

        first_z = game_samples[0][2]
        if first_z > 0:
            wins_w += 1
        elif first_z < 0:
            wins_b += 1
        else:
            draws += 1

        for planes, pi, z in game_samples:
            replay_planes.append(planes)
            replay_pis.append(pi)
            replay_zs.append(z)

        if g % 5 == 0 or g == games:
            print(
                f"Self-Play Game {g:02d}/{games:02d} | "
                f"Positions: {len(replay_planes)} | W/D/B: {wins_w}/{draws}/{wins_b}"
            )

    dataset = TensorDataset(
        torch.from_numpy(np.array(replay_planes, dtype=np.float32)),
        torch.from_numpy(np.array(replay_pis, dtype=np.float32)),
        torch.from_numpy(np.array(replay_zs, dtype=np.float32)),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(bot.model.parameters(), lr=lr, weight_decay=1e-4)
    bot.model.train()

    for epoch in range(1, train_epochs + 1):
        total_loss = 0.0
        for p_b, pi_b, z_b in loader:
            p_b = p_b.to(device)
            pi_b = pi_b.to(device)
            z_b = z_b.to(device)

            optimizer.zero_grad()
            logits, val = bot.model(p_b)
            log_probs = F.log_softmax(logits, dim=-1)
            policy_loss = -(pi_b * log_probs).sum(dim=-1).mean()
            value_loss = F.mse_loss(val, z_b)
            loss = policy_loss + value_loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * p_b.size(0)

        print(f"RL Update Epoch {epoch}/{train_epochs} | AlphaZero Loss: {total_loss / len(dataset):.4f}")

    Path(weights_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(bot.model.state_dict(), weights_path)
    print(f"Updated weights saved to {weights_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="weights/alphazero_net.pt")
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--simulations", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    run_self_play_rl(
        weights_path=args.weights,
        games=args.games,
        simulations=args.simulations,
        train_epochs=args.epochs,
        lr=args.lr,
    )