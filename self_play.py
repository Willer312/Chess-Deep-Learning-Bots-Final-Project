"""Optional AlphaZero-style fine-tuning. Save a candidate for comparison, never the starter."""

import argparse, random
from pathlib import Path
import chess, numpy as np, torch
from engine import Player, outcome
from features import encode, candidates


def main(a):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    rng = random.Random(42)
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(exist_ok=True, parents=True)
    bot = Player("az", a.weights)
    net = bot.net
    opt = torch.optim.AdamW(net.parameters(), lr=0.00005)
    rows = []
    for i in range(a.games):
        b = chess.Board()
        game = []
        with torch.inference_mode():
            while not outcome(b)[0] and b.ply() < a.cap:
                moves = list(b.legal_moves)
                probs, _ = bot.predict(b, moves)
                visits = bot.tree(b, dict(zip(moves, probs)), a.sims, float("inf"))
                pi = np.array([visits[m] for m in moves], np.float32)
                pi /= pi.sum()
                game.append((encode(b), candidates(b, moves), pi, b.turn))
                b.push(
                    rng.choices(moves, pi)[0] if b.ply() < 20 else moves[pi.argmax()]
                )
        result = outcome(b)[0]
        print(i + 1, result or "Truncated", flush=True)
        score = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}.get(result)
        for x, m, p, c in game:
            rows.append(
                (
                    x,
                    m,
                    p,
                    0 if score is None else score if c else -score,
                    score is not None,
                )
            )
    rng.shuffle(rows)
    net.train()
    for j in range(0, len(rows), 64):
        batch = rows[j : j + 64]
        size = max(len(row[1]) for row in batch)
        x, m, p, v, mask = zip(*batch)
        pad = lambda a: np.pad(a, [(0, size - len(a))] + [(0, 0)] * (a.ndim - 1))
        logits, z = net(
            torch.tensor(np.stack(x)), torch.tensor(np.stack(list(map(pad, m))))
        )
        policy = (
            -(torch.tensor(np.stack(list(map(pad, p)))) * logits.log_softmax(1))
            .sum(1)
            .mean()
        )
        loss = policy + (
            (z - torch.tensor(v)).square() * torch.tensor(mask)
        ).sum() / max(1, sum(mask))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    torch.save(dict(version=1, config=net.config, state=net.state_dict()), out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="weights")
    p.add_argument("--out", default="candidate/az.pt")
    p.add_argument("--games", type=int, default=12)
    p.add_argument("--sims", type=int, default=64)
    p.add_argument("--cap", type=int, default=240)
    a = p.parse_args()
    if min(a.games, a.sims, a.cap) < 1:
        p.error("Use positive arguments")
    main(a)
