"""Optional offline judge. No Stockfish choices or analyses go into the players."""

import argparse, csv, json, random, sys, time
from pathlib import Path
import chess, chess.pgn, chess.engine
import numpy as np
import torch


def positions(path, n):
    rng = random.Random(817)
    with open(path, encoding="utf-8-sig") as f:
        for _ in range(40000):
            if not chess.pgn.skip_game(f):
                raise ValueError("PGN too short")
        while n:
            g = chess.pgn.read_game(f)
            if not g:
                raise ValueError("PGN too short")
            moves = list(g.mainline_moves())
            if (
                g.errors
                or len(moves) < 30
                or g.headers.get("Variant", "Standard") != "Standard"
            ):
                continue
            b = g.board()
            for m in moves[: rng.randint(12, min(len(moves) - 2, 75))]:
                b.push(m)
            if b.is_game_over(claim_draw=True) or b.legal_moves.count() < 3:
                continue
            yield b
            n -= 1


def original(root):
    sys.path.insert(0, str(root.resolve()))
    from bots.policy_cnn import PolicyCNNBot
    from bots.transformer_bot import TransformerBot
    from bots.alphazero_mcts import AlphaZeroMCTSBot
    from bots.value_search import ValueSearchBot

    return {
        key: cls(weights_path=str((root / "weights" / file).resolve(strict=True)))
        for key, cls, file in [
            ("resnet", PolicyCNNBot, "policy_resnet.pt"),
            ("transformer", TransformerBot, "chess_transformer.pt"),
            ("value", ValueSearchBot, "value_mlp.pt"),
            ("az", AlphaZeroMCTSBot, "alphazero_net.pt"),
        ]
    }


def main(a):
    torch.set_num_threads(1)
    if a.mode == "old":
        bots = original(Path(a.project))
    else:
        from engine import players

        bots = players(a.weights)
    if a.mode != "judge":
        with open(a.mode + ".csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "fen", "model", "move", "ms"])
            for i, b in enumerate(positions(a.pgn, a.count)):
                for key, bot in bots.items():
                    t = time.perf_counter()
                    if a.mode == "old":
                        m = bot.select_move(b.copy(), 200, 5).move
                    else:
                        m = bot.choose(b.copy(), 10, 200, 42)["move"]
                    writer.writerow(
                        [
                            i,
                            b.fen(),
                            key,
                            m.uci(),
                            round(1000 * (time.perf_counter() - t), 2),
                        ]
                    )
                f.flush()
                if i % 10 == 0:
                    print(i, flush=True)
        return
    with chess.engine.SimpleEngine.popen_uci(a.stockfish) as sf:
        data = {}
        for mode in ("old", "new"):
            with open(mode + ".csv") as f:
                for row in csv.DictReader(f):
                    data.setdefault(row["fen"], {})[mode + "_" + row["model"]] = row
        results = {}
        with open("judge.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["fen", "system", "move", "reference", "loss_cp", "ms"])
            for fen, items in data.items():
                assert len(items) == 8
                b = chess.Board(fen)

                def analyse(m=None):
                    info = sf.analyse(
                        b,
                        chess.engine.Limit(nodes=a.nodes),
                        game=object(),
                        root_moves=[chess.Move.from_uci(m)] if m else None,
                    )
                    return info["pv"][0].uci(), info["score"].pov(b.turn).score(
                        mate_score=10000
                    )

                best, score = analyse()
                cache = {best: score}
                for k, r in items.items():
                    m = r["move"]
                    if m not in cache:
                        cache[m] = analyse(m)[1]
                    loss = max(0, min(1000, score - cache[m]))
                    writer.writerow([fen, k, m, best, loss, r["ms"]])
                    results.setdefault(k, []).append((loss, float(r["ms"]), m == best))
        report = {"judge": sf.id["name"], "nodes": a.nodes}
        for key, rows in results.items():
            loss, ms, hit = np.array(rows).T
            report[key] = dict(
                n=len(loss),
                mean_capped_cp=round(loss.mean(), 1),
                losses_ge_200=int((loss >= 200).sum()),
                matches=int(hit.sum()),
                mean_ms=round(ms.mean(), 1),
            )
        Path("judge.json").write_text(json.dumps(report, indent=2))
        print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["old", "new", "judge"])
    p.add_argument("--pgn", default="../data/lichess_elite.pgn")
    p.add_argument("--project", default="..")
    p.add_argument("--weights", default="weights")
    p.add_argument("--stockfish", default="stockfish")
    p.add_argument("--nodes", type=int, default=12000)
    p.add_argument("--count", type=int, default=80)
    main(p.parse_args())
