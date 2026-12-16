"""Paired openings in a balanced double round robin. PGNs include the book moves."""

import argparse, csv, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import chess, chess.pgn
from engine import players, outcome, NAMES, ROOT

BOOK = [
    ("Italian Game", "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5"),
    ("Queen’s Gambit Declined", "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6"),
    ("Sicilian Defense", "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6"),
]
PAIRS = [[(0, 1), (2, 3)], [(2, 0), (1, 3)], [(0, 3), (1, 2)]]


def schedule():
    names = list(NAMES)
    games = []
    for r, pairs in enumerate(PAIRS):
        opening, moves = BOOK[r]
        for reverse in (False, True):
            for a, b in pairs:
                if reverse:
                    a, b = b, a
                games.append(
                    dict(
                        white=names[a],
                        black=names[b],
                        book=moves.split(),
                        opening=opening,
                    )
                )
    return games


def notation(game):
    b = chess.Board(game.get("fen", chess.STARTING_FEN))
    g = chess.pgn.Game()
    g.setup(b)
    g.headers.update(
        Event="Four Knights",
        White=NAMES.get(game["white"], game["white"]),
        Black=NAMES.get(game["black"], game["black"]),
        Round=str(game.get("number", "-")),
        Result=game.get("result") or "*",
        Termination=game.get("reason") or "Unfinished",
        WhiteLevel=str(game.get("wl", game.get("level", "-"))),
        BlackLevel=str(game.get("bl", game.get("level", "-"))),
        MoveBudgetMs=str(game.get("ms", "-")),
    )
    n = g
    for token in game["moves"]:
        move = b.parse_uci(token)
        if not move:
            raise ValueError("Null move")
        b.push(move)
        n = n.add_variation(move)
    return str(g)


def standings(games):
    table = {k: dict(model=k, w=0, d=0, l=0, pts=0.0) for k in NAMES}
    for g in games:
        for key, win in [("white", "1-0"), ("black", "0-1")]:
            row = table[g[key]]
            if g["result"] == win:
                row["w"] += 1
                row["pts"] += 1
            elif g["result"] == "1/2-1/2":
                row["d"] += 1
                row["pts"] += 0.5
            else:
                row["l"] += 1
    return sorted(table.values(), key=lambda x: -x["pts"])


def initialize(folder):
    global bots
    bots = players(folder)


def play(job):
    number, g, level, ms, cap = job
    b = chess.Board()
    g.update(
        number=number,
        level=level,
        ms=ms,
        moves=[],
        san=[],
        boards=[b.board_fen()],
        stats=[],
    )

    def apply(m):
        g["moves"].append(m.uci())
        g["san"].append(b.san(m))
        b.push(m)
        g["boards"].append(b.board_fen())

    for u in g["book"]:
        apply(b.parse_uci(u))
    while True:
        result, reason = outcome(b)
        if result:
            break
        if b.ply() >= cap:
            result, reason = "1/2-1/2", "Exhibition move limit"
            break
        bot = bots[g["white" if b.turn else "black"]]
        row = bot.choose(b, level, ms, number * 10000 + b.ply())
        move = row.pop("move")
        assert move in b.legal_moves
        g["stats"].append(row)
        apply(move)
    g.update(result=result, reason=reason)
    g["pgn"] = notation(g)
    print(number, g["white"], g["black"], result, reason, b.ply(), flush=True)
    return g


def run(a):
    folder = Path(a.out)
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(i, g, a.level, a.ms, a.cap) for i, g in enumerate(schedule(), 1)]
    with ProcessPoolExecutor(
        a.workers, initializer=initialize, initargs=(a.weights,)
    ) as pool:
        games = list(pool.map(play, jobs))
    table = standings(games)
    (folder / "games.json").write_text(
        json.dumps(games, ensure_ascii=False), encoding="utf8"
    )
    (folder / "games.pgn").write_text(
        "\n\n".join(g["pgn"] for g in games) + "\n", encoding="utf8"
    )
    with (folder / "standings.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=table[0].keys())
        w.writeheader()
        w.writerows(table)
    print(table)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results")
    p.add_argument("--weights", default=str(ROOT / "weights"))
    p.add_argument("--level", type=int, choices=range(1, 11), default=10)
    p.add_argument("--ms", type=int, default=200)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--cap", type=int, default=240)
    run(p.parse_args())
