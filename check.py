import json, io
import numpy as np
import chess, chess.pgn, torch
from engine import players, outcome, ROOT
from features import encode
from tournament import standings


def check():
    bots = players()
    b = chess.Board()
    for key, bot in bots.items():
        for level in range(1, 11):
            result = bot.choose(b, level, 25)
            assert result["move"] in b.legal_moves and not b.move_stack
        mate = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
        mate.push(bot.choose(mate, 10, 50)["move"])
        assert mate.is_checkmate(), key
    games = json.loads((ROOT / "results/games.json").read_text(encoding="utf8"))
    assert len(games) == len(set((g["white"], g["black"]) for g in games)) == 12
    for g in games:
        rec = chess.pgn.read_game(io.StringIO(g["pgn"]))
        assert not rec.errors and rec.headers["Result"] == g["result"]
        b = rec.board()
        assert [m.uci() for m in rec.mainline_moves()] == g["moves"]
        for i, m in enumerate(rec.mainline_moves()):
            assert b.san(m) == g["san"][i]
            b.push(m)
            assert b.board_fen() == g["boards"][i + 1]
        assert outcome(b)[0] == g["result"] or (
            b.ply() == 240 and g["reason"] == "Exhibition move limit"
        )
        v = bots["value"]
        x = encode(b)
        assert abs(v.fast(x) - v.net(torch.from_numpy(x[None]))[1].item()) < 1e-5
    print(
        "All 40 level checks, mate tests and 12 game replays passed.", standings(games)
    )


if __name__ == "__main__":
    check()
