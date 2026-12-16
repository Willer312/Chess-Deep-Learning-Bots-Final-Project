"""Build the server page or a double-clickable replay with no network requirements."""

import argparse, json
from pathlib import Path
import chess, chess.svg
from models import NAMES

ROOT = Path(__file__).resolve().parent


def render(folder, live=False, fixtures=None):
    path = Path(folder) / "games.json"
    games = json.loads(path.read_text(encoding="utf8")) if path.is_file() else []
    if not live and not games:
        raise ValueError("Run tournament.py first")
    data = dict(
        live=live,
        games=games,
        names=NAMES,
        fixtures=fixtures,
        pieces={p: chess.svg.piece(chess.Piece.from_symbol(p)) for p in "pnbrqkPNBRQK"},
    )
    template = (ROOT / "static/index.html").read_text(encoding="utf8")
    return template.replace(
        "/*PAYLOAD*/", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="FourKnights.html")
    args = p.parse_args()
    Path(args.out).write_text(render(args.results), encoding="utf8")
