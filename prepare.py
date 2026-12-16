"""Sample whole PGN records with deterministic per-game splits. Writes compact shards."""

import argparse, hashlib, io, json, random, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import chess.pgn
import numpy as np
from features import encode, candidates


def extract(task):
    pgn, offset, seed, samples, rating = task
    game = chess.pgn.read_game(io.StringIO(pgn))
    if game is None or game.errors:
        return
    h = game.headers
    try:
        if min(int(h[k]) for k in ("WhiteElo", "BlackElo")) < rating:
            return
    except (KeyError, ValueError):
        return
    result = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}.get(h.get("Result"))
    if result is None or h.get("Variant", "Standard") != "Standard" or "FEN" in h:
        return
    moves = list(game.mainline_moves())
    if len(moves) < 8:
        return
    key = " ".join(m.uci() for m in moves)
    uid = int.from_bytes(
        hashlib.blake2b(key.encode(), digest_size=8).digest(), "little"
    )
    rng = random.Random(seed ^ uid)
    split = rng.randrange(100)
    selected = set(rng.sample(range(len(moves)), min(samples, len(moves))))
    board = game.board()
    rows = []
    for ply, m in enumerate(moves):
        if ply in selected:
            legal = list(board.legal_moves)
            rows.append(
                (
                    encode(board),
                    candidates(board, legal),
                    legal.index(m),
                    result if board.turn else -result,
                    ply,
                )
            )
        board.push(m)
    return uid, (0 if split < 90 else 1 if split < 95 else 2), rows


def records(path, start, limit):
    with open(path, encoding="utf-8-sig") as f:
        for _ in range(start):
            if not chess.pgn.skip_game(f):
                return
        for i in range(start, start + limit):
            p = f.tell()
            if not chess.pgn.skip_game(f):
                break
            end = f.tell()
            f.seek(p)
            lines = []
            while f.tell() < end:
                lines.append(f.readline())
            yield i, "".join(lines)


def write(rows, folder, n):
    x, moves, target, value, ply, game, split = zip(*rows)
    np.savez(
        folder / f"part{n:05d}.npz",
        x=np.stack(x),
        moves=np.concatenate(moves),
        length=np.array(list(map(len, moves)), np.uint16),
        target=np.array(target, np.int16),
        value=np.array(value, np.int8),
        ply=np.array(ply, np.int32),
        game=np.array(game, np.uint64),
        split=np.array(split, np.uint8),
    )


def build(a):
    folder = Path(a.out)
    folder.mkdir(exist_ok=True, parents=True)
    if any(folder.glob("part*.npz")):
        raise ValueError("Use a fresh data folder")
    rows, seen = [], set()
    counts = [0, 0, 0]
    n = 0
    t = time.monotonic()
    stream = iter(records(a.pgn, a.start, a.games))
    from itertools import islice

    with ProcessPoolExecutor(a.workers) as pool:
        while batch := list(islice(stream, 512)):
            tasks = [(p, i, a.seed, a.samples, a.rating) for i, p in batch]
            for record in pool.map(extract, tasks, chunksize=8):
                if not record:
                    continue
                uid, split, game = record
                if uid in seen:
                    continue
                seen.add(uid)
                for row in game:
                    rows.append((*row, uid, split))
                    counts[split] += 1
            if len(rows) >= 12000:
                write(rows, folder, n)
                n += 1
                rows.clear()
                print(
                    len(seen),
                    counts,
                    round(time.monotonic() - t, 1),
                    "seconds",
                    flush=True,
                )
    if rows:
        write(rows, folder, n)
    meta = dict(vars(a), unique_games=len(seen), positions=counts)
    print(meta)
    (folder / "data.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pgn", default="../data/lichess_elite.pgn")
    p.add_argument("--out", default="data")
    for k, v in dict(
        games=16000, samples=16, start=0, rating=2000, seed=42, workers=6
    ).items():
        p.add_argument("--" + k, type=int, default=v)
    build(p.parse_args())
