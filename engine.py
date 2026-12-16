"""CPU chess players. Stockfish is never used here."""

import math, random, time
from pathlib import Path
import chess
import numpy as np
import torch
from fastvalue import FastValue
from features import encode, candidates
from models import NAMES, load

ROOT = Path(__file__).resolve().parent
MATE = 100000
COST = (0, 100, 320, 335, 500, 930, 0)
# Allowed root moves for sampling, temperature in cp, max depth, max simulations, budget share.
LEVELS = {
    1: (64, 650, 0, 1, 0.05),
    2: (20, 380, 0, 2, 0.09),
    3: (12, 240, 1, 4, 0.14),
    4: (9, 155, 1, 7, 0.20),
    5: (7, 100, 2, 12, 0.28),
    6: (5, 65, 2, 20, 0.38),
    7: (4, 40, 3, 32, 0.50),
    8: (3, 24, 4, 55, 0.65),
    9: (2, 10, 5, 95, 0.82),
    10: (1, 0, 7, 180, 1.0),
}


def outcome(b):
    o = b.outcome()
    if o:
        return o.result(), o.termination.name.replace("_", " ").title()
    if b.is_repetition(3):
        return "1/2-1/2", "Threefold repetition"
    if b.halfmove_clock >= 100:
        return "1/2-1/2", "Fifty moves"
    return None, None


def square_bonus(pt, s, end):
    f, r = s % 8, s // 8
    centre = 7 - abs(f - 3.5) - abs(r - 3.5)
    if pt == 1:
        return [0, 0, 4, 12, 20, 38, 85, 0][r] * (2 if end else 1) + centre * 3
    if pt == 2:
        return centre * 10 - 30
    if pt == 3:
        return centre * 5 - 10
    if pt == 4:
        return 20 * (r == 6) + centre
    if pt == 5:
        return centre * 2
    return centre * 9 if end else 40 * (r == 0 and f in (1, 2, 6)) - centre * 9


PST = [
    [[int(COST[p] + square_bonus(p, s, end)) for s in range(64)] for p in range(7)]
    for end in (False, True)
]


def static(b):
    end = b.occupied.bit_count() <= 10 or (
        not b.queens and b.occupied.bit_count() <= 16
    )
    table = PST[end]

    def side(c):
        flip = 0 if c else 56
        score = 26 * ((b.bishops & b.occupied_co[c]).bit_count() >= 2)
        for s in chess.scan_forward(b.occupied_co[c]):
            score += table[b.piece_type_at(s)][s ^ flip]
        return score

    score = side(b.turn) - side(not b.turn)
    if end and abs(score) > 350:
        a, z = b.king(b.turn), b.king(not b.turn)
        loser = z if score > 0 else a
        edge = max(abs(3.5 - loser % 8), abs(3.5 - loser // 8))
        score += math.copysign(24 * edge - 12 * chess.square_distance(a, z), score)
    return score


def order(b, m):
    victim = b.piece_type_at(m.to_square) or int(b.is_en_passant(m))
    return (
        COST[m.promotion or 0] * 12
        + COST[victim] * 10
        - COST[b.piece_type_at(m.from_square)]
    )


class Expired(Exception):
    pass


class Search:
    def __init__(self, deadline, net=None):
        self.deadline = deadline
        self.net = net
        self.nodes = 0
        self.hints = {}
        self.cache = {}

    def leaf(self, b):
        v = static(b)
        if self.net is not None:
            x = encode(b)
            key = x.tobytes()
            if key not in self.cache:
                self.cache[key] = self.net(x)
            v += 175 * self.cache[key]
        return v

    def score(self, b, depth, alpha, beta, ply, qdepth):
        self.nodes += 1
        if self.nodes % 8 == 0 and time.perf_counter() >= self.deadline:
            raise Expired
        check = b.is_check()
        if b.is_insufficient_material():
            return 0
        if b.halfmove_clock >= 100 or (b.halfmove_clock >= 8 and b.is_repetition(3)):
            return -MATE + ply if b.is_checkmate() else 0
        key = (
            b.occupied_co[0],
            b.pawns,
            b.knights,
            b.bishops,
            b.rooks,
            b.queens,
            b.kings,
            b.turn,
            b.castling_rights,
            b.ep_square,
        )
        if depth <= 0 and not check:
            if not any(b.generate_legal_moves()):
                return 0
            best = self.leaf(b)
            if qdepth <= 0 or best >= beta:
                return best
            alpha = max(alpha, best)
            moves = list(b.generate_legal_captures())
            if b.pawns & (chess.BB_RANK_2 | chess.BB_RANK_7):
                moves.extend(
                    m
                    for m in b.generate_legal_moves(b.pawns, chess.BB_BACKRANKS)
                    if m.promotion and not b.is_capture(m)
                )
        else:
            moves = list(b.legal_moves)
            if not moves:
                return -MATE + ply if check else 0
            if depth <= 0 and qdepth < -1:
                return self.leaf(b)
            best = -2 * MATE
        pv = self.hints.get(key)
        moves.sort(key=lambda m: (m == pv, order(b, m)), reverse=True)
        for m in moves:
            b.push(m)
            try:
                v = -self.score(
                    b, depth - 1, -beta, -alpha, ply + 1, qdepth - int(depth <= 0)
                )
            finally:
                b.pop()
            if v > best:
                best = v
                if depth > 0:
                    self.hints[key] = m
            alpha = max(alpha, v)
            if alpha >= beta:
                break
        return best

    def root(self, b, ranking, bias, depth, qdepth, margin):
        complete = dict(ranking)
        reached = 0
        for d in range(1, depth + 1):
            turn = {}
            alpha = -2 * MATE
            try:
                for m in sorted(complete, key=complete.get, reverse=True):
                    if time.perf_counter() >= self.deadline:
                        raise Expired
                    b.push(m)
                    try:
                        add = (
                            bias[m]
                            if not b.is_repetition(3) and b.halfmove_clock < 100
                            else 0
                        )
                        score = -self.score(
                            b,
                            d - 1,
                            -2 * MATE,
                            add - alpha + margin,
                            1,
                            min(2, qdepth) if d == 1 else qdepth,
                        )
                        turn[m] = score + add if abs(score) < MATE / 2 else score
                    finally:
                        b.pop()
                    alpha = max(alpha, turn[m])
            except Expired:
                break
            complete = turn
            reached = d
            if alpha > MATE / 2:
                break
        return complete, reached


class Node:
    def __init__(self, prior=1.0):
        self.prior = prior
        self.n = 0
        self.total = 0.0
        self.children = {}

    def select(self):
        scale = 1.65 * math.sqrt(self.n + 1)
        return max(
            self.children.items(),
            key=lambda item: -item[1].total / max(1, item[1].n)
            + scale * item[1].prior / (1 + item[1].n),
        )


class Player:
    def __init__(self, key, folder):
        self.key = key
        self.net = load(Path(folder) / (key + ".pt"), key)
        self.fast = FastValue(self.net) if key == "value" else None

    def predict(self, b, moves):
        x = torch.from_numpy(encode(b)[None])
        f = torch.from_numpy(candidates(b, moves)[None])
        p, v = self.net(x, f)
        return p[0].softmax(0).tolist(), v.item() if v is not None else 0.0

    def tree(self, b, prior, simulations, deadline):
        root = Node()
        root.children = {m: Node(p) for m, p in prior.items()}
        for _ in range(simulations):
            if time.perf_counter() >= deadline:
                break
            node = root
            path = [root]
            try:
                while node.children:
                    m, node = node.select()
                    b.push(m)
                    path.append(node)
                result, _ = outcome(b)
                if result:
                    v = 0.0 if result == "1/2-1/2" else -1.0
                else:
                    moves = list(b.legal_moves)
                    p, value = self.predict(b, moves)
                    v = 0.60 * value + 0.40 * math.tanh(static(b) / 450)
                    node.children = {m: Node(prob) for m, prob in zip(moves, p)}
                for n in reversed(path):
                    n.n += 1
                    n.total += v
                    v = -v
            finally:
                for _ in path[1:]:
                    b.pop()
        return {m: c.n for m, c in root.children.items()}

    @torch.inference_mode()
    def choose(self, board, level=10, ms=200, seed=42):
        if level not in LEVELS or not 1 <= ms <= 10000:
            raise ValueError("Invalid level or time")
        if outcome(board)[0]:
            raise ValueError("Game over")
        start = time.perf_counter()
        k, temp, depth, sims, share = LEVELS[level]
        deadline = start + ms * share / 1000
        b = board.copy()
        moves = list(b.legal_moves)
        bias = dict.fromkeys(moves, 0.0)
        ranking = {}
        visits = {}
        if self.key != "value":
            p, _ = self.predict(b, moves)
            prior = dict(zip(moves, p))
            factor = {"resnet": 38, "transformer": 32, "az": 22}[self.key]
            for m, prob in prior.items():
                bias[m] = factor * max(-5.0, math.log(max(prob, 1e-10) / max(p)))
        # A fast fallback also protects forced mate even with a tiny time budget.
        children = []
        for m in moves:
            b.push(m)
            if self.key == "value":
                children.append(encode(b))
            result, _ = outcome(b)
            ranking[m] = (
                MATE
                if result and result != "1/2-1/2"
                else 0 if result else -static(b) + bias[m]
            )
            b.pop()
        if children:
            vals = self.net(torch.from_numpy(np.stack(children)))[1].tolist()
            for m, v in zip(moves, vals):
                if ranking[m] != MATE:
                    ranking[m] -= 175 * v
        if self.key == "az" and max(ranking.values()) < MATE:
            visits = self.tree(b, prior, sims, start + (deadline - start) * 0.38)
            for m, n in visits.items():
                bonus = 36 * math.log((n + 1) / (max(visits.values()) + 1))
                bias[m] += bonus
                ranking[m] += bonus
        if self.key == "transformer" and depth >= 1 and time.perf_counter() < deadline:
            # Re-rank promising moves using the opponent's value estimate.
            for m in sorted(ranking, key=ranking.get, reverse=True)[:8]:
                if time.perf_counter() > start + (deadline - start) * 0.20:
                    break
                b.push(m)
                if not outcome(b)[0]:
                    _, v = self.predict(b, list(b.legal_moves))
                    bias[m] -= 110 * v
                    ranking[m] -= 110 * v
                b.pop()
        search = Search(deadline, self.fast)
        reached = 0
        if max(ranking.values()) < MATE and depth:
            ranking, reached = search.root(
                b, ranking, bias, depth, 1 if level < 5 else 4, 4 * temp
            )
        ranked = sorted(ranking, key=ranking.get, reverse=True)[:k]
        move = ranked[0]
        if temp and ranking[move] < MATE / 2:
            probs = [math.exp((ranking[m] - ranking[move]) / temp) for m in ranked]
            move = random.Random(seed).choices(ranked, probs)[0]
        return dict(
            move=move,
            nodes=search.nodes,
            depth=reached,
            simulations=sum(visits.values()),
            ms=round((time.perf_counter() - start) * 1000, 2),
        )


def players(folder=ROOT / "weights"):
    torch.set_num_threads(1)
    return {k: Player(k, folder) for k in NAMES}
