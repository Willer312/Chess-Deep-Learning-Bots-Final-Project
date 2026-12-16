"""Canonical ranks, same files. Side to move always plays up the board."""

import chess
import numpy as np

PIECES = (0, 1, 3, 3, 5, 9, 12)
NFEATURES = 16


def encode(b):
    us = b.turn
    flip = 0 if us else 56
    x = np.zeros(70, dtype=np.uint8)
    for color, offset in ((us, 0), (not us, 6)):
        for s in chess.scan_forward(b.occupied_co[color]):
            x[s ^ flip] = b.piece_type_at(s) + offset
    x[64:] = [
        b.has_kingside_castling_rights(us),
        b.has_queenside_castling_rights(us),
        b.has_kingside_castling_rights(not us),
        b.has_queenside_castling_rights(not us),
        64 if b.ep_square is None else b.ep_square ^ flip,
        64 if not b.move_stack else b.peek().to_square ^ flip,
    ]
    return x


def cheapest(b, mask):
    if not mask:
        return 0
    if mask & b.pawns:
        return 1
    if mask & (b.knights | b.bishops):
        return 3
    if mask & b.rooks:
        return 5
    if mask & b.queens:
        return 9
    return 12


def candidates(b, moves):
    us = b.turn
    flip = 0 if us else 56
    last = b.peek().to_square if b.move_stack else -1
    rows = []
    sources = {}
    for m in moves:
        a, z = m.from_square, m.to_square
        if a not in sources:
            atk = b.attackers_mask(not us, a)
            sources[a] = (cheapest(b, atk), bool(b.attackers_mask(us, a)))
        piece = b.piece_type_at(a)
        victim = b.piece_type_at(z) or int(b.is_en_passant(m))
        occ = b.occupied ^ chess.BB_SQUARES[a]
        attacks = b.attackers_mask(not us, z, occ)
        defenders = b.attackers_mask(us, z, occ) & occ
        rows.append(
            (
                a ^ flip,
                z ^ flip,
                m.promotion or 0,
                piece,
                victim,
                PIECES[piece],
                PIECES[victim],
                *sources[a],
                cheapest(b, attacks),
                cheapest(b, defenders),
                attacks.bit_count(),
                defenders.bit_count(),
                b.gives_check(m),
                z == last,
                b.is_castling(m),
            )
        )
    return np.asarray(rows, dtype=np.uint8).reshape(-1, NFEATURES)
