"""Fold the one-hot MLP input into piece/square lookups for single-position CPU search."""

import math
import numpy as np


class FastValue:
    def __init__(self, net):
        w = {k: t.detach().cpu().numpy() for k, t in net.state_dict().items()}
        first = w["eval_net.0.weight"].T
        # Each occupied square activates a location and the matching piece count.
        self.pieces = np.zeros((64, 13, first.shape[1]), np.float32)
        self.pieces[:, 1:, :] = first[:768].reshape(64, 12, -1) + first[900:]
        self.row = np.arange(64)
        self.ep = np.vstack([first[768:832], np.zeros_like(first[:1])])
        self.last = np.vstack([first[832:896], np.zeros_like(first[:1])])
        self.castle = first[896:900].copy()
        self.b1 = w["eval_net.0.bias"]
        self.w2, self.b2 = w["eval_net.3.weight"], w["eval_net.3.bias"]
        self.w3, self.b3 = w["eval_net.6.weight"][0], w["eval_net.6.bias"][0]
        self.material = (
            np.concatenate([[0], w["cost"], -w["cost"]]) * w["material.weight"].item()
        )

    def __call__(self, x):
        squares = x[:64]
        h = self.pieces[self.row, squares].sum(axis=0) + self.b1
        h += self.ep[x[68]] + self.last[x[69]] + x[64:68] @ self.castle
        hidden = np.maximum(self.w2 @ np.maximum(h, 0) + self.b2, 0)
        return math.tanh(self.w3 @ hidden + self.b3 + self.material[squares].sum())
