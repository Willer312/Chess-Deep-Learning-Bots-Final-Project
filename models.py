"""All scores are from the player to move. Policies score the supplied legal actions."""

import torch
from torch import nn

NAMES = {
    "resnet": "Policy ResNet",
    "value": "Value MLP + αβ",
    "transformer": "Chess Transformer",
    "az": "AlphaZero-style MCTS",
}


class Residual(nn.Module):
    def __init__(self, c, gated):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(),
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.gate = (
            nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1), nn.Sigmoid())
            if gated
            else None
        )

    def forward(self, x):
        h = self.conv(x)
        if self.gate is not None:
            h = h * self.gate(h)
        return (x + h).relu()


class Network(nn.Module):
    def __init__(self, kind, width=24, blocks=2):
        super().__init__()
        if kind not in NAMES or width % 4:
            raise ValueError("Check kind and width (multiple of four)")
        self.kind = kind
        self.config = dict(kind=kind, width=width, blocks=blocks)
        self.register_buffer("pieces", torch.eye(13)[:, 1:])
        self.register_buffer("squares", torch.eye(65)[:, :64])
        self.register_buffer("cost", torch.tensor([1.0, 3.2, 3.3, 5.0, 9.0, 0.0]))
        self.register_buffer(
            "scale",
            torch.tensor(
                [
                    7.0,
                    7.0,
                    5.0,
                    6.0,
                    5.0,
                    9.0,
                    9.0,
                    9.0,
                    1.0,
                    9.0,
                    9.0,
                    3.0,
                    3.0,
                    1.0,
                    1.0,
                    1.0,
                ]
            ),
        )
        c = width
        if kind == "value":
            self.eval_net = nn.Sequential(
                nn.Linear(912, c * 4),
                nn.ReLU(),
                nn.Dropout(0.35),
                nn.Linear(c * 4, c * 2),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(c * 2, 1),
            )
            self.material = nn.Linear(1, 1, bias=False)
            nn.init.constant_(self.material.weight, 0.22)
            return
        self.square = nn.Embedding(64, 6)
        self.actor = nn.Embedding(7, 4)
        self.victim = nn.Embedding(7, 4)
        # A move token contains locations, piece identities and tactical features.
        if kind == "transformer":
            self.context = nn.Sequential(nn.Linear(912, c), nn.ReLU(), nn.Dropout(0.15))
            self.project = nn.Linear(36 + c, c)
            layer = nn.TransformerEncoderLayer(
                c, 4, 2 * c, 0.08, "gelu", batch_first=True
            )
            self.attention = nn.TransformerEncoder(
                layer, blocks, enable_nested_tensor=False
            )
            self.policy = nn.Linear(c, 1)
            self.value = nn.Linear(c, 1)
        else:
            self.body = nn.Sequential(
                nn.Conv2d(18, c, 3, padding=1, bias=False),
                nn.BatchNorm2d(c),
                nn.ReLU(),
                *[Residual(c, kind == "az") for _ in range(blocks)],
            )
            self.policy = nn.Sequential(
                nn.Linear(36 + c * 2, c * 2), nn.ReLU(), nn.Linear(c * 2, 1)
            )
            if kind == "az":
                self.value = nn.Sequential(
                    nn.Linear(c + 12, c), nn.ReLU(), nn.Linear(c, 1)
                )

    def forward(self, x, moves=None):
        x = x.long()
        p = self.pieces[x[:, :64]]
        markers = self.squares[x[:, 68:70]]
        rights = x[:, 64:68].float()
        counts = p.sum(1)
        diff = counts[:, :6] - counts[:, 6:]
        mat = (diff * self.cost).sum(-1, keepdim=True)
        if self.kind in ("transformer", "value"):
            flat = torch.cat((p.flatten(1), markers.flatten(1), rights, counts), 1)
        if self.kind == "value":
            out = self.eval_net(flat) + self.material(mat)
            return None, out.squeeze(-1).tanh()
        a, z, _, actor, victim = moves[:, :, :5].long().unbind(-1)
        pad = actor == 0
        f = moves.float() / self.scale
        f = torch.cat(
            (
                (a % 8).unsqueeze(-1) / 7,
                (z % 8).unsqueeze(-1) / 7,
                f[:, :, 2:],
                self.square(a),
                self.square(z),
                self.actor(actor),
                self.victim(victim),
            ),
            2,
        )
        v = None
        if self.kind == "transformer":
            global_state = self.context(flat).unsqueeze(1).expand(-1, a.size(1), -1)
            tokens = self.project(torch.cat((f, global_state), 2))
            h = self.attention(tokens, src_key_padding_mask=pad)
            logits = self.policy(h)
            pool = h.masked_fill(pad.unsqueeze(-1), 0.0).sum(1) / (~pad).sum(
                1, keepdim=True
            )
            v = (self.value(pool) + 0.22 * mat).squeeze(-1).tanh()
        else:
            planes = torch.cat(
                (p.transpose(1, 2), rights.unsqueeze(-1).expand(-1, -1, 64), markers), 1
            )
            h = self.body(planes.reshape(-1, 18, 8, 8)).flatten(2).transpose(1, 2)

            def at(s):
                return h.gather(1, s.unsqueeze(-1).expand(-1, -1, h.size(2)))

            logits = self.policy(torch.cat((at(a), at(z), f), 2))
            if self.kind == "az":
                v = (
                    (self.value(torch.cat((h.mean(1), counts), 1)) + 0.22 * mat)
                    .squeeze(-1)
                    .tanh()
                )
        return logits.squeeze(-1).masked_fill(pad, -1e5), v


def load(path, kind, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["config"]["kind"] != kind or ck["version"] != 1:
        raise ValueError(f"Incompatible checkpoint: {path}")
    net = Network(**ck["config"])
    net.load_state_dict(ck["state"], strict=True)
    return net.eval().to(device)
