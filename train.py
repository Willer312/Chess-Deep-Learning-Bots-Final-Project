"""Train each architecture independently. Validation selects weights, test is evaluated once."""

import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from models import Network, NAMES, load


class Data:
    def __init__(self, folder):
        self.meta = json.loads((folder / "data.json").read_text())
        arrays = {}
        for file in sorted(folder.glob("part*.npz")):
            with np.load(file) as d:
                for k in d.files:
                    arrays.setdefault(k, []).append(d[k])
        arrays = {k: np.concatenate(v) for k, v in arrays.items()}
        self.idx = [np.where(arrays["split"] == i)[0] for i in range(3)]
        groups = [set(arrays["game"][i]) for i in self.idx]
        assert (
            sum(map(len, groups))
            == len(set.union(*groups))
            == self.meta["unique_games"]
        )
        assert list(map(len, self.idx)) == self.meta["positions"] and all(
            map(len, groups)
        )
        self.length = arrays["length"].astype("int64")
        self.start = self.length.cumsum() - self.length
        self.x, self.moves, self.y, self.v = [
            arrays[k] for k in ("x", "moves", "target", "value")
        ]
        assert (self.y < self.length).all()

    def batches(self, part, size, rng, device, value_only):
        order = self.idx[part].copy()
        if part == 0:
            rng.shuffle(order)
        if not value_only:
            # Group similar move counts locally, keeping the game order randomized.
            for i in range(0, len(order), size * 24):
                block = order[i : i + size * 24]
                block[:] = block[np.argsort(self.length[block])]
        chunks = [order[i : i + size] for i in range(0, len(order), size)]
        if part == 0:
            rng.shuffle(chunks)

        def send(x):
            return torch.from_numpy(x).to(device)

        for ix in chunks:
            moves = None
            if not value_only:
                length = self.length[ix, None]
                j = np.arange(length.max())
                moves = self.moves[self.start[ix, None] + np.minimum(j, length - 1)]
                moves[j >= length] = 0
                moves = send(moves)
            yield send(self.x[ix]), moves, send(self.y[ix]).long(), send(
                self.v[ix]
            ).float()


def epoch(net, batches, optimizer=None, schedule=None):
    training = optimizer is not None
    net.train(training)
    n = top = top3 = correct = decisive = 0
    loss_sum = squared = 0.0
    with torch.set_grad_enabled(training):
        for x, m, y, v in batches:
            p, z = net(x, m)
            loss = 0.0
            if p is not None:
                loss = F.cross_entropy(p, y)
                if not training:
                    hit = p.topk(min(3, p.shape[1]), 1).indices.eq(y[:, None])
                    top += hit[:, 0].sum().item()
                    top3 += hit.sum().item()
            if z is not None:
                mse = F.mse_loss(z, v)
                loss = loss + mse * (1.0 if p is None else 0.5)
                if not training:
                    squared += mse.item() * len(x)
                    correct += ((z > 0) == (v > 0)).logical_and(v != 0).sum().item()
                    decisive += (v != 0).sum().item()
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
                schedule.step()
            loss_sum += loss.detach() * len(x)
            n += len(x)
    out = dict(loss=round(loss_sum.item() / n, 6), n=n)
    if p is not None and not training:
        out.update(top1=top / n, top3=top3 / n)
    if z is not None and not training:
        out.update(mse=squared / n, sign=correct / max(1, decisive), decisive=decisive)
    return out


def train(a, d, kind):
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    net = Network(kind, a.width, a.blocks).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.02)
    steps = math.ceil(len(d.idx[0]) / a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, a.lr, total_steps=steps * a.epochs, pct_start=0.12
    )

    def batches(i):
        return d.batches(i, a.batch, rng, a.device, kind == "value")

    report = dict(
        data=d.meta,
        settings=vars(a),
        config=net.config,
        parameters=sum(p.numel() for p in net.parameters()),
        epochs=[],
    )
    best = float("inf")
    path = Path(a.out) / f"{kind}.pt"
    print(kind, net.config, report["parameters"], flush=True)
    for e in range(1, a.epochs + 1):
        t = time.monotonic()
        tr = epoch(net, batches(0), opt, sched)
        val = epoch(net, batches(1))
        row = dict(epoch=e, train=tr, val=val, seconds=round(time.monotonic() - t, 2))
        report["epochs"].append(row)
        print(kind, row, flush=True)
        if val["loss"] < best:
            best = val["loss"]
            report["selected"] = e
            tmp = path.with_suffix(".tmp")
            torch.save(
                dict(version=1, config=net.config, state=net.state_dict(), epoch=e), tmp
            )
            tmp.replace(path)
        elif e - report["selected"] >= a.patience:
            break
    report["test"] = epoch(load(path, kind, a.device), batches(2))
    print(kind, "test", report["test"], flush=True)
    path.with_suffix(".json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="weights")
    p.add_argument("--models", nargs="+", choices=list(NAMES), default=list(NAMES))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--overwrite", action="store_true")
    for k, v in dict(
        epochs=6, patience=3, batch=256, width=24, blocks=2, threads=4, seed=42
    ).items():
        p.add_argument("--" + k, type=int, default=v)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    Path(a.out).mkdir(exist_ok=True, parents=True)
    if not a.overwrite and any((Path(a.out) / f"{k}.pt").exists() for k in a.models):
        p.error("Choose a fresh --out directory or explicitly pass --overwrite")
    d = Data(Path(a.data))
    for model in a.models:
        train(a, d, model)
