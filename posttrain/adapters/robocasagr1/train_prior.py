"""Fit the CPU joint prior from the same training cache and export a combined checkpoint."""

import argparse
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from ...config import load_config
from .geometry import ARM_WAIST, WRIST, encode
from .prior import PREFIX, features, make


def fit(root, epochs=24, train_size=524288, validation_size=32768):
    rows = [json.loads(line) for line in (root / "train.jsonl").read_text().splitlines()]
    joints = np.load(root / "joints.npy", mmap_mode="r")
    x = np.load(root / "frames.npy", mmap_mode="r")
    torch.manual_seed(1997)
    rng = np.random.default_rng(1997)

    def encode_at_start(q):
        native = np.zeros((len(q), 29))
        native[:, ARM_WAIST] = q
        return encode(native, np.eye(4))[:, WRIST]

    # Split by complete native arm and waist trajectories, not per frame.
    train = []
    heldout = []
    for i, r in enumerate(rows):
        b = r["offset"]
        n = r["frames"]
        key = hashlib.sha256(joints[b : b + n].tobytes()).digest()
        (heldout if int.from_bytes(key[:4], "big") % 20 == 0 else train).append(i)
    if not train or not heldout:
        raise ValueError("Need both training and validation trajectories")
    print("train and heldout episode counts", len(train), len(heldout), time.ctime())

    def choose(ix, size):
        idx = rng.choice(ix, size=size)
        b = np.array([rows[i]["offset"] for i in idx])
        n = np.array([rows[i]["frames"] for i in idx])
        k = rng.integers(1, np.minimum(32, n) + 1)
        s = b + rng.integers(0, n - k + 1)
        a = s + k - 1
        q = joints[s, 0]
        t = joints[a, 1]
        w = x[a, 1][:, WRIST]
        return q, t, w, k

    def dataset(ix, size):
        q, t, w, k = choose(ix, size)
        start = encode_at_start(q)
        f = features(q, start, w, k)
        return torch.from_numpy(f), torch.from_numpy(t - q), torch.from_numpy(k)

    def collect(ix, n):
        parts = [dataset(ix, min(n - b, 8192)) for b in range(0, n, 8192)]
        return [torch.cat(x) for x in zip(*parts)]

    vx, vy, kt = collect(heldout, validation_size)
    tx, ty, _ = collect(train, train_size)
    mu = tx.mean(0)
    sigma = tx.std(0).clamp_min(0.015)
    scale = ty.std(0).clamp_min(0.03)
    vx = (vx - mu) / sigma
    model = make()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.001)
    best = 1e9

    def mae(y):
        return np.round(
            [
                float(y.abs().mean()),
                float(y[:, :14].abs().mean()),
                float(y[:, 14:].abs().mean()),
                float(y[kt == 24, 14:].abs().mean()),
            ],
            6,
        )

    print("hold baseline MAE (all,arms,waist,waist24)", mae(vy), time.ctime())
    for epoch in range(epochs):
        if epoch and epoch % 3 == 0:
            tx, ty, _ = collect(train, len(tx))
        for g in opt.param_groups:
            g["lr"] = 0.0015 * (0.05 + 0.95 * 0.5 * (1 + np.cos(epoch / epochs * np.pi)))
        for ix in torch.randperm(len(tx)).split(2048):
            batch = (tx[ix] - mu) / sigma
            err = model(batch) - ty[ix] / scale
            loss = torch.nn.functional.smooth_l1_loss(err, torch.zeros_like(err), beta=0.12)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            v = model(vx) * scale - vy
            metrics = mae(v)
            print(epoch, time.ctime(), loss.item(), metrics)
            if metrics[0] < best:
                best = metrics[0]
                saved = {k: v.clone() for k, v in model.state_dict().items()}
    return dict(saved, mu=mu, sigma=sigma, scale=scale)


def package(source, dest, prior):
    if dest.exists():
        raise FileExistsError(dest)
    state = load_file(str(source / "model.safetensors"))
    if any(key.startswith(PREFIX) for key in state):
        raise ValueError("Expected VLA weights without a prior")
    state.update({PREFIX + k: v for k, v in prior.items()})
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / "combined"
        path.mkdir()
        save_file(state, str(path / "model.safetensors"))
        shutil.copyfile(source / "normalization.json", path / "normalization.json")
        path.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/robocasa-gr1.yaml")
    args = parser.parse_args()
    torch.set_num_threads(4)
    cfg = load_config(args.config)
    root = Path(cfg["manifest_dir"])
    source = Path(cfg["output"])
    dest = source / "combined"
    if dest.exists():
        parser.error(f"{dest} already exists")
    if (source / "normalization.json").read_bytes() != (root / "normalization.json").read_bytes():
        parser.error("The VLA and prior must share the training cache")
    package(source, dest, fit(root))
    print("Saved", dest)


if __name__ == "__main__":
    main()
