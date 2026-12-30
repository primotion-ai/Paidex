"""Construct immutable caches. The 24-episode CPU check and the complete split never share stats."""

import fcntl
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from .geometry import (
    ACTIVE,
    ARM_WAIST,
    JOINT,
    LAYOUT,
    WRIST,
    camera_from_waist,
    compact,
    delta,
    encode,
    in_camera,
)

WRIST_CLIP = 5.0


def load(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, x):
    p.write_text(json.dumps(x, indent=2, allow_nan=False))


def ledger(cfg, preview):
    root = Path(cfg["data"]["data_root"])
    paths = sorted(root.glob("gr1_unified.*/meta/info.json"))
    if len(paths) != 24:
        raise RuntimeError(f"Need 24 tasks, got {len(paths)}")
    rows = []
    start = 0
    for f in paths:
        info = load(f)
        d = f.parent.parent
        t = d.name.split(".", 1)[1]
        assert (
            info["total_episodes"] == 1000
            and info["fps"] == 20
            and info["features"]["action"]["shape"] == [44]
        )
        assert info["features"]["observation.images.ego_view"]["shape"] == [256, 256, 3]
        keys = load(f.parent / "modality.json")
        for k in ("action", "state"):
            assert [
                (keys[k][name]["start"], keys[k][name]["end"])
                for name in ("left_arm", "left_hand", "right_arm", "right_hand", "waist")
            ] == [(0, 7), (7, 13), (22, 29), (29, 35), (41, 44)]
        episodes = sorted(
            [json.loads(s) for s in (f.parent / "episodes.jsonl").read_text().splitlines()],
            key=lambda r: r["episode_index"],
        )
        assert [r["episode_index"] for r in episodes] == list(range(1000))
        assert sum(r["length"] for r in episodes) == info["total_frames"]
        for ep in episodes[:1] if preview else episodes:
            i = ep["episode_index"]
            n = ep["length"]
            fields = {
                "episode_chunk": i // info["chunks_size"],
                "episode_index": i,
                "video_key": "observation.images.ego_view",
            }
            path = d / info["data_path"].format(**fields)
            video = d / info["video_path"].format(**fields)
            for p in (path, video):
                if not p.is_file() or not p.stat().st_size:
                    raise FileNotFoundError(p)
            prompt = ep["remarks"].strip()
            if not prompt:
                raise ValueError((t, i))
            rows.append(
                dict(
                    task=t,
                    episode=i,
                    offset=start,
                    frames=n,
                    prompt="unlocked_waist: " + prompt,
                    parquet=str(path.relative_to(root)),
                    video=str(video.relative_to(root)),
                )
            )
            start += n
    if not preview and (len(rows) != 24000 or start != 5820277):
        raise ValueError("Wrong GR-1 split")
    return rows, start


def raw(path, n):
    import pyarrow.parquet as pq

    t = pq.ParquetFile(path, pre_buffer=False).read(
        columns=["observation.state", "action", "timestamp", "index", "episode_index"], use_threads=False
    )
    if (
        len(t) != n
        or not np.all(np.diff(t["index"].to_numpy()) == 1)
        or not np.allclose(t["timestamp"].to_numpy(), np.arange(n) / 20, atol=0.002)
    ):
        raise ValueError(path)
    if not np.all(t["episode_index"].to_numpy() == int(path.stem.split("_")[-1])):
        raise ValueError(path)
    x = np.stack([np.stack(t[k].to_pylist()) for k in ("observation.state", "action")], axis=1)
    if x.shape != (n, 2, 44) or not np.isfinite(x).all():
        raise ValueError(path)
    return x


def fit(arr, rows, preview, waist):
    N = len(arr)
    ends = np.repeat([r["offset"] + r["frames"] for r in rows], [r["frames"] for r in rows])
    st = dict(layout=LAYOUT, preview=preview, episodes=len(rows), fit_split="train", fit_frames=N)
    for j, name in enumerate(("state", "action")):
        lo = np.full(58, -1.0)
        hi = np.ones(58)
        for k in np.flatnonzero(ACTIVE) if j == 0 else JOINT:
            lo[k], hi[k] = np.quantile(arr[:, j, k], [0.01, 0.99])
        scale = (hi - lo) / 2
        offset = (hi + lo) / 2
        # A nearly constant command must not turn a rare release into a huge error.
        for k in np.flatnonzero(ACTIVE):
            if scale[k] < 1.0e-4:
                scale[k] = max(float(np.max(np.abs(arr[:, j, k] - offset[k]))), 1.0e-3)
        for k, x in dict(offset=offset, scale=scale, q01=lo, q99=hi).items():
            st[name + "_" + k] = x.tolist()
    ids = np.sort(np.random.default_rng(42).choice(N, min(240000, N), replace=False))
    w = np.empty((len(ids), 32, 2, 4), np.float32)
    for i in range(0, len(ids), 1024):
        a = ids[i : i + 1024]
        ix = a[:, None] + np.arange(32)
        stop = ends[a, None]
        b = arr[a, 0]
        T = camera_from_waist(waist[a])[:, None]
        target = in_camera(arr[np.minimum(ix, stop - 1), 1], T)
        diff = delta(target, b)[..., WRIST].reshape(len(a), 32, 2, 9)
        z = np.concatenate([abs(diff[..., :3]), abs(diff[..., 3:]).max(-1, keepdims=True)], axis=-1)
        w[i : i + len(a)] = np.where((ix < stop)[..., None, None], z, np.nan)
    q = np.maximum(np.nanquantile(w, 0.99, axis=0), 0.001)
    st["wrist_stepwise"] = dict(
        sample_windows=len(ids),
        seed=42,
        clip=WRIST_CLIP,
        scale=np.concatenate([q[..., :3], np.repeat(q[..., 3:], 6, -1)], -1).tolist(),
    )
    return st


def build(cfg, out, preview):
    rows, n = ledger(cfg, preview)
    if os.statvfs(out).f_bavail * os.statvfs(out).f_frsize < n * (2 * 58 + 3 + 2 * 17) * 4:
        raise RuntimeError("Insufficient space for GR-1 cache")
    arr = np.lib.format.open_memmap(out / "frames.npy", mode="w+", dtype="f", shape=(n, 2, 58))
    joints = np.lib.format.open_memmap(out / "joints.npy", mode="w+", dtype="f", shape=(n, 2, 17))
    waist = np.lib.format.open_memmap(out / "observed_waist.npy", mode="w+", dtype="f", shape=(n, 3))
    root = Path(cfg["data"]["data_root"])
    for i in range(0, len(rows), 48):
        block = rows[i : i + 48]
        x = np.concatenate([raw(root / r["parquet"], r["frames"]) for r in block])
        start = block[0]["offset"]
        sl = slice(start, start + len(x))
        # State is in its own optical frame; every action is cached in base coordinates.
        # The loader re-expresses all targets in the observation optical frame.
        joints[sl] = compact(x)[..., ARM_WAIST]
        waist[sl] = x[:, 0, 41:44]
        arr[sl, 0] = encode(x[:, 0], camera_from_waist(x[:, 0, 41:44]))
        arr[sl, 1] = encode(x[:, 1], np.eye(4))
        if i % 480 == 0:
            print("episodes", i + len(block), "/", len(rows), flush=True)
    joints.flush()
    waist.flush()
    arr.flush()
    if not np.isfinite(arr).all():
        raise ValueError("invalid poses")
    (out / "train.jsonl").write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))
    write(out / "normalization.json", fit(arr, rows, preview, waist))
    meta = dict(
        status="ready",
        layout=LAYOUT,
        preview=preview,
        windows=n,
        episodes=len(rows),
        fps=20,
        tasks=dict(Counter(x["task"] for x in rows)),
        hashes={k: sha(out / k) for k in ("train.jsonl", "normalization.json")},
    )
    write(out / "ready.json", meta)
    return meta


def prepare(cfg, preview=False):
    target = Path(cfg["manifest_dir"])
    if preview != (target.name == "preview_24"):
        raise ValueError("Split mismatch")
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(str(target) + ".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            r = load(target / "ready.json")
            if (
                r["layout"] != LAYOUT
                or r["preview"] != preview
                or not (target / "joints.npy").is_file()
                or any(sha(target / k) != h for k, h in r["hashes"].items())
            ):
                raise ValueError("Invalid existing cache")
        else:
            with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                stage = Path(tmp) / "data"
                stage.mkdir()
                r = build(cfg, stage, preview)
                stage.rename(target)
    print("READY", target, r["episodes"], r["windows"], flush=True)
