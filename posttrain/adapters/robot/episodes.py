"""Portable on-disk interface shared by the Yuheng and Paidex environments."""

import hashlib
import json
import re
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from .codec import REP, VIEWS


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(4 << 20), b""):
            h.update(data)
    return h.hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(obj, stream, allow_nan=False, ensure_ascii=False, indent=2)
    Path(stream.name).replace(path)


def manifest(root):
    spec = json.loads((root / "episodes.json").read_bytes())
    if spec["views"] != list(VIEWS) or spec["representation"] != REP:
        raise ValueError("Camera or representation mismatch")
    rows = {}
    for r in spec["episodes"]:
        name = r["id"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or name in rows:
            raise ValueError(f"Invalid or duplicate id {name}")
        if r["kind"] not in ("demo", "auto", "correction") or type(r["success"]) is not bool:
            raise ValueError(f"{name}: expected kind and boolean success")
        if r["split"] != "train" or not r["task"].strip() or not r["instruction"].strip():
            raise ValueError(f"{name}: expected training split, task and instruction")
        if "intervals" in r and r["kind"] != "correction":
            raise ValueError("Expected kind=correction for intervals")
        rows[name] = r
    return rows


def images_at(images, t, size):
    return [
        Image.fromarray(frame).resize((size, size), Image.Resampling.BICUBIC) for frame in images[t]
    ]


class Episode:
    def __init__(self, root, row):
        self.row = row
        self.path = root / row["id"]
        self.paths = [self.path / n for n in ("state.npy", "action.npy", "im448.npy")]
        self.state, self.action, self.rgb = (
            np.load(p, mmap_mode="r", allow_pickle=False) for p in self.paths
        )
        length = len(self.state)
        # Rollout observations include the terminal state.
        self.packed = self.action.ndim == 3
        if self.packed and row["kind"] != "demo":
            raise ValueError("Expected kind=demo for windowed targets")
        shape = (length, 32, 58) if self.packed else (length - 1, 58)
        if (
            length < 2
            or self.state.shape != (length, 58)
            or self.action.shape != shape
            or self.state.dtype != np.float32
            or self.action.dtype != np.float32
            or self.rgb.shape != (length, 3, 448, 448, 3)
            or self.rgb.dtype != np.uint8
        ):
            raise ValueError(f"{row['id']}: bad shape, camera count, dtype or terminal observation")
        self.end = length - 1

    def demo_pairs(self):
        if self.packed:
            return self.state, self.action
        if self.end < 32:
            raise ValueError("Expected at least 32 demo steps")
        windows = np.lib.stride_tricks.sliding_window_view(self.action, 32, axis=0).swapaxes(1, 2)
        return self.state[: len(windows)], windows

    def target(self, start, stop):
        return self.action[start] if self.packed else self.action[start:stop]

    def identity(self):
        return {"row": self.row, "files": [sha(p) for p in self.paths]}


def references(row, rows, root):
    ref = rows[row["reference"]]
    if ref["kind"] != "demo" or not ref["success"] or ref["task"] != row["task"]:
        raise ValueError("Expected a successful same-task reference")
    demo = Episode(root, ref)
    if demo.packed:
        raise ValueError("Expected frame-aligned reference observations")
    keys = ref["keyframes"]
    if not 7 <= len(keys) <= 11:
        raise ValueError("Expected 7 to 11 reference keyframes")
    ticks, values = zip(*keys)
    if (
        ticks[0] != 0
        or ticks[-1] != demo.end
        or any(type(t) is not int for t in ticks)
        or not (np.diff(ticks) > 0).all()
        or values[0] != 0
        or values[-1] != 1
        or not (np.diff(values) > 0).all()
    ):
        raise ValueError(
            "Need increasing keyframes including actual start and successful final frame"
        )
    return demo, ticks, values
