"""Grouped, episode-safe reads of the original LeRobot v3 shards."""

import hashlib
import json
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .codec import WIDTH, Norm, dual


def black_image():
    return Image.new("RGB", (256, 256))


def cameras(task, randomized=False):
    both = dual(task)
    if task == "cabinet_retrieval":
        return ["ego", None, None]
    keys = ["ego", "wrist_left" if both else None, "wrist_right"]
    return ["randomized_" + k if randomized and k else k for k in keys]


class Frames:
    def __init__(self, cfg):
        d = cfg["data"]
        self.root = Path(d["data_root"])
        self.v = d["version"]
        self.mode = d["rgb_source"]
        self.seed = cfg["training"]["sampler_seed"]
        base = Path(cfg["manifest_dir"])
        self.base = base
        self.ready = json.loads((base / "ready.json").read_text())
        if (
            self.ready.get("layout") != d["representation"]
            or self.ready.get("rgb_source") != self.mode
            or self.ready.get("task") != d.get("task")
            or self.ready["groups"] != d["groups"]
            or self.ready["version"] != self.v
        ):
            raise ValueError("Wrong manifest or split")
        for f, h in self.ready["hashes"].items():
            if hashlib.sha256((base / f).read_bytes()).hexdigest() != h:
                raise ValueError(f)
        self.rows = [json.loads(s) for s in (base / "train.jsonl").read_text().splitlines()]
        self.ends = np.cumsum([r["frames"] for r in self.rows])
        self.norm = Norm(json.loads((base / "normalization.json").read_text()))
        self.arr = {}

    def numeric(self, source="standard"):
        if source not in ("standard", "randomized"):
            raise ValueError(source)
        if source not in self.arr:
            name = "frames.npy" if source == "standard" else "randomized.npy"
            self.arr[source] = np.load(self.base / name, mmap_mode="r", allow_pickle=False)
            if self.arr[source].shape != (len(self), 2, WIDTH):
                raise ValueError("Wrong numeric cache shape")
        return self.arr[source]

    def __len__(self):
        return int(self.ends[-1])

    def locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self.rows[bisect_right(self.ends, index)]

    def randomized(self, i, epoch):
        if self.mode != "both":
            return self.mode == "randomized"
        # Pair the two renders without duplicating rows or splitting views.
        return bool(
            (
                int.from_bytes(
                    hashlib.blake2s(f"{self.seed}/{i}".encode(), digest_size=4).digest(), "little"
                )
                + epoch
            )
            % 2
        )

    def sample(self, i, r, images, source):
        a = self.numeric(source)
        anchor = a[i, 0]
        j = np.arange(32) + i
        end = r["offset"] + r["frames"]
        both = r["bimanual"]
        valid = (j < end)[:, None] & self.norm.mask(both)[None, :]
        action = self.norm.action(anchor, a[np.minimum(j, end - 1), 1], valid)
        return {
            "window_index": i,
            "rgb_source": source,
            "task": r["task"],
            "episode": r["episode"],
            "frame_index": i - r["offset"],
            "state": torch.from_numpy(self.norm.state(anchor, both)),
            "action": torch.from_numpy(action),
            "action_mask": torch.from_numpy(valid),
            "instruction": r["prompt"],
            "subtask": "",
            "images": images,
        }

    def __getitem__(self, index):
        return self.__getitems__([index])[0]

    def __getitems__(self, indices):
        from ..handson.handson_ae.grouped_windows import read_targets

        requests = defaultdict(list)
        items = []
        images = [[None] * 3 for _ in indices]
        for slot, idx in enumerate(indices):
            epoch, i = idx if isinstance(idx, tuple) else (0, int(idx))
            r = self.locate(i)
            randomized = r["task"] != "cabinet_retrieval" and self.randomized(i, epoch)
            items.append((i, r, "randomized" if randomized else "standard"))
            for view, key in enumerate(cameras(r["task"], randomized)):
                if key is None:
                    images[slot][view] = black_image()
                    continue
                file, base = r["streams"][key]
                requests[file].append((base + i - r["offset"], slot, view))
        stats = {"opens": 0, "seeks": 0, "decoded": 0}
        for file, wants in requests.items():
            decoded = read_targets(self.root / file, {idx for idx, _, _ in wants}, stats)
            for idx, s, v in wants:
                images[s][v] = decoded[idx]
        return [self.sample(i, r, images[k], source) for k, (i, r, source) in enumerate(items)]
