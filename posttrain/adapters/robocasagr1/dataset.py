"""One ego image per observation, episode-local decoding at 20 Hz."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .geometry import (
    ACTIVE,
    LAYOUT,
    WRIST,
    camera_from_waist,
    delta,
    in_camera,
    restore,
)
from .prepare import WRIST_CLIP, load, sha


def resize(im):
    if not isinstance(im, Image.Image):
        x = np.asarray(im)
        if x.ndim != 3 or x.shape[2] != 3 or x.dtype != np.uint8:
            raise ValueError("Expected uint8 HWC RGB")
        im = Image.fromarray(x)
    if im.size not in ((256, 256), (448, 448)):
        raise ValueError("Supply official bg_crop_pad ego RGB, not raw camera")
    return im.convert("RGB").resize((448, 448), Image.Resampling.BICUBIC)


def instruction(text):
    text = text.strip()
    if text.startswith("unlocked_waist:"):
        text = text.split(":", 1)[1].strip()
    if not text:
        raise ValueError("Empty instruction")
    return "unlocked_waist: " + text


class Stats:
    def __init__(self, stats, preview=False):
        if stats["layout"] != LAYOUT or stats["preview"] != preview or stats["fit_split"] != "train":
            raise ValueError("Wrong calibration, layout or split")
        self.so, self.ss, self.ao, self.asc = [
            np.array(stats[k], dtype="f")
            for k in ("state_offset", "state_scale", "action_offset", "action_scale")
        ]
        self.wrist_clip = float(stats["wrist_stepwise"]["clip"])
        if self.wrist_clip != WRIST_CLIP:
            raise ValueError("Expected GR1 clip5 normalization metadata")
        self.ws = np.array(stats["wrist_stepwise"]["scale"], dtype="f").reshape(32, 18)
        for a in (self.so, self.ss, self.ao, self.asc, self.ws):
            if not np.isfinite(a).all():
                raise ValueError("Nonfinite stats")
        assert min(x.min() for x in (self.ss, self.asc, self.ws)) > 0

    def state(self, s):
        return np.where(ACTIVE, (s - self.so) / self.ss, 0.0).astype("f")

    def action(self, a, s, valid, clip=True):
        x = (a - self.ao) / self.asc
        d = delta(a, s)[..., WRIST] / self.ws
        x[..., WRIST] = np.clip(d, -self.wrist_clip, self.wrist_clip) if clip else d
        return np.where(valid & ACTIVE, x, 0.0).astype("f")

    def absolute(self, x, s):
        y = x * self.asc + self.ao
        y[..., WRIST] = x[..., WRIST] * self.ws
        return restore(np.where(ACTIVE, y, 0.0), s)


def decode_frames(path, ids):
    import av

    with av.open(str(path)) as c:
        st = c.streams.video[0]
        st.codec_context.thread_count = 1
        if float(st.average_rate) != 20 or (st.width, st.height) != (256, 256):
            raise ValueError(path)
        first = st.start_time or 0
        out = {}
        if min(ids) > 0:
            c.seek(
                first + int(min(ids) / (20 * float(st.time_base))),
                stream=st,
                backward=True,
                any_frame=False,
            )
        for f in c.decode(st):
            idx = round((f.pts - first) * st.time_base * 20)
            if idx in ids:
                out[idx] = resize(f.to_image())
            if len(out) == len(ids) or idx >= max(ids):
                break
        if out.keys() != ids:
            raise ValueError((path, ids - out.keys()))
        return out


class Frames:
    def __init__(self, cfg):
        self.root = Path(cfg["data"]["data_root"])
        base = Path(cfg["manifest_dir"])
        self.ready = load(base / "ready.json")
        preview = cfg.get("cpu_preview", False)
        if (
            self.ready["preview"] != preview
            or self.ready["layout"] != LAYOUT
            or self.ready["status"] != "ready"
        ):
            raise ValueError("Incompatible manifest")
        if not preview and (self.ready["windows"], self.ready["episodes"]) != (5820277, 24000):
            raise ValueError("Incomplete split")
        for f, h in self.ready["hashes"].items():
            if sha(base / f) != h:
                raise ValueError(f)
        self.rows = [json.loads(line) for line in (base / "train.jsonl").read_text().splitlines()]
        self.ends = np.cumsum([r["frames"] for r in self.rows])
        self.norm = Stats(load(base / "normalization.json"), preview)
        self.arr = np.load(base / "frames.npy", mmap_mode="r", allow_pickle=False)
        assert self.arr.shape == (len(self), 2, 58) and len(self) == self.ready["windows"]

        self.waist = np.load(base / "observed_waist.npy", mmap_mode="r", allow_pickle=False)
        assert self.waist.shape == (len(self), 3)

    def __len__(self):
        return int(self.ends[-1])

    def locate(self, i):
        if not 0 <= i < len(self):
            raise IndexError(i)
        return self.rows[np.searchsorted(self.ends, i, side="right")]

    def sample(self, i, r, img):
        s = self.arr[i, 0]
        T = camera_from_waist(self.waist[i])
        end = r["offset"] + r["frames"]
        ix = i + np.arange(32)
        a = in_camera(self.arr[np.minimum(ix, end - 1), 1], T)
        valid = (ix < end)[:, None] & ACTIVE[None, :]
        return dict(
            window_index=i,
            task=r["task"],
            frame_index=i - r["offset"],
            images=[img],
            instruction=instruction(r["prompt"]),
            subtask="",
            state=torch.from_numpy(self.norm.state(s)),
            action=torch.from_numpy(self.norm.action(a, s, valid)),
            action_mask=torch.from_numpy(valid),
        )

    def __getitem__(self, i):
        return self.__getitems__([i])[0]

    def __getitems__(self, indices):
        wants = defaultdict(list)
        result = [None] * len(indices)
        for k, i in enumerate(indices):
            i = int(i)
            r = self.locate(i)
            wants[r["video"]].append((k, i, r))
        for video, items in wants.items():
            images = decode_frames(self.root / video, {i - r["offset"] for k, i, r in items})
            for k, i, r in items:
                result[k] = self.sample(i, r, images[i - r["offset"]])
        return result
