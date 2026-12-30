import json
from pathlib import Path

import numpy as np

from ..checkpoint_stats import statistics_path
from ..handson.bridge import RankBatches, inputs
from .codec import Norm, decode, dual, encode
from .dataset import Frames, black_image
from .prepare import prepare

__all__ = ["batches", "build", "inputs", "load", "plan", "prepare", "save_assets"]


def collator(cfg):
    from ...data.processor import build_processor
    from ..handson.handson_ae.vision import HandsOnCollator

    return HandsOnCollator(build_processor(cfg["model"]), cfg["model"]["phoenix"])


class EpochBatches(RankBatches):
    def __iter__(self):
        for step, group in enumerate(super().__iter__()):
            start = (step * self.world + self.rank) * self.batch
            yield [((start + i) // self.sampler.n, j) for i, j in enumerate(group)]


def batches(cfg, rank):
    from ..handson.handson_ae.grouped_windows import ShuffledEpisodeGroups

    data = Frames(cfg)
    tc = cfg["training"]
    sampler = ShuffledEpisodeGroups(
        [x["frames"] for x in data.rows],
        tc["sampler_seed"],
        0,
        tc["max_steps"] * tc["expected_global_batch_size"],
        tc["windows_per_group"],
    )
    return {
        "dataset": data,
        "batch_sampler": EpochBatches(sampler, rank, tc["batch_size"], tc["expected_world_size"]),
        "collate_fn": collator(cfg),
    }, None


def build(cfg, device):
    from .network import network

    return network(cfg, device)


def save_assets(cfg, out):
    """Keep each training export paired with its own fitted statistics."""
    import shutil

    base = Path(cfg["manifest_dir"])
    for name in ("normalization.json", "ready.json"):
        shutil.copyfile(base / name, out / name)


def load(cfg, device):
    import torch

    from .network import network

    ck = Path(cfg["inference"]["checkpoint"])
    stats = statistics_path(ck, __file__)
    raw = json.loads(stats.read_text())
    if raw["groups"] != cfg["data"]["groups"] or raw.get("task") != cfg["data"].get("task"):
        raise ValueError("Checkpoint and dataset configuration mismatch")
    norm = Norm(raw)
    net = network(cfg, device, checkpoint=ck)
    return net.to(dtype=torch.bfloat16).eval(), collator(cfg), norm, torch.device(device)


def plan(net, cfg, obs, index, seed):
    import torch
    from PIL import Image

    from ...flow import predict_chunk

    model, coll, norm, device = net
    ic = cfg["inference"]
    task = obs["task_id"]
    if cfg["data"].get("task") and cfg["data"]["task"] != task:
        raise ValueError("Task-specific checkpoint")
    both = dual(task)
    from .optical import observation_transform

    T = observation_transform(task, obs)
    anchor = encode(obs["state"], both, T)
    if anchor.ndim != 1:
        raise ValueError("Expected a single flat observation")
    state = torch.from_numpy(norm.state(anchor, both))
    images = []
    for key in cfg["data"]["views"]:
        if key != "front" and (task == "cabinet_retrieval" or (key == "wrist_left" and not both)):
            images.append(black_image())
            continue
        u = np.asarray(obs["images"][key])
        if u.dtype != np.uint8 or u.ndim != 3 or u.shape[-1] != 3:
            raise ValueError(key + " must be uint8 HWC RGB")
        images.append(Image.fromarray(u).resize((256, 256), Image.Resampling.BICUBIC))
    prompt = obs["instruction"]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Missing instruction")
    sample = {
        "state": state,
        "images": images,
        "instruction": prompt,
        "subtask": "",
        "_keep_subtask": False,
    }
    mask = torch.from_numpy(norm.mask(both)).expand(cfg["data"]["horizon"], -1).contiguous()
    y = predict_chunk(model, coll, sample, state, mask, device, ic["flow_steps"])
    cmd = decode(norm.absolute(y, anchor, both), both, T, ic["action_format"])
    return cmd, ic["replan"], None
