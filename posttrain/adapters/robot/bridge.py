"""Adapter for the public Paidex model, training windows and robot observations."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .codec import VIEWS, Codec
from .dataset import Windows
from .dataset import prepare as prepare
from .episodes import sha, write_json


class Collate:
    def __init__(self, encode):
        self.encode = encode

    def __call__(self, samples):
        import torch

        batch = self.encode(samples)
        batch["segment_weights"] = torch.tensor([r["weight"] for r in samples], dtype=torch.float32)
        return batch


def batches(cfg, rank):
    import torch
    from torch.utils.data import RandomSampler

    from posttrain.adapters.handson.bridge import RankBatches
    from posttrain.data.collate import MultimodalCollator
    from posttrain.data.processor import build_processor

    tc = cfg["training"]
    ds = Windows(cfg)
    if rank == 0:
        ds.verify()
    # Identical global stream on each rank. RankBatches assigns disjoint draw positions.
    sampler = RandomSampler(
        ds,
        replacement=False,
        num_samples=tc["expected_global_batch_size"] * tc["max_steps"],
        generator=torch.Generator().manual_seed(tc["seed"]),
    )
    stream = RankBatches(sampler, rank, tc["batch_size"], tc["expected_world_size"])
    encode = MultimodalCollator(build_processor(cfg["model"]), supervise_subtask=False)

    return dict(dataset=ds, batch_sampler=stream, collate_fn=Collate(encode)), None


def inputs(batch):
    return {
        k: batch[k] for k in ("conditioned", "state", "action", "action_mask", "segment_weights")
    }


def model_config(cfg, device):
    import torch

    if torch.device(device).type == "cpu":
        return dict(
            cfg,
            model=dict(
                cfg["model"],
                linear_attention_impl="torch",
                causal_conv_impl="torch",
                compile_backbone_norms=False,
            ),
        )
    return cfg


def build(cfg, device):
    from posttrain.adapters.handson.handson_ae.model import (
        load_posttrained,
        load_pretrained,
    )
    from posttrain.training.activation_checkpointing import configure_qwen_checkpointing

    from .flow import PolicyUpdate

    cfg = model_config(cfg, device)
    if cfg["phase"] == "sft":
        net, _ = load_pretrained(cfg)
    else:
        check_checkpoint(Path(cfg["initial_checkpoint"]), cfg)
        net, _ = load_posttrained(cfg["initial_checkpoint"], cfg)
    configure_qwen_checkpointing(net.backbone, cfg["training"])
    net.action_head.checkpoint_layers = cfg["training"]["checkpoint_action_layers"]
    return PolicyUpdate(net.to(device))


def weights(net):
    return net.policy


def check(cfg):
    """Validate the source checkpoint and the three-camera processor on CPU."""
    import torch

    from posttrain.data.collate import MultimodalCollator
    from posttrain.data.processor import build_processor

    torch.set_num_threads(2)
    net = weights(build(cfg, "cpu"))
    if any(t.is_meta for t in (*net.parameters(), *net.buffers())):
        raise ValueError("Incomplete Paidex initialization")
    size = cfg["data"]["image_size"]
    sample = dict(
        images=[Image.new("RGB", (size, size)) for _ in VIEWS],
        instruction="Hang the mug on the hook.",
        subtask="",
        state=torch.zeros(58),
        action=torch.zeros(32, 58),
        action_mask=torch.ones(32, 58, dtype=torch.bool),
    )
    collator = MultimodalCollator(build_processor(cfg["model"]), supervise_subtask=False)
    train = collator([sample])["conditioned"]
    infer = collator.encode([sample], "conditioned")
    if train.keys() != infer.keys() or any(not torch.equal(train[k], infer[k]) for k in train):
        raise ValueError("Observation encoding mismatch")
    prefix = net.add_vlm_state(infer, sample["state"][None])
    if prefix["input_ids"][0, -1].item() != net.state_token:
        raise ValueError("State token mismatch")
    return dict(
        phase=cfg["phase"],
        tensors=len(net.state_dict()),
        views=len(VIEWS),
        image_size=size,
        horizon=net.horizon,
        action_dim=net.action_dim,
        state_token=net.state_token,
        tokens=prefix["input_ids"].shape[1],
    )


def save_assets(cfg, out):
    """Export the SFT normalizer alongside the policy."""
    d = Path(cfg["manifest_dir"])
    report = json.loads((d / "audit.json").read_bytes())
    if sha(d / "normalization.json") != report["normalization"]:
        raise ValueError("Prepared normalization changed during training")
    write_json(out / "normalization.json", json.loads((d / "normalization.json").read_bytes()))
    write_json(
        out / "robot.json",
        dict(
            phase=cfg["phase"],
            views=list(VIEWS),
            image_size=cfg["data"]["image_size"],
            window_sha256=report["windows"],
            normalization_sha256=sha(out / "normalization.json"),
            counts=report["counts"],
        ),
    )


def check_checkpoint(folder, cfg):
    info = json.loads((folder / "robot.json").read_bytes())
    if (
        info["views"] != list(VIEWS)
        or info["image_size"] != cfg["data"]["image_size"]
        or info["normalization_sha256"] != sha(folder / "normalization.json")
    ):
        raise ValueError("Incompatible robot checkpoint or altered normalization")
    return Codec(json.loads((folder / "normalization.json").read_bytes()))


def load(cfg, device):
    import torch

    from posttrain.adapters.handson.handson_ae.model import load_posttrained
    from posttrain.data.collate import MultimodalCollator
    from posttrain.data.processor import build_processor

    cfg = model_config(cfg, device)
    path = Path(cfg["inference"]["checkpoint"])
    codec = check_checkpoint(path, cfg)
    net, _ = load_posttrained(path, cfg)
    device = torch.device(device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    return (
        net.to(device=device, dtype=dtype).eval(),
        codec,
        MultimodalCollator(build_processor(cfg["model"]), supervise_subtask=False),
        device,
    )


def plan(net, cfg, obs, index, seed):
    """Return absolute palm and finger targets."""
    import torch

    from posttrain.flow import move

    policy, codec, collator, device = net
    size = cfg["data"]["image_size"]
    instruction = obs["instruction"]
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Missing task instruction")
    state = torch.from_numpy(codec.state(obs["state"]))
    images = []
    for view in VIEWS:
        x = np.asarray(obs["images"][view])
        if x.dtype != np.uint8 or x.ndim != 3 or x.shape[-1] != 3:
            raise ValueError(f"{view}: expected HWC uint8 RGB")
        images.append(Image.fromarray(x).resize((size, size), Image.Resampling.BICUBIC))
    sample = dict(images=images, instruction=instruction, state=state, subtask="")
    prefix = move(collator.encode([sample], "conditioned"), device)
    mask = torch.ones((1, 32, 58), dtype=torch.bool, device=device)
    with (
        torch.inference_mode(),
        torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
    ):
        y = policy.predict_actions(
            prefix, state[None].to(device), action_mask=mask, steps=cfg["inference"]["flow_steps"]
        )
    return codec.decode(obs["state"], y[0].float().cpu().numpy()), cfg["inference"]["replan"], None
