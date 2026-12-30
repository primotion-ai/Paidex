from pathlib import Path

import numpy as np
import torch

from ...data.collate import MultimodalCollator
from ..checkpoint_stats import statistics_path
from ..handson.bridge import RankBatches
from ..handson.bridge import build as build
from ..handson.bridge import inputs as inputs
from .dataset import Frames, Stats, instruction, resize
from .geometry import ACTIVE, PARTS, camera, compact, decode, encode
from .prepare import load as read
from .prepare import prepare as prepare


class SingleImage(MultimodalCollator):
    def encode(self, samples, kind):
        if any(len(x["images"]) != 1 or x["images"][0].size != (448, 448) for x in samples):
            raise ValueError("One 448 RGB required")
        d = super().encode(samples, kind)
        g = d["image_grid_thw"]
        ids = d["input_ids"]
        if g.shape != (len(samples), 3) or not torch.all(g == g.new_tensor([1, 28, 28])):
            raise ValueError(g)
        pad = self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        assert torch.all((ids == pad).sum(-1) == 196) and ids.shape[1] <= 1024
        return d


def collator(cfg):
    from ...data.processor import build_processor

    return SingleImage(build_processor(cfg["model"]), supervise_subtask=False)


def batches(cfg, rank):
    from ..handson.handson_ae.grouped_windows import ShuffledEpisodeGroups

    ds = Frames(cfg)
    t = cfg["training"]
    sampler = ShuffledEpisodeGroups(
        [r["frames"] for r in ds.rows],
        t["sampler_seed"],
        0,
        t["max_steps"] * t["expected_global_batch_size"],
        t["windows_per_group"],
    )
    return dict(
        dataset=ds,
        batch_sampler=RankBatches(sampler, rank, t["batch_size"], t["expected_world_size"]),
        collate_fn=collator(cfg),
    ), None


def save_assets(cfg, out):
    from shutil import copyfile

    copyfile(Path(cfg["manifest_dir"]) / "normalization.json", Path(out) / "normalization.json")


def load(cfg, device):
    from safetensors.torch import load_file

    from ..handson.handson_ae.model import load_posttrained, model_file
    from .prior import load_prior

    path = model_file(cfg["inference"]["checkpoint"])
    stats = Stats(read(statistics_path(path, __file__)))
    state = load_file(str(path))
    prior = load_prior(state)
    if torch.device(device).type == "cpu":
        cfg = {
            **cfg,
            "model": dict(
                cfg["model"],
                linear_attention_impl="torch",
                causal_conv_impl="torch",
                compile_backbone_norms=False,
            ),
        }
    net, _ = load_posttrained(path.parent, cfg, state=state)
    return (
        net.to(device=device, dtype=torch.bfloat16).eval(),
        collator(cfg),
        stats,
        torch.device(device),
        prior,
    )


def plan(net, cfg, obs, index, seed):
    from ...flow import predict_chunk

    model, coll, norm, device, prior = net
    ic = cfg["inference"]
    if (ic["flow_steps"], ic["replan"]) != (20, 16):
        raise ValueError("RoboCasa-GR1 requires 20 denoising steps and 16 actions per plan")
    q = compact(obs["state"])
    if q.ndim != 1:
        raise ValueError("Expected a single absolute state")
    anchor = encode(q, camera(q))
    s = torch.from_numpy(norm.state(anchor))
    entry = dict(
        images=[resize(obs["images"]["ego_view"])],
        state=s,
        subtask="",
        instruction=instruction(obs["instruction"]),
        _keep_subtask=False,
    )
    valid = torch.as_tensor(ACTIVE).expand(32, -1)
    y = predict_chunk(model, coll, entry, s, valid, device, ic["flow_steps"])
    commands = decode(norm.absolute(y, anchor), q, prior)
    # Limit the four non-thumb fingers only when the left hand is closing.
    fingers = commands[:, 7:11]
    np.minimum(fingers, 1.1, out=fingers, where=fingers.mean(axis=1, keepdims=True) > 0)
    return commands, ic["replan"], None


def from_env(obs):
    return dict(
        state=np.concatenate(
            [np.asarray(obs["state." + k]).reshape(b - a) for k, (a, b) in PARTS.items()]
        ),
        instruction=obs["annotation.human.coarse_action"],
        images={"ego_view": obs["video.ego_view_bg_crop_pad_res256_freq20"]},
    )


def to_env(command):
    a = compact(command)
    if a.shape != (29,):
        raise ValueError("Need one command")
    return {"action." + k: a[l:r].astype("f") for k, (l, r) in PARTS.items()}
