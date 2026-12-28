"""Build the segment index for uniform sampling."""

import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

from .codec import Codec, fit
from .episodes import Episode, images_at, manifest, references, sha, write_json
from .progress import segments, select
from .yuheng_api import MODEL


def prepare(cfg):
    data = cfg["data"]
    root, dest = Path(data["data_root"]), Path(cfg["manifest_dir"])
    mode = cfg["phase"]
    rows = manifest(root)
    index, counts, by_episode, identities = [], Counter(), {}, {}
    if mode == "sft":
        demos = [Episode(root, r) for r in rows.values() if r["kind"] == "demo" and r["success"]]
        if not demos:
            raise ValueError("No successful training demonstrations")
        stats = fit(ep.demo_pairs() for ep in demos)
        for ep in demos:
            name = ep.row["id"]
            identities[name] = ep.identity()
            length = len(ep.demo_pairs()[0])
            index.extend(
                dict(episode=name, start=i, end=i + 32, hands="both", weight=1.0)
                for i in range(length)
            )
            counts["demo"] += length
            by_episode[name] = dict(selected=length)
    else:
        stats = json.loads((Path(cfg["initial_checkpoint"]) / "normalization.json").read_bytes())
        for name, row in rows.items():
            if row["kind"] == "demo":
                continue
            if not row["success"]:
                counts["failed_episodes"] += 1
                by_episode[name] = dict(selected=0, reason="environment_failure")
                continue
            ep = Episode(root, row)
            candidates = list(segments(row, ep.end))
            if not candidates:
                by_episode[name] = dict(selected=0, reason="no_complete_window")
                continue
            ref, _, values = references(row, rows, root)
            if row["reference"] not in identities:
                identities[row["reference"]] = ref.identity()
            identities[name] = ep.identity()
            score_path = Path(data["scores"]) / (name + ".json")
            scores = json.loads(score_path.read_bytes())
            if (
                scores["model"] != MODEL
                or scores["reference"] != identities[row["reference"]]
                or scores["source"] != identities[name]
            ):
                raise ValueError(f"{name}: wrong scoring model, reference or episode")
            selected = select(row, candidates, scores, values)
            by_episode[name] = dict(
                candidates=len(candidates), selected=len(selected), score_sha256=sha(score_path)
            )
            counts[row["kind"]] += len(selected)
            counts["low_gain"] += len(candidates) - len(selected)
            index.extend(selected)
    Codec(stats)
    if not index:
        raise ValueError(f"Empty segment index {by_episode}")
    dest.mkdir(parents=True, exist_ok=False)
    write_json(dest / "normalization.json", stats)
    write_json(dest / "windows.json", index)
    report = dict(
        phase=mode,
        manifest=sha(root / "episodes.json"),
        windows=sha(dest / "windows.json"),
        normalization=sha(dest / "normalization.json"),
        sources=identities,
        counts=dict(counts),
        episodes=by_episode,
    )
    write_json(dest / "audit.json", report)
    print(json.dumps(report["counts"], sort_keys=True))


class Windows:
    def __init__(self, cfg):
        self.root = Path(cfg["data"]["data_root"])
        d = Path(cfg["manifest_dir"])
        self.rows = manifest(self.root)
        report = json.loads((d / "audit.json").read_bytes())
        if (
            report["phase"] != cfg["phase"]
            or report["manifest"] != sha(self.root / "episodes.json")
            or report["windows"] != sha(d / "windows.json")
            or report["normalization"] != sha(d / "normalization.json")
        ):
            raise ValueError("Manifest digest mismatch")
        self.index = json.loads((d / "windows.json").read_bytes())
        self.stats = json.loads((d / "normalization.json").read_bytes())
        if cfg["phase"] == "rl":
            parent = Path(cfg["initial_checkpoint"]) / "normalization.json"
            if self.stats != json.loads(parent.read_bytes()):
                raise ValueError("Parent policy normalization changed")
        self.codec = Codec(self.stats)
        self.image_size = cfg["data"]["image_size"]
        self.sources = report["sources"]

    def verify(self):
        for name in self.sources:
            if self.episode(name).identity() != self.sources[name]:
                raise ValueError(f"Episode changed after preparation: {name}")
        self.episode.cache_clear()

    @lru_cache(maxsize=16)
    def episode(self, name):
        return Episode(self.root, self.rows[name])

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        import torch

        item = self.index[i]
        ep = self.episode(item["episode"])
        t = item["start"]
        state = ep.state[t]
        action, mask = self.codec.encode(state, ep.target(t, item["end"]), item["hands"])
        return dict(
            state=torch.from_numpy(self.codec.state(state)),
            action=torch.from_numpy(action),
            action_mask=torch.from_numpy(mask),
            images=images_at(ep.rgb, t, self.image_size),
            instruction=ep.row["instruction"],
            subtask="",
            weight=item["weight"],
        )
