"""CPU checks for the GR-1 adapter. No simulation assets or model downloads."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from posttrain.adapters.robocasagr1 import bridge, prior, wbik
from posttrain.adapters.robocasagr1 import geometry as g
from posttrain.adapters.robocasagr1.evaluate import TASKS, jobs, summarize
from posttrain.adapters.robocasagr1.train_prior import fit, package
from posttrain.config import adapter, load_config


class RoboCasaGR1(unittest.TestCase):
    def test_profile_and_observation(self):
        cfg = load_config("configs/robocasa-gr1.yaml")
        self.assertIs(adapter(cfg), bridge)
        self.assertEqual(cfg["inference"]["replan"], 16)
        self.assertEqual(cfg["inference"]["flow_steps"], 20)
        q = np.arange(29, dtype="f")
        obs = {"state." + k: q[a:b] for k, (a, b) in g.PARTS.items()}
        obs["annotation.human.coarse_action"] = "pick up the bottle"
        obs["video.ego_view_bg_crop_pad_res256_freq20"] = np.zeros((256, 256, 3), dtype="uint8")
        obs["object_position"] = np.ones(3)
        entry = bridge.from_env(obs)
        self.assertEqual(set(entry), {"state", "images", "instruction"})
        np.testing.assert_array_equal(entry["state"], q)
        for k, v in bridge.to_env(q).items():
            np.testing.assert_array_equal(v, obs[k.replace("action.", "state.")])

    def test_cache_keeps_joint_supervision_separate(self):
        from posttrain.adapters.robocasagr1 import prepare

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = np.random.default_rng(4).normal(0, 0.05, (64, 2, 44))
            row = dict(offset=0, frames=64, task=TASKS[0], parquet="episode_0.parquet")
            with (
                patch.object(prepare, "ledger", return_value=([row], 64)),
                patch.object(prepare, "raw", return_value=raw),
            ):
                prepare.build({"data": {"data_root": tmp}}, root, True)
            joints = np.load(root / "joints.npy")
            np.testing.assert_array_equal(joints, g.compact(raw)[..., g.ARM_WAIST].astype("f"))
            frames = np.load(root / "frames.npy")
            np.testing.assert_array_equal(frames[:, 1], g.encode(raw[:, 1], np.eye(4)))
            np.testing.assert_array_equal(frames[:, 0], g.encode(raw[:, 0], g.camera(raw[:, 0])))

    def test_prior_export_and_decode(self):
        rng = np.random.default_rng(22)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [dict(offset=i * 32, frames=32) for i in range(128)]
            (root / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            q = rng.normal(0, 0.1, (4096, 2, 29)).astype("f")
            np.save(root / "joints.npy", q[..., g.ARM_WAIST])
            np.save(root / "frames.npy", g.encode(q, np.eye(4)))
            with torch.random.fork_rng(devices=[]):
                data = fit(root, epochs=1, train_size=256, validation_size=256)
            save_file({"test": torch.ones(1)}, str(root / "model.safetensors"))
            (root / "normalization.json").write_text("{}")
            dest = root / "combined"
            package(root, dest, data)
            self.assertEqual(
                {p.name for p in dest.iterdir()}, {"model.safetensors", "normalization.json"}
            )
            tensors = load_file(str(dest / "model.safetensors"))
            params = prior.load_prior(tensors)
            self.assertEqual(set(tensors), {"test"})
            state = q[0, 0].astype(float)
            state[wbik.IQ] = (wbik.LO + wbik.HI) / 2
            targets = np.tile(g.encode(state, g.camera(state)), (32, 1))
            targets[1:, 0] += 0.02
            result = g.decode(targets, state, params)
            self.assertEqual(result.shape, (32, 29))
            self.assertTrue(np.isfinite(result).all())
            np.testing.assert_allclose(result[:, 7:13], targets[:, g.HAND], atol=1e-6)
            np.testing.assert_allclose(result[0, g.ARM_WAIST], state[g.ARM_WAIST], atol=1e-5)
            self.assertRaises(ValueError, prior.load_prior, {})

    def test_episode_coverage(self):
        schedule = [job for rank in range(8) for slot in range(4) for job in jobs(rank, slot, 50)]
        self.assertEqual(len(schedule), 1200)
        self.assertEqual(set(schedule), {(t, i) for t in TASKS for i in range(50)})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, t in enumerate(TASKS):
                (root / f"{t}-0000.json").write_text(
                    json.dumps(dict(task=t, seed=0, success=i % 2 == 0))
                )
            self.assertEqual(summarize(root, 1)["mean_24"], 0.5)
            self.assertRaises(FileNotFoundError, summarize, root, 2)
