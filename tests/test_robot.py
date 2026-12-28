"""Offline smoke test with a small native Qwen policy and keyframe probabilities."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from posttrain.adapters.robot import bridge
from posttrain.adapters.robot.codec import IDENTITY, REP, VIEWS, Codec, split_target
from posttrain.adapters.robot.dataset import Windows, prepare
from posttrain.adapters.robot.episodes import write_json
from posttrain.adapters.robot.flow import weighted_flow
from posttrain.adapters.robot.pack import join_hands, pack
from posttrain.adapters.robot.progress import moments, segments, select, weight
from posttrain.adapters.robot.score import score
from posttrain.config import adapter, load_config
from posttrain.infer import Policy

ROOT = Path(__file__).resolve().parents[1]


class TestProgress(unittest.TestCase):
    def test_moments(self):
        p, s, phi = moments([[0.5, 0, 0.5], [0, 1, 0]], [0, 0.5, 1])
        np.testing.assert_allclose(p, [0.5, 0.5])
        np.testing.assert_allclose(s, [0.5, 0])
        np.testing.assert_allclose(phi, [0.25, 0.5])
        self.assertIsNone(weight(-0.02))
        self.assertIsNone(weight(0.007999))
        self.assertEqual(weight(0.008), 1.032)
        self.assertAlmostEqual(weight(0.145), 1.58)
        self.assertEqual(weight(0.4), 1.7)
        with self.assertRaises(ValueError):
            moments([[1, -1, 1]], [0, 0.5, 1])

    def test_local_credit(self):
        row = dict(id="episode", success=True, kind="correction", intervals=[[0, 32, "both"]])
        candidates = list(segments(row, 32))
        anchors = [0, 0.25, 0.4, 0.5, 0.645, 0.8, 1]
        # Gains for the three windows are 0, -0.3 and 0.145.
        scores = dict(ticks=[0, 8, 16, 24, 32], probabilities=np.eye(7)[[3, 5, 3, 3, 4]])
        kept = select(row, candidates, scores, anchors)
        self.assertEqual([(r["start"], r["end"]) for r in kept], [(16, 32)])
        self.assertAlmostEqual(kept[0]["weight"], 1.58)
        self.assertEqual(select(dict(row, success=False), candidates, scores, anchors), [])
        self.assertIsNone(weight(np.nextafter(0.008, 0)))

    def test_interventions_and_terminal(self):
        row = dict(success=True, kind="correction", intervals=[[3, 20, "left"], [23, 38, "right"]])
        self.assertEqual([(s.start, s.end) for s in segments(row, 38)], [(3, 19)])
        self.assertEqual(list(segments(dict(row, success=False), 38)), [])
        auto = list(segments(dict(kind="auto", success=True), 29))
        self.assertEqual([(s.start, s.end) for s in auto], [(0, 24), (8, 29), (16, 29), (24, 29)])
        with self.assertRaises(ValueError):
            list(segments(dict(row, intervals=[[0, 23, "left"], [21, 38, "right"]]), 38))

    def test_observations_and_commands(self):
        hand = dict(position_m=[0.1, 0.2, 0.3], rotation=np.eye(3), finger_rad=np.zeros(20))
        state = join_hands(left=hand, right=dict(hand, finger_rad=np.arange(20) * 0.01))
        np.testing.assert_allclose(join_hands(**split_target(state)), state)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            row = dict(
                id="roll", task="lift", instruction="lift", kind="auto", success=True, split="train"
            )
            write_json(
                path / "episodes.json", dict(representation=REP, views=list(VIEWS), episodes=[row])
            )
            record = dict(state=np.stack([state] * 3), action=np.stack([state] * 2))
            for i, k in enumerate(VIEWS):
                record[k] = np.full((3, 40, 50, 3), 21 + i, dtype=np.uint8)
            with self.assertRaises(ValueError):
                pack(path, "roll", dict(record, cam_high=record["cam_high"][:-1]))
            target = pack(path, "roll", record)
            np.testing.assert_array_equal(
                np.load(target / "im448.npy")[2, :, 0, 0, 0], [21, 22, 23]
            )
            with self.assertRaises(FileExistsError):
                pack(path, "roll", record)

    def test_weighted_loss_and_mask(self):
        v = torch.tensor([[[2.0, 1.0]], [[1.0, 900.0]]], requires_grad=True)
        mask = torch.tensor([[[True, True]], [[True, False]]])
        w = torch.tensor([1.2, 1.6])
        loss = weighted_flow(v, torch.zeros_like(v), mask, w)
        self.assertAlmostEqual(loss.item(), (2.5 * 1.2 + 1.6) / 2, places=6)
        loss.backward()
        torch.testing.assert_close(v.grad, torch.tensor([[[1.2, 0.6]], [[1.6, 0.0]]]))
        with self.assertRaises(ValueError):
            weighted_flow(v, torch.zeros_like(v), mask, w[:, None])


def fixture_scores(instruction, refs, values, queries):
    indices = [x.getpixel((0, 0))[0] // 4 for x in queries]
    return np.eye(len(values))[indices]


def fixture(root):
    obs = np.zeros((33, 2, 29), np.float32)
    obs[:, :, 3:9] = IDENTITY
    obs[:, :, 0] = np.arange(33)[:, None] * 0.01
    obs[:, :, 9] = np.arange(33)[:, None] * 0.02
    x = obs.reshape(33, 58)
    rows = []
    for name in ("demo", "auto", "correction", "failed"):
        r = dict(
            id=name,
            kind=name if name != "failed" else "auto",
            task="test",
            instruction="test",
            success=name != "failed",
            split="train",
        )
        rows.append(r)
        if name == "failed":
            continue
        if name == "demo":
            r["keyframes"] = [[i, i / 32] for i in range(0, 33, 4)]
        else:
            r["reference"] = "demo"
        if name == "correction":
            r["intervals"] = [[5, 21, "right"]]
        folder = root / name
        folder.mkdir()
        np.save(folder / "state.npy", x)
        np.save(folder / "action.npy", x[1:])
        rgb = np.lib.format.open_memmap(
            folder / "im448.npy", mode="w+", dtype=np.uint8, shape=(33, 3, 448, 448, 3)
        )
        rgb[:, 0, 0, 0, 0] = np.arange(33)
        rgb.flush()
    write_json(root / "episodes.json", dict(representation=REP, views=VIEWS, episodes=rows))


def recipe(root, phase):
    cfg = load_config(ROOT / "configs" / f"robot-{phase}.yaml")
    cfg.update(manifest_dir=str(root / ("prepared-" + phase)), output=str(root / phase))
    cfg["data"].update(data_root=str(root), scores=str(root / "scores"))
    cfg["model"].update(
        tiny=True,
        linear_attention_impl="torch",
        causal_conv_impl="torch",
        vision_attention_impl="sdpa",
        mot_width=64,
        mot_heads=4,
        mot_layers=2,
        continuous_state_token=dict(vocab_size=321, token_id=320),
    )
    cfg["training"].update(gradient_checkpointing=False, checkpoint_action_layers=False)
    cfg["inference"].update(checkpoint=str(root / phase), flow_steps=2)
    if phase == "rl":
        cfg["initial_checkpoint"] = str(root / "sft")
    return cfg


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        fixture(self.root)
        self.sft, self.rl = [recipe(self.root, p) for p in ("sft", "rl")]
        prepare(self.sft)
        bridge.save_assets(self.sft, self.root / "sft")
        score(self.root, self.root / "scores", fixture_scores, batch_size=2)
        self.assertFalse((self.root / "scores/failed.json").exists())

    def test_registration(self):
        self.assertIs(adapter(self.sft), bridge)
        self.assertIs(adapter(self.rl), bridge)
        self.assertEqual(self.sft["phase"], "sft")
        self.assertEqual(self.rl["phase"], "rl")
        self.assertEqual(self.rl["data"]["views"], list(VIEWS))
        self.assertEqual(self.rl["data"]["image_size"], 448)
        self.assertEqual(self.rl["initial_checkpoint"], self.sft["output"])

    def test_launch_prepare(self):
        import subprocess
        import sys

        import yaml

        config = self.root / "rl.yaml"
        config.write_text(yaml.safe_dump(self.rl))
        args = [sys.executable, "-m", "posttrain.launch", "--config", str(config)]
        dry = subprocess.check_output([*args, "--dry-run", "--max-steps", "7"], cwd=ROOT, text=True)
        self.assertIn("PAIDEX_MAX_STEPS=7", dry)
        self.assertIn("-m posttrain.train", dry)
        subprocess.run([*args, "--prepare"], cwd=ROOT, capture_output=True, check=True)
        prepared = Path(self.rl["manifest_dir"])
        report = json.loads((prepared / "audit.json").read_text())
        self.assertEqual(report["counts"]["failed_episodes"], 1)
        self.assertEqual(report["counts"]["correction"], 1)
        self.assertEqual(report["counts"]["auto"], 4)
        self.assertEqual(len(Windows(self.rl)), 5)

    def test_stale_scores(self):
        p = self.root / "episodes.json"
        data = json.loads(p.read_bytes())
        data["episodes"][0]["keyframes"][2][1] = 0.24
        write_json(p, data)
        with self.assertRaises(ValueError):
            prepare(self.rl)

    def test_roundtrip(self):
        prepare(self.rl)
        ds = Windows(self.rl)
        self.assertEqual(len(ds), 5)
        self.assertTrue(all(r["episode"] in ("auto", "correction") for r in ds.index))
        self.assertEqual(ds.index[-1]["start"], 5)
        self.assertEqual(ds[-1]["action_mask"].sum(), 16 * 29)
        self.assertTrue(ds[-1]["action_mask"][:16, 29:].all())
        self.assertEqual(ds[0]["action_mask"].sum(), 24 * 58)
        ep = ds.episode("demo")
        codec = Codec(ds.stats)
        targets, _ = codec.encode(ep.state[0], ep.action, "both")
        result = codec.decode(ep.state[0], targets)
        np.testing.assert_allclose(result, ep.action, atol=2e-6)
        np.testing.assert_allclose(split_target(result[-1])["right"]["rotation"], np.eye(3))
        self.assertEqual(split_target(result[-1])["left"]["finger_rad"].shape, (20,))

    def test_update_export_predict(self):
        import yaml

        from posttrain.factory import build_policy
        from posttrain.train import export, objective

        torch.manual_seed(14)
        torch.set_num_threads(2)
        prepare(self.rl)
        policy = build_policy(self.sft["model"], self.sft["training"])
        policy.action_head.action_out = torch.nn.Sequential(
            torch.nn.Linear(64, 67, bias=False),
            torch.nn.GELU(approximate="tanh"),
            torch.nn.Linear(67, 58, bias=False),
        )
        export(policy, self.root / "sft")
        train = bridge.build(self.rl, "cpu")
        net = bridge.weights(train)
        kw, val = bridge.batches(self.rl, 0)
        self.assertIsNone(val)
        ds = kw["dataset"]
        args = bridge.inputs(kw["collate_fn"]([ds[0], ds[-1]]))
        optimizer = torch.optim.AdamW(train.parameters(), lr=1e-4)
        before = net.action_head.action_out[2].weight.detach().clone()
        loss = objective(train, args)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        optimizer.step()
        self.assertFalse(torch.equal(before, net.action_head.action_out[2].weight))
        # Linear scaling for a fixed noise draw.
        train.eval()
        with torch.no_grad():
            torch.manual_seed(42)
            plain = objective(train, args)
            torch.manual_seed(42)
            twice = objective(train, dict(args, segment_weights=args["segment_weights"] * 2))
            torch.testing.assert_close(twice, plain * 2)
            # Unit weights and equal horizons recover the Paidex objective.
            demo_arg = bridge.inputs(kw["collate_fn"]([ds[0]]))
            demo_arg["segment_weights"] = torch.ones(1)
            torch.manual_seed(17)
            our_loss = objective(train, demo_arg)
            demo_arg.pop("segment_weights")
            torch.manual_seed(17)
            native = net(prefix={}, text={}, text_labels=None, **demo_arg)["loss"]
            torch.testing.assert_close(our_loss, native)
        out = self.root / "rl"
        out.mkdir()
        export(net, out)
        bridge.save_assets(self.rl, out)
        config_path = self.root / "rl.yaml"
        config_path.write_text(yaml.safe_dump(self.rl))

        loaded = Policy(config_path, device="cpu")
        self.assertIs(loaded.api, bridge)
        demo = ds.episode("demo")
        obs = dict(images=dict(zip(VIEWS, demo.rgb[0])), state=demo.state[0], instruction="test")
        plan = loaded.predict(obs)
        self.assertEqual(plan.values.shape, (32, 58))
        self.assertTrue(np.isfinite(plan.command(0)).all())
        with self.assertRaises(IndexError):
            plan.command(8)


if __name__ == "__main__":
    unittest.main()
