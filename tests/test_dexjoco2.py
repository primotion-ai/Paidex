"""Offline contracts for DexJoCo2. No simulator, dataset or checkpoint required."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from posttrain.adapters.dexjoco2 import bridge, codec, optical
from posttrain.adapters.dexjoco2.dataset import cameras
from posttrain.adapters.dexjoco2.policy import calibration_group
from posttrain.infer import Policy
from posttrain.models.losses import joint58_group_mse


def native(both):
    state = np.zeros(31 * (1 + int(both)), dtype=np.float32)
    hands = state.reshape(-1, 31)
    hands[:, :25] = np.arange(hands.shape[0] * 25).reshape(-1, 25) / 64
    hands[:, 25:] = codec.I6
    return state


class DexJoCo2(TestCase):
    def test_all_tasks_and_transforms(self):
        tasks = codec.SINGLE2 | codec.DUAL2
        self.assertEqual(len(tasks), 18)
        self.assertEqual(set(optical.fixed_midpoint_cameras()), tasks)
        for task in tasks:
            with self.subTest(task=task):
                both = codec.dual(task)
                x = native(both)
                transform = optical.observation_transform(task, {})
                encoded = codec.encode(x, both, transform)
                self.assertEqual(encoded.shape, (62,))
                mask = codec.mask(both)
                self.assertEqual(mask.sum(), len(x))
                self.assertFalse(encoded[~mask].any())
                np.testing.assert_allclose(codec.decode(encoded, both, transform), x, atol=2e-6)
                np.testing.assert_array_equal(encoded[60:62], x[20:22])
                if both:
                    np.testing.assert_array_equal(encoded[58:60], x[51:53])

    def test_camera_inputs(self):
        self.assertEqual(cameras("cabinet_retrieval"), ["ego", None, None])
        self.assertEqual(cameras("insert_usb", True), ["randomized_ego", None, "randomized_wrist_right"])
        self.assertEqual(cameras("assembly"), ["ego", "wrist_left", "wrist_right"])
        self.assertEqual(calibration_group("Insert the USB into the socket."), "insert_usb")
        with self.assertRaises(ValueError):
            calibration_group("unknown")
        with self.assertRaises(ValueError):
            optical.observation_transform("assembly", {"rgb_source": "randomized"})

    def test_equal_window_weight_and_mask(self):
        mask = torch.from_numpy(np.stack([codec.mask(False), codec.mask(True)]))
        mask = mask[:, None].repeat(1, 32, 1)
        mask[0, 1:] = False
        pred = torch.ones_like(mask, dtype=torch.float32)
        pred[1] *= 3
        pred.requires_grad_()
        groups = joint58_group_mse(pred, torch.zeros_like(pred), mask)
        for term in groups.values():
            self.assertAlmostEqual(term.item(), 5.0)
        sum(groups.values()).backward()
        torch.testing.assert_close(pred.grad != 0, mask)
        self.assertEqual(pred.grad[0, 0, 60].item(), pred.grad[0, 0, 38].item())

    def test_policy_plan(self):
        class Collator:
            def encode(self, samples, mode):
                (sample,) = samples
                self.rgb = [image.getpixel((0, 0))[0] for image in sample["images"]]
                return {"input_ids": torch.tensor([[1]])}

        class Model:
            def predict_actions(self, prefix, state, action_mask, steps):
                self.mask, self.steps = action_mask, steps
                return torch.zeros_like(action_mask, dtype=state.dtype)

        stats = dict(
            version=2,
            fit_split="train",
            layout=codec.layout(),
            state_offset=[0] * 62,
            state_scale=[1] * 62,
            action_offset=[0] * 62,
            action_scale=[1] * 62,
            wrist_stepwise={"scale": np.ones((32, 2, 9))},
        )
        model, collator = Model(), Collator()
        loaded = model, collator, codec.Norm(stats), torch.device("cpu")
        with patch.object(bridge, "load", return_value=loaded):
            policy = Policy("configs/dexjoco2.yaml", device="cpu")
        for task, colors in [
            ("assembly", [1, 2, 3]),
            ("card_swiping", [1, 0, 3]),
            ("cabinet_retrieval", [1, 0, 0]),
        ]:
            both = codec.dual(task)
            state = native(both)
            images = {
                key: np.full((8, 8, 3), color, dtype=np.uint8)
                for key, color in zip(policy.cfg["data"]["views"], colors)
                if color
            }
            plan = policy.predict(dict(task_id=task, state=state, instruction="test", images=images))
            self.assertEqual(collator.rgb, colors)
            self.assertEqual(model.steps, 10)
            np.testing.assert_array_equal(model.mask[0], np.broadcast_to(codec.mask(both), (32, 62)))
            self.assertEqual(plan.values.shape, (32, len(state)))
            self.assertEqual(plan.length, 16)
            np.testing.assert_allclose(plan.command(0)[22:31], state[22:31], atol=2e-6)
