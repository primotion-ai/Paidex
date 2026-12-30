"""GR-1 Gym worker. Only process-local, inherited socket communication."""

import random
import sys
from multiprocessing.connection import Connection

import gymnasium as gym
import numpy as np
import robocasa  # noqa: F401
from robocasa.utils import gym_utils  # noqa: F401


def env_id(task):
    return "gr1_unified/" + task + "_GR1ArmsAndWaistFourierHands_Env"


def episode(conn, task, seed, limit):
    random.seed(seed)
    np.random.seed(seed)
    env = gym.make(env_id(task), seed=seed, enable_render=True)
    try:
        obs, _ = env.reset(seed=seed)
        assert env.unwrapped.env.control_freq == 20
        # The model only uses the camera at query boundaries. Reuse the last
        # egoview in between and verify every input was rendered on this step.
        sensor = env.unwrapped.env._observables["egoview_image"]
        original = sensor._sensor
        tick = last = 0
        render = True
        cached = None

        def sample(cache):
            nonlocal last, cached
            if render or cached is None:
                cached = original(cache)
                last = tick
            return cached

        sample.__modality__ = original.__modality__
        sensor._sensor = sample
        step = 0
        while step < limit:
            assert last == step
            img = obs["video.ego_view_bg_crop_pad_res256_freq20"]
            assert img.shape == (256, 256, 3) and img.dtype == np.uint8 and img.std() > 1
            state = {k: np.asarray(v).tolist() for k, v in obs.items() if k.startswith("state.")}
            conn.send(("obs", state, obs["annotation.human.coarse_action"], img.tobytes()))
            cmds = conn.recv()
            if not 1 <= len(cmds) <= 32:
                raise ValueError("Invalid chunk length")
            for j, command in enumerate(cmds):
                tick = step + 1
                render = tick % 2 == 0 or j == len(cmds) - 1
                a = {k: np.array(v, dtype=np.float32) for k, v in command.items()}
                assert set(a) == set(env.action_space.keys())
                obs, r, term, trunc, info = env.step(a)
                step += 1
                success = bool(info.get("success", False) or r > 0)
                if success or term or trunc or step >= limit:
                    return step, success
    finally:
        env.close()


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as conn:
        while True:
            job = conn.recv()
            if job is None:
                break
            conn.send(("done", *episode(conn, *job)))
