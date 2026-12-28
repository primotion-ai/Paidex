"""DexJoCo2 Sync SDK entry point. Run with --policy-script and --trusted-local."""

import os
import re
import sys
from pathlib import Path

import numpy as np

# Derive the calibration group from language, never read fixture or evaluator state.
GROUP = {
    "socket": "assembly",
    "cabinet": "cabinet_retrieval",
    "card": "card_swiping",
    "bottle": "childproof_bottle",
    "mouse": "click_mouse",
    "glasses": "fold_glasses",
    "nail": "hammer_nail",
    "disk": "hanoi",
    "usb": "insert_usb",
    "microwave": "microwave_cook",
    "statue": "photograph",
    "basket": "pick_bucket",
    "pipette": "pipette_transfer",
    "drill": "power_screwdriving",
    "safe": "safe_unlocking",
    "phone": "unlock_phone",
    "plant": "water_plant",
    "bin": "weigh_boxes",
}


def calibration_group(instruction):
    words = set(re.findall("[a-z]+", instruction.lower()))
    if "usb" in words:
        words.discard("socket")
    tasks = {GROUP[k] for k in words.intersection(GROUP)}
    if len(tasks) != 1:
        raise ValueError("Unrecognized or ambiguous camera group in instruction")
    return tasks.pop()


def main():
    from dexjoco2_common.leaderboard import Policy, serve

    root = Path(__file__).resolve().parents[3]
    os.chdir(root)
    sys.path.insert(0, str(root))
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from posttrain.infer import Policy as PaidexPolicy

    class Agent(Policy):
        def __init__(self):
            self.policy = PaidexPolicy("configs/dexjoco2.yaml", device=self.device)

        def reset(self, episode):
            if episode["mode"] != "sync":
                raise ValueError("This policy implements synchronous execution")
            self.seed = episode["policy_seed"]
            self.index = 0

        def predict(self, obs):
            images = dict(obs.images)
            images["front"] = images.pop("ego")
            # The SDK supplies no live extrinsics. Use the nominal transform
            # from the training data for both visual conditions.
            observation = {
                "task_id": calibration_group(obs.instruction),
                "instruction": obs.instruction,
                "state": obs.state,
                "images": images,
            }
            plan = self.policy.predict(observation, episode_seed=self.seed, query_index=self.index)
            self.index += 1
            return np.asarray(plan.values[: plan.length], dtype=np.float32)

    serve(Agent)


if __name__ == "__main__":
    main()
