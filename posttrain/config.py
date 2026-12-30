from importlib import import_module
from pathlib import Path
import yaml
from .runtime import topology, resolve_training

# Observation layouts and sampler types are policy-specific.
PROFILES = {
    "robocasa-gr1": (58, 58, "ego_view", "shuffled_episode_groups"),
    "dexjoco2": (62, 62, "front wrist_left wrist_right", "shuffled_episode_groups"),
    "robot": (58, 58, "cam_high cam_fisheye_left cam_fisheye_right", "uniform_segments"),
    "bench2dex": (62, 67, "cam_stereo_left cam_wrist_left cam_wrist_right", "balanced_openings"),
    "handson": (58, 58, "front wrist_left wrist_right", "shuffled_episode_groups"),
    "dexjoco-x": (62, 62, "front wrist_right wrist_left", "hand_task_groups"),
}


def load_config(path, *, require_steps=False, worker_world=None):
    cfg = yaml.safe_load(Path(path).read_text())
    stage = cfg["stage"]
    cfg["nodes"], cfg["gpus_per_node"] = topology()
    devices = cfg["nodes"] * cfg["gpus_per_node"] if worker_world is None else worker_world
    if stage == "rvq":
        resolve_training(cfg, devices, require_steps=require_steps, stage=stage)
        if not Path(cfg["recipe"]).is_file():
            raise ValueError("Check RVQ recipe")
        return cfg
    if stage == "pretrain":
        if cfg["size"] not in ("2b", "4b", "9b"):
            raise ValueError("Unknown base profile")
        if require_steps:
            recipe = Path("pretrain", cfg["size"], "config", "training.yaml")
            tc = yaml.safe_load(recipe.read_text())
            cfg["training"] = resolve_training(tc, devices, require_steps=True, stage=stage)
        ic = cfg["inference"]
        if ic["head"] not in ("rvq", "flow") or not 1 <= ic["replan"] <= 32 or ic["flow_steps"] < 1:
            raise ValueError("Invalid base policy settings")
        return cfg
    if stage != "posttrain":
        raise ValueError("Unknown stage")
    name = cfg["benchmark"]
    s, a, views, sampler = PROFILES[name]
    data, tc, ic = (cfg[k] for k in ("data", "training", "inference"))
    image_size = 448 if name in ("robot", "robocasa-gr1") else 256
    if name == "robot":
        if cfg.get("phase") not in ("sft", "rl") or tc["flow_repeats"] != 1:
            raise ValueError("Expected robot SFT or RL with one flow draw")
        if cfg["phase"] == "rl" and not data.get("scores"):
            raise ValueError("Robot RL requires a progress score directory")
    if (data["state_dim"], data["action_dim"], data["views"], data["image_size"], data["horizon"]) != (
            s, a, views.split(), image_size, 32):
        raise ValueError("Wrong policy dimensions or camera order")
    resolve_training(tc, devices, require_steps=require_steps)
    if tc["sampling_strategy"] != sampler:
        raise ValueError("Unsupported sampler")
    if not (0 < tc["min_learning_rate"] <= tc["learning_rate"] and tc["num_workers"] >= 0):
        raise ValueError("Invalid training schedule")
    if not 0 < tc["flow_parallel_samples"] <= tc["flow_repeats"] or tc["flow_repeats"] % tc["flow_parallel_samples"]:
        raise ValueError("Invalid flow grouping")
    if name == "dexjoco-x" and tc["flow_repeats"] != 1:
        raise ValueError("Native hand routing requires one flow draw")
    if tc["eval_every"] and name != "dexjoco-x":
        raise ValueError("Only DexJoCo-X has a held-out validation split in these profiles")
    if name == "dexjoco2":
        from .adapters.dexjoco2.codec import EXTRA_SOURCES, LAYOUT, dual
        expected = dict(method="copy_same_hand", source_slots=list(EXTRA_SOURCES),
                        target_slots=list(range(58, 62)), gain=1.0, shared_parameters=False)
        if cfg["joint_init"] != expected or cfg["model"]["action_output_hidden_dim"] != 67:
            raise ValueError("Invalid Sharpa projection layout")
        if (data["version"] != 2 or data["representation"] != LAYOUT or data["groups"] != ["."]
                or data["rgb_source"] != "both" or ic["action_format"] != "native"
                or any(cfg["model"][k] != data[k] for k in ("state_dim", "action_dim", "horizon"))):
            raise ValueError("Inconsistent DexJoCo2 profile")
        if data.get("task"):
            dual(data["task"])
    n = ic["replan"]
    if n == "task_schedule":
        schedules = ic["task_schedule"]
        if len(schedules) != 26 or any(not v or not all(type(k) is int and 1 <= k <= 32 for k in v)
                                      for v in schedules.values()):
            raise ValueError("Invalid task replan schedules")
    if not ((name == "bench2dex" and n == "task_schedule") or
            (type(n) is int and 1 <= n <= data["horizon"])) or ic["flow_steps"] < 1:
        raise ValueError("Invalid inference schedule")
    return cfg


def adapter(cfg):
    if cfg["stage"] == "pretrain":
        return import_module(".adapters.pretrain.bridge", __package__)
    if cfg["stage"] != "posttrain":
        raise ValueError("RVQ is a codec. Choose a policy configuration for action prediction.")
    return import_module(".adapters." + cfg["benchmark"].replace("-", "") + ".bridge", __package__)
