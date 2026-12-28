"""Optical to native transforms. Only the ego camera matching this RGB is used."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .codec import dual


def checked(T):
    t = np.asarray(T, dtype=np.float64)
    if (
        t.shape != (4, 4)
        or not np.isfinite(t).all()
        or not np.allclose(t[3], [0, 0, 0, 1])
        or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=2e-5)
        or np.linalg.det(t[:3, :3]) < 0
    ):
        raise ValueError("Invalid extrinsics")
    return t


def midpoint_from_optical(world_from_right, world_from_left, world_from_usd_camera):
    r, l = [checked(a)[:3, 3] for a in (world_from_right, world_from_left)]
    y = l - r
    y[2] = 0
    if np.linalg.norm(y) < 1.0e-6:
        raise ValueError("Coincident bases")
    y /= np.linalg.norm(y)
    z = np.array([0.0, 0.0, 1.0])
    world_from_mid = np.eye(4)
    world_from_mid[:3, :3] = np.column_stack([np.cross(y, z), y, z])
    world_from_mid[:3, 3] = (r + l) / 2
    return checked(
        np.linalg.inv(world_from_mid) @ checked(world_from_usd_camera) @ np.diag([1.0, -1.0, -1.0, 1.0])
    )


def from_metadata(meta, randomized=False):
    arms = meta["robot_frames"]["sides"]
    kind = "randomized_camera_configuration" if randomized else "camera_configuration"
    cam = meta[kind]["cameras"]["ego"]
    T = midpoint_from_optical(
        arms["right"]["world_from_base"], arms["left"]["world_from_base"], cam["local_to_world"]
    )
    return {"native_from_optical": T.tolist(), "K": cam["intrinsic_matrix"]}


def episode_cameras(p, task, e, source):
    meta = json.loads(
        (p / "provenance/source_metadata" / f"episode_{e['episode_index']:06d}.json").read_text()
    )
    if (
        source["episode_index"] != e["episode_index"]
        or not source["source"].endswith(meta["episode_id"])
        or meta["frames"] != e["length"]
        or meta["operation_mode"] != ("bimanual" if dual(task) else "single_right")
    ):
        raise ValueError("Camera/episode mismatch")
    cams = {"standard": from_metadata(meta)}
    if task != "cabinet_retrieval":
        cams["randomized"] = from_metadata(meta, True)
    return cams


@lru_cache(maxsize=1)
def fixed_midpoint_cameras():
    return json.loads(Path(__file__).with_name("standard_midpoint_from_optical.json").read_text())


def observation_transform(task, obs):
    source = obs.get("rgb_source", "standard")
    if source not in ("standard", "randomized"):
        raise ValueError("Unknown RGB source for selected profile")
    if task == "cabinet_retrieval" and obs.get("rgb_source", "standard") != "standard":
        raise ValueError("cabinet_retrieval requires standard ego")
    if source == "standard" and "native_from_optical" not in obs:
        return checked(fixed_midpoint_cameras()[task])
    if "native_from_optical" not in obs:
        raise ValueError("Supply native_from_optical for the actual ego camera (midpoint_from_optical)")
    return checked(obs["native_from_optical"])
