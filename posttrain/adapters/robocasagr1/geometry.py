"""GR-1 44 / 29 native joints <-> 2x29 optical wrist and finger slots with whole-body IK."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

FILE = Path(__file__).with_name("kinematics.json")
MODEL = json.loads(FILE.read_text())
KIN_SHA = hashlib.sha256(FILE.read_bytes()).hexdigest()
VERSION = "gr1_egoview_t0_gripsite_wuji58_wbik_v2"
INDICES = np.r_[0:13, 22:35, 41:44]
# Fourier actuator order: little, ring, middle, index flexion, thumb pitch, thumb yaw.
# Each coupled flexion command is supervised once at its digit's flexion slot.
HAND = np.array([25, 21, 17, 13, 9, 10])
ARM_WAIST = np.r_[0:7, 13:20, 26:29]
WRIST = np.r_[0:9, 29:38]
JOINT = np.r_[HAND, HAND + 29]
ACTIVE = np.isin(np.arange(58), np.r_[WRIST, JOINT])
I6 = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
PARTS = {
    "left_arm": (0, 7),
    "left_hand": (7, 13),
    "right_arm": (13, 20),
    "right_hand": (20, 26),
    "waist": (26, 29),
}
LAYOUT = dict(
    id=VERSION,
    kinematics_sha256=KIN_SHA,
    native_indices=INDICES.tolist(),
    active=np.flatnonzero(ACTIVE).tolist(),
    left_hand=HAND.tolist(),
    right_hand=(HAND + 29).tolist(),
    waist=[],
    digits=["pinky_flex", "ring_flex", "middle_flex", "index_flex", "thumb_pitch", "thumb_yaw"],
    wrist="p_k-p_0, six(R0.T@Rk)-six(I) in observation ego optical frame",
    hand="absolute controller targets",
    waist_mode="observed for frame transform and whole-body IK only",
)


def compact(q):
    q = np.asarray(q, dtype=np.float64)
    if q.shape[-1] == 44:
        q = q[..., INDICES]
    if q.shape[-1] != 29 or not np.isfinite(q).all():
        raise ValueError("Need finite GR1 joint29 or padded joint44")
    return q


def transform(pos, rotation):
    b = np.broadcast_shapes(np.shape(pos)[:-1], rotation.shape[:-2])
    out = np.broadcast_to(np.eye(4), b + (4, 4)).copy()
    out[..., :3, :3] = rotation
    out[..., :3, 3] = pos
    return out


def inverse(t):
    r = t[..., :3, :3].swapaxes(-2, -1)
    return transform(-(r @ t[..., :3, 3, None])[..., 0], r)


def six(r):
    return np.concatenate([r[..., 0], r[..., 1]], axis=-1)


def rot(v):
    def unit(x):
        n = np.linalg.norm(x, axis=-1, keepdims=True)
        if not np.isfinite(n).all() or np.any(n < 1e-9):
            raise ValueError("Invalid rotation")
        return x / n

    a = unit(v[..., :3])
    c = unit(np.cross(a, v[..., 3:6]))
    return np.stack((a, np.cross(c, a), c), -1)


def compile_chain(key):
    constant = np.eye(4)
    chain = []
    limits = []
    for b in MODEL[key]:
        constant = constant @ transform(b["pos"], Rotation.from_quat(np.roll(b["quat"], -1)).as_matrix())
        if b["joint"]:
            x, y, z = b["axis"]
            K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
            chain.append((constant, K, K @ K))
            constant = np.eye(4)
            limits.append(b["limits"])
    return chain, constant, np.array(limits).T


CHAINS = {k: compile_chain(k) for k in MODEL}
EGO = CHAINS["ego"][1] @ np.diag([1.0, -1.0, -1.0, 1.0])


def fk(key, q):
    chain, end, _ = CHAINS[key]
    assert q.shape[-1] == len(chain)
    T = np.broadcast_to(np.eye(4), q.shape[:-1] + (4, 4)).copy()
    for j, (fixed, K, K2) in enumerate(chain):
        a = q[..., j, None, None]
        T = T @ fixed
        T[..., :3, :3] = T[..., :3, :3] @ (np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K2)
    return T @ end


def camera(q):
    return fk("waist", compact(q)[..., -3:]) @ EGO


def encode(q, T):
    """Use the SAME T (whole_body_from_optical at t0) for the state and all 32 targets."""
    q = compact(q)
    relative = inverse(T) @ fk("waist", q[..., 26:])
    out = np.zeros(q.shape[:-1] + (58,), dtype=np.float32)
    for h, key in enumerate(("left", "right")):
        k = h * 29
        j = h * 13
        grip = relative @ fk(key, q[..., j : j + 7])
        out[..., k : k + 3] = grip[..., :3, 3]
        out[..., k + 3 : k + 9] = six(grip[..., :3, :3])
        out[..., k + HAND] = q[..., j + 7 : j + 13]
    return out


def delta(actions, anchor):
    y = actions.copy()
    for k in [0, 29]:
        y[..., k : k + 3] -= anchor[..., None, k : k + 3]
        r0 = rot(anchor[..., None, k + 3 : k + 9])
        y[..., k + 3 : k + 9] = six(r0.swapaxes(-1, -2) @ rot(actions[..., k + 3 : k + 9])) - I6
    return y


def restore(y, anchor):
    a = y.copy()
    for k in [0, 29]:
        a[..., k : k + 3] += anchor[..., None, k : k + 3]
        a[..., k + 3 : k + 9] = six(
            rot(anchor[..., None, k + 3 : k + 9]) @ rot(y[..., k + 3 : k + 9] + I6)
        )
    return a


def decode(poses, state, prior):
    """Absolute camera-frame targets -> joint29. No future joints required."""
    from .wbik import solve

    return solve(poses, state, prior)


def camera_from_waist(waist):
    return fk("waist", waist) @ EGO


def in_camera(a, T):
    """Transfer cached whole-body-frame absolute poses into a single optical frame."""
    Ti = inverse(T)
    r = Ti[..., :3, :3]
    p = Ti[..., :3, 3]
    z = a.copy()
    for k in (0, 29):
        z[..., k : k + 3] = (r @ a[..., k : k + 3, None])[..., 0] + p
        z[..., k + 3 : k + 9] = six(r @ rot(a[..., k + 3 : k + 9]))
    return z
