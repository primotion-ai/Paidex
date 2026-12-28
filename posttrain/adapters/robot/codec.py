"""Camera-frame wrists and signed Wuji SDK joint angles, left hand first."""

import numpy as np

REP = "tianji_camera_frame_sdk40_wrist_stepwise_v1"
VIEWS = ("cam_high", "cam_fisheye_left", "cam_fisheye_right")
IDENTITY = np.array([1, 0, 0, 0, 1, 0], np.float32)
WRISTS = list(range(9)) + list(range(29, 38))


def matrix(v):
    x, y = v[..., :3], v[..., 3:]

    def unit(z):
        norm = np.linalg.norm(z, axis=-1, keepdims=True)
        if not np.isfinite(norm).all() or (norm < 1e-7).any():
            raise ValueError("Degenerate wrist rotation")
        return z / norm

    x = unit(x)
    y = unit(y - (x * y).sum(-1, keepdims=True) * x)
    return np.stack((x, y, np.cross(x, y)), axis=-1)


def columns(r):
    return np.concatenate((r[..., 0], r[..., 1]), axis=-1)


def relative(state, actions):
    s = state.reshape(-1, 1, 2, 29)
    a = actions.reshape(-1, 32, 2, 29)
    rotation = matrix(s[..., 3:9]).swapaxes(-1, -2) @ matrix(a[..., 3:9])
    return np.concatenate((a[..., :3] - s[..., :3], columns(rotation) - IDENTITY), axis=-1)


def fit(pairs):
    """Fit normalization statistics on 32-step demonstration windows."""
    states, actions = zip(*pairs)
    s, a = np.concatenate(states), np.concatenate(actions)
    out = dict(
        representation=REP,
        horizon=32,
        signed_unit="rad",
        fit_split="train",
        validation_used=False,
        action_delta_mode="observation_wrist_only",
    )
    for name, array in (("state", s), ("action", a)):
        lo, hi = np.quantile(array.reshape(-1, 58), [0.01, 0.99], axis=0)
        floor = np.full(58, 0.05)
        floor[[0, 1, 2, 29, 30, 31]] = 0.02
        out[name + "_offset"] = ((lo + hi) / 2).tolist()
        out[name + "_scale"] = np.maximum((hi - lo) / 2, floor).tolist()
    scale = np.quantile(np.abs(relative(s, a)), 0.99, axis=0)
    scale[..., 3:] = scale[..., 3:].max(axis=-1, keepdims=True)
    out["wrist_scale"] = np.maximum(scale, 0.001).tolist()
    return out


class Codec:
    def __init__(self, stats):
        if (
            stats["representation"] != REP
            or stats["horizon"] != 32
            or stats["signed_unit"] != "rad"
            or stats["fit_split"] != "train"
            or stats["validation_used"] is not False
            or stats["action_delta_mode"] != "observation_wrist_only"
        ):
            raise ValueError("Robot normalization schema mismatch")
        for key in ("state_offset", "state_scale", "action_offset", "action_scale", "wrist_scale"):
            x = np.asarray(stats[key], dtype=np.float64)
            shape = (32, 2, 9) if key == "wrist_scale" else (58,)
            if x.shape != shape or not np.isfinite(x).all() or ("scale" in key and (x <= 0).any()):
                raise ValueError(f"Invalid normalization field {key}")
            setattr(self, key, x)

    def state(self, state):
        state = np.asarray(state, np.float32)
        if state.shape != (58,) or not np.isfinite(state).all():
            raise ValueError("Expected one finite 58D measured state")
        matrix(state.reshape(2, 29)[:, 3:9])
        return ((state - self.state_offset) / self.state_scale).astype(np.float32)

    def encode(self, state, actions, hands):
        """Mark the active hand coordinates within the valid horizon."""
        n = len(actions)
        if hands not in ("both", "left", "right") or not 1 <= n <= 32 or actions.shape != (n, 58):
            raise ValueError("Invalid action window")
        mask = np.zeros((32, 58), dtype=bool)
        mask[:n, 29 if hands == "right" else 0 : 29 if hands == "left" else 58] = True
        padded = np.tile(state, (32, 1))
        np.copyto(padded[:n], actions, where=mask[:n])
        y = (padded - self.action_offset) / self.action_scale
        wrist = relative(state, padded)[0] / self.wrist_scale
        y[:, WRISTS] = np.clip(wrist, -2, 2).reshape(32, 18)
        y[~mask] = 0
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite targets")
        return y.astype(np.float32), mask

    def decode(self, state, y):
        """Restore absolute palm poses in the calibrated camera frame and finger radians."""
        if np.shape(y) != (32, 58) or not np.isfinite(y).all():
            raise ValueError("Invalid command plan")
        s = np.asarray(state, np.float32).reshape(1, 2, 29)
        a = y * self.action_scale + self.action_offset
        delta = y[:, WRISTS].reshape(32, 2, 9) * self.wrist_scale
        r = matrix(s[..., 3:9]) @ matrix(delta[..., 3:] + IDENTITY)
        a[:, WRISTS] = np.concatenate((s[..., :3] + delta[..., :3], columns(r)), -1).reshape(32, 18)
        return a.astype(np.float32)


def split_target(target):
    """Separate a plan.command(i) into left/right camera-frame poses and SDK angles."""
    x = np.asarray(target)
    if x.shape != (58,) or not np.isfinite(x).all():
        raise ValueError("Need one finite 58D target")
    return {
        name: dict(position_m=a[:3].copy(), rotation=matrix(a[3:9]), finger_rad=a[9:].copy())
        for name, a in zip(("left", "right"), x.reshape(2, 29))
    }
