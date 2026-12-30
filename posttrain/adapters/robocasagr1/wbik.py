"""GR1 bounded differential IK. Two world-frame grip sites share three torso axes.

Uses only the current robot observation and a 58-D target chunk. Posture damping
chooses a local solution near the learned posture in the redundant 17-D chain.
This is a kinematic solver, not a collision or dynamics controller.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import ACTIVE, CHAINS, HAND, camera, compact, rot, transform

ORDER = ("waist", "left", "right")
IQ = np.r_[26:29, 0:7, 13:20]
LO, HI = np.concatenate([CHAINS[k][2] for k in ORDER], axis=1)
# A larger penalty for torso motion, especially roll. Do not freeze any axis.
PENALTY = np.array([5.0, 10.0, 20.0] + [1.0] * 14)
FIXED, K, K2 = map(np.stack, zip(*(item for k in ORDER for item in CHAINS[k][0])))
AXIS = K[:, [2, 0, 1], [1, 2, 0]]
SIDES = (np.r_[:10], np.r_[:3, 10:17])
R_WEIGHT = 0.20


def linearize(q, goal):
    """12D spatial task residual and analytic geometric Jacobian w.r.t. 17 joints."""
    a = q[:, None, None]
    local = FIXED.copy()
    local[:, :3, :3] = FIXED[:, :3, :3] @ (np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K2)
    world = np.empty_like(local)
    cur = np.eye(4)
    for i in range(3):
        cur = world[i] = cur @ local[i]
    torso = cur @ CHAINS["waist"][1]
    now = np.empty((2, 4, 4))
    for h, key in enumerate(("left", "right")):
        cur = torso
        for i in range(3 + 7 * h, 10 + 7 * h):
            cur = world[i] = cur @ local[i]
        now[h] = cur @ CHAINS[key][1]
    axes = (world[:, :3, :3] @ AXIS[:, :, None])[..., 0]
    origins = world[:, :3, 3]
    delta = np.empty((2, 6))
    delta[:, :3] = goal[:, :3, 3] - now[:, :3, 3]
    delta[:, 3:] = (
        R_WEIGHT * Rotation.from_matrix(goal[:, :3, :3] @ now[:, :3, :3].transpose(0, 2, 1)).as_rotvec()
    )
    jac = np.zeros((12, 17))
    for h, ix in enumerate(SIDES):
        jac[6 * h : 6 * h + 3, ix] = np.cross(axes[ix], now[h, :3, 3] - origins[ix]).T
        jac[6 * h + 3 : 6 * h + 6, ix] = R_WEIGHT * axes[ix].T
    return delta.ravel(), jac


def step(seed, goal):
    # Damped least squares with an active set at joint limits and backtracking.
    q = seed.copy()
    e, j = linearize(q, goal)
    for _ in range(18):
        if np.max(np.abs(e)) < 1.0e-6:
            break
        reg = (0.0008 + min(0.012, 0.06 * np.linalg.norm(e))) ** 2 * PENALTY
        H = j.T @ j + np.diag(reg)
        b = j.T @ e
        dq = np.linalg.solve(H, b)
        fixed = np.zeros(17, bool)
        for _ in range(17):
            hit = ((q + dq < LO) | (q + dq > HI)) & ~fixed
            if not hit.any():
                break
            fixed |= hit
            dq[hit] = np.clip(q + dq, LO, HI)[hit] - q[hit]
            free = ~fixed
            if not free.any():
                break
            dq[free] = np.linalg.solve(
                H[np.ix_(free, free)], b[free] - H[np.ix_(free, fixed)] @ dq[fixed]
            )
        dq *= min(1.0, 0.15 / max(1.0e-12, abs(dq).max()))
        if abs(dq).max() < 1.0e-9:
            break
        for _ in range(6):
            trial = np.clip(q + dq, LO, HI)
            residual, J = linearize(trial, goal)
            if residual @ residual < e @ e:
                q, e, j = trial, residual, J
                break
            dq *= 0.5
        else:
            break
    return q


def solve(poses, state, prior):
    from .geometry import ARM_WAIST
    from .prior import seed_joints

    poses = np.asarray(poses)
    state = compact(state)
    if (
        state.shape != (29,)
        or poses.ndim != 2
        or poses.shape[1] != 58
        or not np.isfinite(poses[:, ACTIVE]).all()
    ):
        raise ValueError("Expected [T,58] finite active targets and one measured GR1 state")
    world_from_optical = camera(state)
    goals = []
    out = np.empty((len(poses), 29))
    limits = np.array([1.5] * 4 + [3.0, 3.0])
    for h in range(2):
        k = 29 * h
        goals.append(world_from_optical @ transform(poses[:, k : k + 3], rot(poses[:, k + 3 : k + 9])))
        out[:, 13 * h + 7 : 13 * h + 13] = np.clip(poses[:, HAND + k], -limits, limits)
    out[:, ARM_WAIST] = seed_joints(state, poses, world_from_optical, prior)
    for i, goal in enumerate(np.stack(goals, axis=1)):
        q = step(np.clip(out[i, IQ], LO, HI), goal)
        out[i, IQ] = q
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite whole-body IK")
    return out
