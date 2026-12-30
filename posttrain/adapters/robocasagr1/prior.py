"""Supervised joint prior given measured posture and robot-frame wrist targets."""

import numpy as np
import torch
from torch import nn

from . import geometry as g


def make():
    return nn.Sequential(
        nn.Linear(17 + 18 + 18 + 1, 256),
        nn.SiLU(),
        nn.Linear(256, 256),
        nn.SiLU(),
        nn.Linear(256, 256),
        nn.SiLU(),
        nn.Linear(256, 17),
    )


def features(q, initial, targets, k):
    return np.concatenate([q, initial, targets - initial, np.reshape(k, (-1, 1)) / 32], axis=-1).astype(
        "f"
    )


PREFIX = "ik_prior."


def load_prior(weights):
    data = {key[len(PREFIX) :]: weights.pop(key) for key in list(weights) if key.startswith(PREFIX)}
    if not data:
        raise ValueError("Missing GR-1 prior. Use the combined checkpoint or run train_prior first.")
    with torch.random.fork_rng(devices=[]):
        model = make()
    mu, sig, scale = [data.pop(k) for k in ("mu", "sigma", "scale")]
    model.load_state_dict(data, strict=True)
    if (
        mu.shape != (54,)
        or sig.shape != (54,)
        or scale.shape != (17,)
        or not (sig > 0).all()
        or not (scale > 0).all()
    ):
        raise ValueError("Invalid GR-1 prior statistics")
    return model.eval(), mu, sig, scale


@torch.no_grad()
def seed_joints(q, poses, T, prior_params, radius=0.025):
    """Predict all steps from the same measured state. Suppress drift near a hold."""
    native = g.ARM_WAIST
    model, mu, sig, scale = prior_params
    world = g.in_camera(poses, g.inverse(T))
    base = g.encode(q, np.eye(4))[g.WRIST]
    b = len(poses)
    x = features(
        np.tile(q[native], (b, 1)),
        np.tile(base, (b, 1)),
        world[:, g.WRIST],
        np.arange(1, b + 1, dtype=np.float32),
    )
    pred = q[native] + (model((torch.from_numpy(x) - mu) / sig) * scale).numpy()
    # Suppress unconstrained null-space motion near a hold command.
    diff = world[:, g.WRIST].reshape(b, 2, 9) - base.reshape(1, 2, 9)
    mag2 = np.sum(diff[:, :, :3] ** 2, axis=(1, 2)) + 0.02 * np.sum(diff[:, :, 3:] ** 2, axis=(1, 2))
    alpha = -np.expm1(-mag2[:, None] / (radius * radius))
    pred = q[native] + alpha * (pred - q[native])
    return pred
