"""Paidex single-head reward-weighted flow matching."""

import torch
from torch import nn


def weighted_flow(velocity, target, mask, weights):
    """Mean over segments of weight * MSE over valid action coordinates."""
    if not (
        velocity.shape == target.shape == mask.shape
        and velocity.ndim == 3
        and mask.dtype == torch.bool
        and weights.shape == (len(velocity),)
    ):
        raise ValueError("Expected aligned [B,H,D] arrays and [B] weights")
    if not (torch.isfinite(weights).all() and (weights > 0).all() and mask.flatten(1).any(1).all()):
        raise ValueError("Every segment needs valid targets and a finite positive weight")
    from posttrain.models.losses import masked_mse

    return masked_mse(velocity, target, mask, weights.detach().float())


class PolicyUpdate(nn.Module):
    """One flow draw per observation, following Paidex's pi05_noise_beta schedule."""

    def __init__(self, policy):
        super().__init__()
        self.policy = policy
        if (
            policy.action_dim != 58
            or policy.horizon != 32
            or policy.head_prediction
            or not policy.use_state
            or policy.head_motion_conditioning
            or policy.action_flow_schedule != "pi05_noise_beta"
            or policy.flow_repeats != 1
        ):
            raise ValueError("Expected state-conditioned 58D Paidex flow policy")

    def forward(self, conditioned, state, action, action_mask, segment_weights):
        p = self.policy
        if action.shape[1:] != (32, 58) or state.shape != (len(action), 58):
            raise ValueError("Expected state [B,58] and actions [B,32,58]")
        if not torch.isfinite(state).all() or not torch.isfinite(action).all():
            raise ValueError("Nonfinite training input")
        p.route(None, state)
        prefix = p.add_vlm_state(conditioned, state)
        _, memory = p.encode_prefix(prefix)
        visible = p.action_prefix_mask(prefix)
        noise = torch.randn_like(action) * action_mask
        beta = torch.distributions.Beta(1.5, 1.0).sample((len(action),))
        time = (1 - (0.001 + 0.999 * beta)).to(action)
        t = time[:, None, None]
        noisy = ((1 - t) * noise + t * action) * action_mask
        velocity = p.action_head(noisy, state, time, memory, visible, action_mask)
        return {"loss": weighted_flow(velocity, action - noise, action_mask, segment_weights)}
