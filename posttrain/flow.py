from collections.abc import Mapping

import torch


def integrate(noise, mask, steps, velocity):
    """Euler integration in the noise-to-action direction with masked slots."""
    if steps < 1:
        raise ValueError("flow_steps must be positive")
    x = noise * mask
    for i in range(steps):
        t = x.new_full((len(x),), i / steps)
        x = (x + velocity(x, t) / steps) * mask
    if not torch.isfinite(x).all():
        raise FloatingPointError("Nonfinite prediction")
    return x


@torch.inference_mode()
def predict_chunk(model, collator, sample, state, mask, device, steps, **routing):
    """Encode one observation and sample a masked action chunk in policy coordinates."""
    prefix = move(collator.encode([sample], "conditioned"), device)
    state = torch.as_tensor(state, device=device).unsqueeze(0)
    mask = torch.as_tensor(mask, device=device).unsqueeze(0)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        actions = model.predict_actions(prefix, state, action_mask=mask, steps=steps, **routing)
    return actions[0].float().cpu().numpy()


def move(x, device):
    if isinstance(x, Mapping):
        return {k: move(v, device) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return type(x)(move(v, device) for v in x)
    if torch.is_tensor(x):
        return x.to(device, non_blocking=True)
    return x
