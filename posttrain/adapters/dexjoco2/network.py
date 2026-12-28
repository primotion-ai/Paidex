"""Strict 4B initialization. Reuse pretrained anatomical slots without tying weights."""

from pathlib import Path

import torch
from accelerate import init_empty_weights
from safetensors.torch import load_file

from ...factory import build_policy
from .codec import EXTRA_SOURCES, WIDTH


def indices():
    # Preserve pretrained slots exactly. Seed each extra joint from a related joint
    # on its own side. index_select creates independently trainable rows/columns.
    return list(range(58)) + list(EXTRA_SOURCES)


def adapt(state, bins):
    ix = torch.tensor(indices())
    assert ix.numel() == WIDTH
    for k in [
        "action_head.state_in.0.weight",
        "action_head.action_in.0.weight",
        "discrete_state.0.weight",
        "vlm_state_projector.0.weight",
    ]:
        assert state[k].shape[1] == (67 if k == "action_head.action_in.0.weight" else 58)
        state[k] = state[k].index_select(1, ix)
    assert state["action_head.action_out.2.weight"].shape == (67, 67)
    state["action_head.action_out.2.weight"] = state["action_head.action_out.2.weight"].index_select(
        0, ix
    )
    expanded = (ix[:, None] * bins + torch.arange(bins)).flatten()
    for suffix in ("weight", "bias"):
        k = "discrete_out." + suffix
        assert state[k].shape[0] == 67 * bins
        state[k] = state[k].index_select(0, expanded)
    return state


def network(cfg, device, checkpoint=None):
    mc = dict(cfg["model"])
    if torch.device(device).type == "cpu":
        mc.update(linear_attention_impl="torch", causal_conv_impl="torch", compile_backbone_norms=False)
    source = Path(checkpoint or cfg["initial_checkpoint"])
    if source.is_dir():
        source = source / "model.safetensors"
    with init_empty_weights():
        net = build_policy(mc, cfg["training"])
        net.action_head.action_out = torch.nn.Sequential(
            torch.nn.Linear(mc["mot_width"], 67, bias=False),
            torch.nn.GELU(approximate="tanh"),
            torch.nn.Linear(67, WIDTH, bias=False),
        )
    weights = load_file(str(source), device="cpu")
    if checkpoint is None:
        weights = adapt(weights, mc["bins"])
    net.load_state_dict(weights, strict=True, assign=True)
    net.backbone.tie_weights()
    if any(p.is_meta for p in net.parameters()):
        raise RuntimeError("Unresolved weight")
    if checkpoint is None:
        from ...training.activation_checkpointing import configure_qwen_checkpointing

        configure_qwen_checkpointing(net.backbone, cfg["training"])
        net.action_head.checkpoint_layers = cfg["training"]["checkpoint_action_layers"]
    return net.to(device)
