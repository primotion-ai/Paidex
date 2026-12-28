"""Yuheng-27B scoring interface."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from PIL import Image

from .progress import moments

MODEL = "Yuheng-27B/v1"


class KeyframeScorer(Protocol):
    def __call__(
        self,
        instruction: str,
        refs: Sequence[Image.Image],
        values: Sequence[float],
        queries: Sequence[Image.Image],
    ) -> np.ndarray:
        """Return p(keyframe | instruction, query, references) with shape [B, K]."""
        ...


class Yuheng27B:
    def __init__(self, weights, device="cuda:0"):
        from yuheng import Yuheng

        self.client = Yuheng("27b", weights_dir=weights, device=device, protocol="v1")

    def __call__(self, instruction, refs, values, queries):
        return probabilities(self.client, instruction, refs, values, queries)


def probabilities(model, instruction, refs, values, queries):
    """Return the query-by-keyframe probability matrix from one v1 forward pass."""
    if model.protocol != "v1" or model.model_key != "27b":
        raise ValueError("Expected Yuheng-27B v1")
    captured = []

    def observe(module, inputs, output):
        captured.append(output.detach().squeeze(-1).float().softmax(-1).cpu().numpy())

    handle = model.model.scorer.register_forward_hook(observe)
    try:
        expected = model.predict_progress(
            instruction=instruction,
            reference_images=refs,
            reference_progress=values,
            query_images=queries,
            batch_size=len(queries),
        )
    finally:
        handle.remove()
    if len(captured) != 1 or captured[0].shape != (len(queries), len(values)):
        raise RuntimeError("Keyframe probability shape mismatch")
    mean, _, _ = moments(captured[0], values)
    if not np.allclose(mean, expected, rtol=0, atol=2e-6):
        raise RuntimeError("Progress mean mismatch")
    return captured[0]
