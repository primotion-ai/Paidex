"""Paidex §2.3. Progress-based credit assignment in control steps."""

import math
from dataclasses import dataclass

import numpy as np

STRIDE = 8
EXPERT_STEPS = 16
AUTO_STEPS = 24
LAMBDA = 0.5
DELTA = 0.008
W0 = 1.0
ALPHA = 4.0
W_MAX = 1.7


def potential(progress, sigma):
    """Uncertainty-adjusted progress Φ = P − λσ."""
    p, s = np.broadcast_arrays(np.asarray(progress, float), np.asarray(sigma, float))
    if not (np.isfinite(p).all() and np.isfinite(s).all() and (s >= 0).all()):
        raise ValueError("Expected finite progress and nonnegative uncertainty")
    return p - LAMBDA * s


def moments(probabilities, anchors):
    """Population standard deviation over the same reference values as the mean."""
    probs, anchors = np.asarray(probabilities, float), np.asarray(anchors, float)
    if (
        anchors.ndim != 1
        or not 2 <= len(anchors) <= 11
        or anchors[0] != 0
        or anchors[-1] != 1
        or not (np.diff(anchors) > 0).all()
    ):
        raise ValueError("Expected increasing references spanning [0, 1]")
    if (
        probs.ndim != 2
        or probs.shape[1] != len(anchors)
        or not (probs >= 0).all()
        or not np.allclose(probs.sum(1), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("Expected one probability distribution per query")
    probs = probs / probs.sum(1, keepdims=True)
    mean = probs @ anchors
    sigma = np.sqrt((probs * (anchors - mean[:, None]) ** 2).sum(1))
    return mean, sigma, potential(mean, sigma)


def weight(gain):
    if not math.isfinite(gain):
        raise ValueError("Nonfinite gain")
    if gain < DELTA:
        return None
    return min(W_MAX, W0 + ALPHA * gain)


@dataclass(frozen=True)
class Segment:
    start: int
    end: int
    hands: str

    @property
    def steps(self):
        return self.end - self.start


def segments(row, n):
    """Generate autonomous windows and windows within each expert interval."""
    if row["success"] is not True:
        return
    if row["kind"] == "auto":
        for t in range(0, n, STRIDE):
            yield Segment(t, min(t + AUTO_STEPS, n), "both")
    elif row["kind"] == "correction":
        last = 0
        if not row.get("intervals"):
            raise ValueError("Corrections need reviewed contiguous expert intervals")
        for start, stop, hands in row["intervals"]:
            if not (
                type(start) is int
                and type(stop) is int
                and last <= start < stop <= n
                and hands in ("both", "left", "right")
            ):
                raise ValueError("Invalid or overlapping expert intervals")
            for t in range(start, stop - EXPERT_STEPS + 1, STRIDE):
                yield Segment(t, t + EXPERT_STEPS, hands)
            last = stop
    else:
        raise ValueError("Expected an autonomous or corrected rollout")


def endpoints(candidates):
    return sorted({t for x in candidates for t in (x.start, x.end)})


def select(row, candidates, scores, anchors):
    """Select successful segments by endpoint gain and assign their loss weights."""
    if row["success"] is not True:
        return []
    ticks = endpoints(candidates)
    if scores["ticks"] != ticks or len(scores["probabilities"]) != len(ticks):
        raise ValueError("Score endpoint mismatch")
    if not ticks:
        return []
    _, _, phi = moments(scores["probabilities"], anchors)
    curve = dict(zip(ticks, phi))
    selected = []
    for seg in candidates:
        gain = float(curve[seg.end] - curve[seg.start])
        w = weight(gain)
        if w is not None:
            selected.append(
                dict(
                    episode=row["id"],
                    start=seg.start,
                    end=seg.end,
                    hands=seg.hands,
                    gain=gain,
                    weight=w,
                )
            )
    return selected
