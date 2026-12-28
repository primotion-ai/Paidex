"""Convert one synchronized, calibrated two-hand recording to the training interface."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from .codec import VIEWS, columns, matrix
from .episodes import manifest
from .progress import segments


def join_hands(*, left, right):
    """Pack calibrated camera-frame palm poses and signed SDK finger radians, left first."""
    out = []
    for hand in (left, right):
        p, r, q = [
            np.asarray(hand[k], dtype=np.float32) for k in ("position_m", "rotation", "finger_rad")
        ]
        if (
            p.shape != (3,)
            or r.shape != (3, 3)
            or q.shape != (20,)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(r), 1.0, atol=1e-4)
        ):
            raise ValueError("Invalid palm pose or finger dimensions")
        out.extend((p, columns(r), q))
    result = np.concatenate(out)
    if not np.isfinite(result).all():
        raise ValueError("Invalid measured state or command")
    return result


def pack(root, name, recording):
    """One observation before each executed command and one real final observation."""
    root = Path(root)
    row = manifest(root)[name]
    destination = root / name
    if destination.exists():
        raise FileExistsError(destination)
    if not row["success"]:
        raise ValueError("Expected a successful episode")
    state = np.asarray(recording["state"], dtype=np.float32)
    action = np.asarray(recording["action"], dtype=np.float32)
    n = len(action)
    if n < 1 or state.shape != (n + 1, 58) or action.shape != (n, 58):
        raise ValueError("Expected N+1 measured states, N executed commands and 58 coordinates")
    for x in (state, action):
        if not np.isfinite(x).all():
            raise ValueError("Invalid state or target")
        matrix(x.reshape(-1, 2, 29)[..., 3:9])
    if row["kind"] == "correction":
        list(segments(row, n))
    if row["kind"] == "demo" and "keyframes" in row and row["keyframes"][-1][0] != n:
        raise ValueError("Terminal reference index mismatch")
    with tempfile.TemporaryDirectory(dir=root) as folder:
        path = Path(folder) / "episode"
        path.mkdir()
        np.save(path / "state.npy", state)
        np.save(path / "action.npy", action)
        cache = np.lib.format.open_memmap(
            path / "im448.npy", mode="w+", dtype="uint8", shape=(n + 1, 3, 448, 448, 3)
        )
        for i, key in enumerate(VIEWS):
            frames = recording[key]
            if (
                frames.dtype != np.uint8
                or frames.ndim != 4
                or frames.shape[0] != n + 1
                or frames.shape[-1] != 3
            ):
                raise ValueError(f"{key}: incomplete or invalid HWC RGB observation stream")
            for t, x in enumerate(frames):
                cache[t, i] = np.asarray(
                    Image.fromarray(x).resize((448, 448), Image.Resampling.BICUBIC)
                )
        cache.flush()
        del cache
        path.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as arrays:
        print(pack(args.data, args.id, arrays))


if __name__ == "__main__":
    main()
