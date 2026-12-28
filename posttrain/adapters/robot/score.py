"""Offline Yuheng-27B inference. Score each unique endpoint once."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .episodes import Episode, manifest, references, write_json
from .progress import endpoints, moments, segments
from .yuheng_api import MODEL, KeyframeScorer, Yuheng27B


def score(root, output, scorer: KeyframeScorer, batch_size=1):
    root, output = Path(root), Path(output)
    if batch_size < 1:
        raise ValueError("Expected batch_size > 0")
    rows = manifest(root)
    refs = {}
    for name, row in rows.items():
        if row["kind"] == "demo" or not row["success"]:
            continue
        episode = Episode(root, row)
        ticks = endpoints(list(segments(row, episode.end)))
        if not ticks:
            continue
        ref = row["reference"]
        if ref not in refs:
            demo, indices, values = references(row, rows, root)
            refs[ref] = (
                [Image.fromarray(demo.rgb[i, 0]) for i in indices],
                values,
                demo.identity(),
            )
        images, values, identity = refs[ref]
        if identity["row"]["task"] != row["task"]:
            raise ValueError("Reference task mismatch")
        header = dict(model=MODEL, reference=identity, source=episode.identity(), ticks=ticks)
        dest = output / (name + ".json")
        if dest.exists():
            prior = json.loads(dest.read_bytes())
            if all(prior[k] == v for k, v in header.items()):
                moments(prior["probabilities"], values)
                if len(prior["probabilities"]) == len(ticks):
                    continue
            raise ValueError(f"Score metadata mismatch at {dest}")
        probs = []
        for start in range(0, len(ticks), batch_size):
            queries = [
                Image.fromarray(episode.rgb[i, 0]) for i in ticks[start : start + batch_size]
            ]
            batch = np.asarray(scorer(row["instruction"], images, values, queries), dtype=float)
            if batch.shape != (len(queries), len(values)):
                raise ValueError("Expected [queries, keyframes] probabilities")
            probs.extend(batch.tolist())
        p, sigma, phi = moments(probs, values)
        write_json(
            dest,
            dict(
                header,
                probabilities=probs,
                progress=p.tolist(),
                sigma=sigma.tolist(),
                phi=phi.tolist(),
            ),
        )
        print(f"{name}: scored {len(ticks)} observations", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    scorer = Yuheng27B(args.weights, args.device)
    score(args.data, args.output, scorer, args.batch_size)


if __name__ == "__main__":
    main()
