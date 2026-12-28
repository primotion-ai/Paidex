"""CPU-only preparation. No rendered videos are copied or rewritten."""

import fcntl
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from .codec import LAYOUT, WIDTH, dual, encode, layout, rel, slots
from .optical import episode_cameras


def read_table(path, cols=None):
    import pyarrow.parquet as pq

    return pq.ParquetFile(path, pre_buffer=False).read(columns=cols, use_threads=False)


def build(d, out):
    root = Path(d["data_root"])
    tasks = []
    rows = []
    total = 0
    for group in d["groups"]:
        sources = sorted((root / group).glob("*/meta/info.json"))
        if len(sources) != 18:
            raise ValueError(("Missing task(s)", group, len(sources)))
        for file in sources:
            p = file.parent.parent
            task = p.name
            both = dual(task)
            if d.get("task") and d["task"] != task:
                continue
            info = json.loads(file.read_text())
            assert (
                info["splits"] == {"train": "0:100"}
                and info["total_episodes"] == 100
                and info["fps"] == 30
            )
            ft = info["features"]
            names = ft["action"]["names"]
            assert names == ft["observation.state"]["names"] and len(names) == 62
            for i, side in enumerate(["right", "left"]):
                assert all(k.startswith(side + ".") for k in names[i * 31 : (i + 1) * 31])
                assert names[i * 31 + 22 : (i + 1) * 31] == [
                    side + ".wrist_" + j for j in ["x", "y", "z"] + ["rot6d_" + str(a) for a in range(6)]
                ]
            ep = []
            for f in sorted((p / "meta/episodes").glob("*/*.parquet")):
                t = read_table(f)
                ep.extend(
                    t.select([k for k in t.column_names if not k.startswith("stats/")]).to_pylist()
                )
            ep.sort(key=lambda a: a["episode_index"])
            assert [a["episode_index"] for a in ep] == list(range(100))
            n = info["total_frames"]
            tasks.append((p, n, task, both, ep, info, group))
            total += n
    if not tasks:
        raise ValueError("No selected tasks")
    arrays = [
        np.lib.format.open_memmap(out / f, "w+", dtype="f", shape=(total, 2, WIDTH))
        for f in ["frames.npy", "randomized.npy"]
    ]
    offset = 0
    valid = np.zeros((total, 2), bool)
    end = np.zeros(total, np.int64)
    for p, n, task, both, episodes, info, group in tasks:
        report = json.loads((p / "provenance/conversion_report.json").read_text())
        assert report["passed"] and "Midpoint" in report["frame_definition"]
        expected = (
            ["thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_IP"]
            + [
                f"{finger}_{joint}"
                for finger in ["index", "middle", "ring", "pinky"]
                for joint in ["MCP_AA", "MCP_FE", "PIP", "DIP"]
            ]
            + ["pinky_CMC", "thumb_MCP_AA"]
        )
        for i, side in enumerate(["right", "left"]):
            assert info["features"]["action"]["names"][i * 31 : i * 31 + 22] == [
                side + "." + side + "_" + k for k in expected
            ]
        tables = [
            read_table(f, ["index", "episode_index", "frame_index", "observation.state", "action"])
            for f in sorted((p / "data").glob("*/*.parquet"))
        ]

        def col(k, tables=tables):
            return np.concatenate(
                [t[k].combine_chunks().flatten().to_numpy().reshape(len(t), -1) for t in tables]
            )

        native = [col(k) for k in ["observation.state", "action"]]
        if not both:
            assert np.max(np.ptp(native[1][:, 31:], axis=0)) < 0.001
        for k, expected in [
            ("index", np.arange(n)),
            ("episode_index", np.repeat(np.arange(100), [e["length"] for e in episodes])),
            ("frame_index", np.concatenate([np.arange(e["length"]) for e in episodes])),
        ]:
            assert np.array_equal(np.concatenate([t[k].to_numpy() for t in tables]), expected)
        valid[offset : offset + n] = [both, True]
        pos = 0
        for e in episodes:
            length = e["length"]
            assert (
                e["dataset_from_index"] == pos and e["dataset_to_index"] == pos + length and length > 0
            )
            cams = episode_cameras(p, task, e, report["converted"][e["episode_index"]])
            for view, arr in enumerate(arrays):
                T = cams["randomized" if view and "randomized" in cams else "standard"][
                    "native_from_optical"
                ]
                for j, raw in enumerate(native):
                    arr[offset + pos : offset + pos + length, j] = encode(
                        raw[pos : pos + length], both, T
                    )
            streams = {}
            for key, ft in info["features"].items():
                if not key.startswith("observation.images.") or "tactile" in key:
                    continue
                pref = "videos/" + key + "/"
                path = p / info["video_path"].format(
                    video_key=key, chunk_index=e[pref + "chunk_index"], file_index=e[pref + "file_index"]
                )
                i = round(e[pref + "from_timestamp"] * 30)
                assert path.is_file() and round(e[pref + "to_timestamp"] * 30) - i == length
                streams[key.split(".")[-1]] = [str(path.relative_to(root)), i]
            assert e["tasks"][0].strip()
            rows.append(
                {
                    "task": task,
                    "group": group,
                    "episode": e["episode_index"],
                    "frames": length,
                    "offset": offset + pos,
                    "bimanual": both,
                    "prompt": e["tasks"][0],
                    "streams": streams,
                    "calibration": cams,
                }
            )
            end[offset + pos : offset + pos + length] = offset + pos + length
            pos += length
        assert pos == n
        print(group, task, n, both, flush=True)
        offset += n
    for arr in arrays:
        arr.flush()
    with (out / "train.jsonl").open("w") as f:
        for r in rows:
            print(json.dumps(r, separators=(",", ":")), file=f)
    stats = {
        "version": d["version"],
        "fit_split": "train",
        "fit_frames": total,
        "episodes": len(rows),
        "groups": d["groups"],
        "layout": layout(),
        "rgb_source": d["rgb_source"],
        "format": "ego optical: XYZ, rot6d columns, absolute fingers",
        "valid_frames": valid.sum(0).tolist(),
    }
    if d.get("task"):
        stats["task"] = d["task"]
    for j, name in enumerate(["state", "action"]):
        lo = -np.ones(WIDTH)
        hi = np.ones(WIDTH)
        for h in range(2):
            keys = list(range(29 * h, 29 * h + 9)) + slots(h)[0]
            for k in keys:
                use = arrays if k < 29 * h + 9 else arrays[:1]
                values = np.concatenate([arr[:, j, k][valid[:, h]] for arr in use])
                lo[k], hi[k] = np.quantile(values, [0.01, 0.99])
        for k, a in [
            ("offset", (lo + hi) / 2),
            ("scale", np.maximum((hi - lo) / 2, 1.0e-6)),
            ("q01", lo),
            ("q99", hi),
        ]:
            stats[name + "_" + k] = a.tolist()
    ids = np.sort(np.random.default_rng(42).choice(total, min(240000, total), replace=False))
    w = np.empty((len(ids) * len(arrays), 32, 2, 4), dtype="f")
    for vi, numeric in enumerate(arrays):
        for i in range(0, len(ids), 4096):
            a = ids[i : i + 4096]
            idx = a[:, None] + np.arange(32)
            ok = idx < end[a, None]
            u = rel(numeric[np.minimum(idx, end[a, None] - 1), 1], numeric[a, 0])
            z = np.concatenate([abs(u[..., :3]), abs(u[..., 3:9]).max(-1, keepdims=True)], -1)
            w[vi * len(ids) + i : vi * len(ids) + i + len(a)] = np.where(
                (ok[..., None] & valid[a, None, :])[..., None], z, np.nan
            )
    q = np.ones((32, 2, 4))
    for h in (0, 1):
        if valid[:, h].any():
            q[:, h] = np.maximum(np.nanquantile(w[:, :, h], 0.99, axis=0), 0.001)
    scale = np.concatenate([q[..., :3], np.repeat(q[..., 3:4], 6, axis=-1)], -1)
    stats["wrist_stepwise"] = {
        "scale": scale.tolist(),
        "valid_counts": np.isfinite(w[..., 0]).sum(0).tolist(),
        "seed": 42,
        "sample_windows": len(ids),
        "views_per_window": len(arrays),
        "clip": 2.0,
        "rotation": "R0.T @ Rt - I",
        "xyz": "p_t - p0",
    }
    (out / "normalization.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    summary = {
        "status": "ready",
        "layout": LAYOUT,
        "rgb_source": d["rgb_source"],
        "version": d["version"],
        "groups": d["groups"],
        "tasks": len({r["task"] for r in rows}),
        "episodes": len(rows),
        "windows": total,
        "dual_episodes": sum(r["bimanual"] for r in rows),
        "single_episodes": sum(not r["bimanual"] for r in rows),
        "fps": 30,
        "horizon": 32,
        "hashes": {
            f: hashlib.sha256((out / f).read_bytes()).hexdigest()
            for f in ("normalization.json", "train.jsonl")
        },
    }
    if d.get("task"):
        summary["task"] = d["task"]
    (out / "ready.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


def prepare(cfg):
    target = Path(cfg["manifest_dir"])
    target.parent.mkdir(exist_ok=True, parents=True)
    with open(target.parent / (target.name + ".lock"), "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        if target.exists():
            status = json.loads((target / "ready.json").read_text())
            if (
                status.get("layout") != LAYOUT
                or status.get("rgb_source") != cfg["data"]["rgb_source"]
                or status.get("task") != cfg["data"].get("task")
                or status["groups"] != cfg["data"]["groups"]
                or status["version"] != cfg["data"]["version"]
            ):
                raise RuntimeError("Use a separate manifest_dir")
            print("Existing manifest", status)
            return
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            stage = Path(tmp) / "new"
            stage.mkdir()
            build(cfg["data"], stage)
            stage.rename(target)
