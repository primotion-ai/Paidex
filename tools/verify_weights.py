"""Inspect only the published model files and optionally stream their digests."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

COUNTS = {"dexjoco2":1134, "2b":932, "4b":1134, "9b":1170, "rvq":904, "bench2dex":1138, "handson":1134, "dexjoco-x":1194}


def verify(p, count):
    with p.open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        if length > 16 << 20:
            raise ValueError("Unexpected header length")
        tensors = json.loads(f.read(length))
    if p.parent.name == "dexjoco2" and tensors.pop("__metadata__", None) != {"update": "60000"}:
        raise ValueError("Expected the DexJoCo2 60k checkpoint")
    if len(tensors) != count or "__metadata__" in tensors:
        raise ValueError(f"{p} has unexpected metadata or tensor count")
    pos = 0
    for name, tensor in sorted(tensors.items(), key=lambda item: item[1]["data_offsets"]):
        if any(word in name.lower() for word in ("step", "checkpoint", "optimizer", "scheduler", "rng_state", "/", "cluster_size", "embed_avg")):
            raise ValueError("Unexpected tensor " + name)
        size = {"BF16":2, "F32":4}[tensor["dtype"]]
        for dim in tensor["shape"]:
            size *= dim
        if tensor["data_offsets"] != [pos, pos+size]:
            raise ValueError(f"Bad offsets for {name}")
        pos += size
    if pos + length + 8 != p.stat().st_size:
        raise ValueError(f"Incorrect file length for {p}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("weights"))
    parser.add_argument("--sha256", action="store_true")
    args = parser.parse_args()
    sums = Path(__file__).with_name("SHA256SUMS").read_text().splitlines()
    for line in sums:
        expected, name = line.split()
        path = args.root / name
        if name == "dexjoco2/normalization.json":
            stats = json.loads(path.read_text())
            if (stats["layout"]["id"] != "paidex_optical_sharpa22_bench_core_v1"
                    or stats["episodes"] != 1800 or stats["fit_split"] != "train"):
                raise ValueError("Unexpected DexJoCo2 normalization statistics")
        else:
            verify(path, COUNTS[path.parent.name])
        if args.sha256:
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError("Checksum mismatch for " + name)
        print(name, "OK")
