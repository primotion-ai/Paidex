"""Resolve benchmark statistics for published weights and local training runs."""
from pathlib import Path


def statistics_path(checkpoint, adapter_file):
    checkpoint = Path(checkpoint)
    folder = checkpoint.parent if checkpoint.is_file() else checkpoint
    # Local fine-tunes can have their own fitted distribution.
    fitted = folder / "normalization.json"
    if fitted.is_file():
        return fitted
    return Path(adapter_file).with_name("normalization.json")
