"""The two benchmark checkpoints can be installed as a single model file."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from posttrain.adapters.checkpoint_stats import statistics_path
from posttrain.adapters.dexjoco2 import bridge as dex
from posttrain.adapters.robocasagr1 import bridge as gr1


class CheckpointStats(unittest.TestCase):
    def test_published_models(self):
        cases = [
            (dex, dex.Norm, "dd46a1c366aaae2d98dbb7430520df1c54032c37c8a0b25a8e640724dffbaf91"),
            (gr1, gr1.Stats, "80bd2d8663ff8d0a0477b679fb3591858c37f6499c94ded09278dd8d02d3b9d7"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model.safetensors"
            model.touch()
            for adapter, codec, expected in cases:
                path = statistics_path(root, adapter.__file__)
                self.assertEqual(statistics_path(model, adapter.__file__), path)
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
                codec(json.loads(path.read_text()))

    def test_local_training_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            fitted = Path(tmp) / "normalization.json"
            fitted.write_text("{}")
            for adapter in (dex, gr1):
                self.assertEqual(statistics_path(tmp, adapter.__file__), fitted)
