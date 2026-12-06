from pathlib import Path
import tempfile
import unittest

from accelerate import init_empty_weights
from safetensors.torch import save_file
import torch

from sdxl_renderer import stream_float32_model


class StreamingWeightsTests(unittest.TestCase):
    def test_integer_buffers_preserve_dtype(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "weights.safetensors"
            save_file({"weight": torch.ones((2, 3), dtype=torch.float16), "positions": torch.arange(3)}, path)
            with init_empty_weights():
                model = torch.nn.Linear(3, 2, bias=False)
                model.register_buffer("positions", torch.zeros(3, dtype=torch.int64))
            model = stream_float32_model(model, path)
            self.assertEqual(model.positions.dtype, torch.int64)
            self.assertEqual(model.positions.tolist(), [0, 1, 2])

    def test_streaming_fp16_to_float32(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "weights.safetensors"
            save_file({"weight": torch.ones((2, 3), dtype=torch.float16), "bias": torch.zeros(2, dtype=torch.float16)}, path)
            with init_empty_weights():
                model = torch.nn.Linear(3, 2)
            model = stream_float32_model(model, path)
            self.assertEqual(model.weight.dtype, torch.float32)
            self.assertEqual(model(torch.ones(1, 3)).tolist(), [[3.0, 3.0]])

    def test_incomplete_weights_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "weights.safetensors"
            save_file({"weight": torch.ones((2, 3), dtype=torch.float16)}, path)
            with init_empty_weights():
                model = torch.nn.Linear(3, 2)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                stream_float32_model(model, path)


if __name__ == "__main__":
    unittest.main()
