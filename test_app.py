import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from PIL import Image

import app
import generation


class SiteRendererTests(unittest.TestCase):
    def test_lightweight_dashboard_without_studio(self):
        with patch.object(app.service, "trigger"):
            client = TestClient(app.application)
            self.assertEqual(client.get("/").status_code, 200)
            self.assertEqual(client.get("/studio").status_code, 404)

    def test_site_dispatches_to_only_sdxl_batch(self):
        with patch.object(generation, "generate_stickers", return_value=iter([])) as batch:
            list(app.service.images_for([{"subject": "tower", "url": "https://example.org/story"}]))
            self.assertEqual(batch.call_args.args[0][0][0], "tower")

    def test_dashboard_shutdown_waits_for_refresh(self):
        with patch.object(app.service.mirror, "restore"), patch.object(app.service, "trigger"), \
                patch.object(app.service, "wait") as wait:
            with TestClient(app.application):
                wait.assert_not_called()
            wait.assert_called_once_with()

    def test_closing_suspended_production_batch_releases_renderer(self):
        import sdxl_renderer
        import stickers
        image = Image.new("RGB", (8, 8))
        with patch.object(sdxl_renderer, "reference_embedding"), patch.object(sdxl_renderer, "load_sdxl_renderer"), \
                patch.object(sdxl_renderer, "release") as release, \
                patch.object(stickers, "generate_sticker", return_value=(image, image)), \
                patch("torch.set_num_threads"), patch("torch.get_num_interop_threads", return_value=2):
            images = generation.generate_stickers([("tower", 42)])
            list(zip(["tower"], images))
            release.assert_not_called()
            images.close()
            release.assert_called_once_with()

    def test_batch_loads_once_and_uses_validated_four_step_path(self):
        import sdxl_renderer
        import stickers
        image = Image.new("RGB", (8, 8))
        with patch.object(sdxl_renderer, "reference_embedding"), patch.object(sdxl_renderer, "load_sdxl_renderer") as load, patch.object(sdxl_renderer, "release") as release, patch.object(stickers, "generate_sticker", return_value=(image, image)) as sticker, patch("torch.set_num_threads"), patch("torch.get_num_interop_threads", return_value=2):
            result = list(generation.generate_stickers([("tower", 42), ("telescope", 246)]))
            self.assertEqual(len(result), 2)
            load.assert_called_once()
            self.assertEqual(sticker.call_args.kwargs["steps"], 4)
            self.assertEqual(sticker.call_args.kwargs["guidance"], 2.0)
            release.assert_called_once()

    def test_empty_and_invalid_subjects(self):
        self.assertEqual(list(generation.generate_stickers([])), [])
        with self.assertRaises(ValueError):
            list(generation.generate_stickers([(" ", 42)]))

    def test_inference_error_releases_renderer(self):
        import sdxl_renderer
        import stickers
        with patch.object(sdxl_renderer, "reference_embedding"), patch.object(sdxl_renderer, "load_sdxl_renderer"), patch.object(sdxl_renderer, "release") as release, patch.object(stickers, "generate_sticker", side_effect=RuntimeError("failed")), patch("torch.set_num_threads"), patch("torch.get_num_interop_threads", return_value=2):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                list(generation.generate_stickers([("tower", 42)]))
            release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
