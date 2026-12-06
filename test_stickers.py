import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import stickers


class StickerTests(unittest.TestCase):
    def test_mask_is_seeded_opaque_inside_and_white_outside(self):
        source = Image.new("RGB", (512, 512), "teal")
        white, rgba = stickers.organic_edge(source, 42)
        again, _ = stickers.organic_edge(source, 42)
        different, _ = stickers.organic_edge(source, 43)
        self.assertEqual(white.tobytes(), again.tobytes())
        self.assertNotEqual(white.tobytes(), different.tobytes())
        self.assertEqual(white.getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(rgba.getpixel((0, 0))[3], 0)
        self.assertEqual(rgba.getpixel((256, 256))[3], 255)
        self.assertTrue(np.any((np.asarray(rgba)[:, :, 3] > 0) & (np.asarray(rgba)[:, :, 3] < 255)))
        self.assertEqual(source.getpixel((0, 0)), (0, 128, 128))

    def test_empty_subject(self):
        with self.assertRaises(ValueError):
            stickers.generate_sticker(" ")

    def test_cleanup_removes_detached_islands_and_fills_only_small_holes(self):
        values = np.zeros((128, 128), dtype=np.uint8)
        values[25:105, 30:100] = 255
        values[10:40, 60:70] = 255
        values[4:7, 4:7] = 255
        values[111:119, 110:120] = 255
        values[60, 60] = 0
        values[70:80, 70:80] = 0
        values[40:80, 29] = 80
        cleaned = np.asarray(stickers.clean_alpha(Image.fromarray(values)))
        self.assertEqual(cleaned[5, 5], 0)
        self.assertEqual(cleaned[115, 115], 0)
        self.assertEqual(cleaned[60, 60], 255)
        self.assertEqual(cleaned[75, 75], 0)
        self.assertEqual(cleaned[15, 65], 255)
        self.assertEqual(cleaned[50, 29], 80)
        self.assertEqual(values[5, 5], 255)

    def test_cleanup_empty_and_soft_only_masks(self):
        for value in (0, 50):
            cleaned = stickers.clean_alpha(Image.new("L", (32, 32), value))
            self.assertIsNone(cleaned.getbbox())

    def test_validator_flags_fragments_and_pinholes(self):
        from PIL import ImageDraw
        foreground = Image.new("L", (128, 128))
        ImageDraw.Draw(foreground).ellipse((48, 8, 80, 118), fill=255)
        vignette = stickers.vignette_mask(foreground.size, 42)
        _, rgba = stickers.organic_edge(Image.new("RGB", foreground.size, "teal"), 42, foreground)
        alpha = rgba.getchannel("A")
        alpha.putpixel((5, 5), 255)
        alpha.putpixel((64, 64), 0)
        result = stickers.validate_alpha(alpha, vignette, foreground)
        self.assertFalse(result["passed"])
        self.assertEqual(result["stray_components"], 1)
        self.assertEqual(result["stray_pixels"], 1)
        self.assertEqual(result["pinholes"], 1)
        self.assertTrue(stickers.validate_alpha(stickers.clean_alpha(alpha), vignette, foreground)["passed"])

    def test_guidance_range(self):
        with self.assertRaises(ValueError):
            stickers.generate_sticker("city", guidance=7)

    def test_generator_passes_style_settings(self):
        fake = Mock(return_value=Image.new("RGB", (512, 512)))
        with patch.object(stickers, "subject_mask", return_value=Image.new("L", (512, 512))):
            white, rgba = stickers.generate_sticker("city", seed=123, renderer=fake)
        self.assertIn("city", fake.call_args.args[0])
        self.assertEqual(fake.call_args.kwargs["guidance"], 2.0)
        self.assertEqual((white.mode, rgba.mode), ("RGB", "RGBA"))

    def test_subject_breaks_out_of_vignette(self):
        source = Image.new("RGB", (512, 512), "teal")
        foreground = Image.new("L", source.size)
        from PIL import ImageDraw
        ImageDraw.Draw(foreground).rectangle((220, 10, 290, 300), fill=255)
        _, base = stickers.organic_edge(source, 42)
        _, combined = stickers.organic_edge(source, 42, foreground)
        self.assertEqual(base.getpixel((250, 20))[3], 0)
        self.assertEqual(combined.getpixel((250, 20))[3], 255)
        self.assertEqual(combined.getpixel((0, 0))[3], 0)

    def test_generation_error_propagates(self):
        with patch.dict("sys.modules", {"generation": Mock(generate_stickers=Mock(side_effect=RuntimeError("failed")))}):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                stickers.generate_sticker("city")

    def test_validator_accepts_breakout_and_rejects_rectangle_empty_and_no_subject(self):
        source = Image.new("RGB", (128, 128), "teal")
        foreground = Image.new("L", source.size)
        from PIL import ImageDraw
        ImageDraw.Draw(foreground).ellipse((48, 8, 80, 118), fill=255)
        _, rgba = stickers.organic_edge(source, 42, foreground)
        base = stickers.vignette_mask(source.size, 42)
        self.assertTrue(stickers.validate_alpha(rgba.getchannel("A"), base, foreground)["passed"])
        inset_rectangle = Image.new("L", source.size)
        ImageDraw.Draw(inset_rectangle).rectangle((10, 10, 118, 118), fill=255)
        for alpha, fg in ((Image.new("L", source.size, 255), foreground),
                          (inset_rectangle, foreground), (Image.new("L", source.size), foreground),
                          (base, Image.new("L", source.size))):
            self.assertFalse(stickers.validate_alpha(alpha, base, fg)["passed"])

    def test_full_empty_and_failed_segmentation_fall_back_to_vignette(self):
        source = Image.new("RGB", (128, 128), "teal")
        for mask in (Image.new("L", source.size), Image.new("L", source.size, 255), RuntimeError("segmentation failed")):
            renderer = Mock(return_value=source)
            options = {"side_effect": mask} if isinstance(mask, Exception) else {"return_value": mask}
            with patch.object(stickers, "subject_mask", **options):
                white, rgba = stickers.generate_sticker("city", renderer=renderer, max_attempts=2)
            self.assertEqual(renderer.call_count, 2)
            self.assertNotEqual(renderer.call_args_list[0].kwargs["seed"], renderer.call_args_list[1].kwargs["seed"])
            self.assertTrue(rgba.info["validation"]["fallback"])
            self.assertFalse(rgba.info["validation"]["passed"])
            self.assertEqual(white.getpixel((0, 0)), (255, 255, 255))
            self.assertEqual(rgba.getchannel("A").tobytes(), stickers.vignette_mask(source.size, renderer.call_args.kwargs["seed"]).tobytes())

    def test_invalid_segmentation_retries_then_passes(self):
        source = Image.new("RGB", (128, 128), "teal")
        foreground = Image.new("L", source.size)
        from PIL import ImageDraw
        ImageDraw.Draw(foreground).ellipse((48, 8, 80, 118), fill=255)
        renderer = Mock(return_value=source)
        with patch.object(stickers, "subject_mask", side_effect=[Image.new("L", source.size, 255), foreground]):
            _, rgba = stickers.generate_sticker("city", renderer=renderer)
        self.assertTrue(rgba.info["validation"]["passed"])
        self.assertEqual(rgba.info["validation"]["attempts"], 2)

    def test_broad_foreground_preserves_visible_vignette_after_fitting(self):
        source = Image.new("RGB", (128, 128), "teal")
        foreground = Image.new("L", source.size)
        from PIL import ImageDraw
        ImageDraw.Draw(foreground).ellipse((3, 3, 125, 125), fill=255)
        image, fitted = stickers.prepare_foreground(source, foreground)
        _, rgba = stickers.organic_edge(image, 42, fitted)
        result = stickers.validate_alpha(rgba.getchannel("A"), stickers.vignette_mask(source.size, 42), fitted)
        self.assertTrue(result["passed"], result)


if __name__ == "__main__":
    unittest.main()
