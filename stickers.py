"""Local poster stickers: one shared CPU pipeline, reproducible organic edges."""
import argparse
import json
import os
from pathlib import Path
import threading
import time

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter
from scipy import ndimage

POSITIVE_TEMPLATE = (
    "Vintage gouache travel illustration, large {subject} in foreground, "
    "one clear isolated foreground object filling the central 85 percent, "
    "unobstructed silhouette, empty cream margins on all four edges, smaller scenic background, mid-century screen print, "
    "layered flat simplified shapes, matte painted texture, "
    "warm orange mustard olive teal cream palette, subtle paper grain, no text, no frame"
)
NEGATIVE_PROMPT = (
    "photograph, photorealistic, 3d render, glossy, gradients, intricate detail, "
    "text, letters, words, typography, watermark, logo, border, frame, collage, anime, manga, vector logo"
)
SUBJECTS = [
    ("market", "City skyline behind a rising zigzag stock market chart", 142),
    ("telescope", "An astronomer using a long telescope on a tripod under a starry night sky", 246),
    ("football", "A green football pitch inside a stadium packed with cheering spectators", 344),
    ("parliament", "A grand parliament building with flags flying above its towers", 445),
]
_session = None
_session_lock = threading.Lock()


def subject_mask(image):
    """Segment with the small U2NetP model, once-loaded on CPU."""
    global _session
    from rembg import new_session, remove

    with _session_lock:
        if _session is None:
            os.environ.setdefault("OMP_NUM_THREADS", "2")
            os.environ["U2NET_HOME"] = str(Path(__file__).parent / "assets")
            _session = new_session("u2netp", providers=["CPUExecutionProvider"])
        mask = remove(image.convert("RGB"), session=_session, only_mask=True)
    mask = mask.convert("L").point(lambda p: 255 if p >= 128 else 0)
    return mask.filter(ImageFilter.GaussianBlur(.65))


def vignette_mask(size, seed):
    rng = np.random.default_rng(seed)
    width, height = size
    y, x = np.mgrid[-1:1:complex(height), -1:1:complex(width)]
    angle = np.arctan2((y - .08) / 0.71, x / 0.68)
    radius = np.sqrt((x / 0.68) ** 2 + ((y - .08) / 0.71) ** 2)
    boundary = np.ones_like(radius)
    for frequency, amplitude in ((3, .065), (5, .045), (9, .028), (17, .016), (31, .009)):
        boundary += amplitude * np.sin(frequency * angle + rng.uniform(0, 2 * np.pi))
    coarse = Image.fromarray(rng.integers(0, 256, (40, 40), dtype=np.uint8))
    noise = np.asarray(coarse.resize((width, height), Image.Resampling.BICUBIC), dtype=float) / 255 - .5
    distance = boundary - radius + noise * .065
    alpha = np.clip(distance / .012, 0, 1)
    return Image.fromarray(np.uint8(alpha * 255)).filter(ImageFilter.GaussianBlur(.35))


def _components(mask):
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    sizes[0] = 0
    return labels, sizes


def _pinholes(mask):
    holes = ndimage.binary_fill_holes(mask) & ~mask
    labels, sizes = _components(holes)
    small = (sizes > 0) & (sizes <= max(4, round(mask.size * .0001)))
    return small[labels], int(small.sum())


def clean_alpha(alpha):
    """Keep the connected silhouette and its feather; fill only tiny pinholes."""
    values = np.asarray(alpha.convert("L")).copy()
    labels, sizes = _components(values > 128)
    if not sizes.any():
        return Image.new("L", alpha.size)
    main = labels == sizes.argmax()
    pinholes, _ = _pinholes(main)
    main |= pinholes
    values[pinholes] = 255
    feather = (values > 0) & (values <= 128) & ndimage.binary_dilation(main, iterations=3)
    retained = ndimage.binary_propagation(main, mask=main | feather, structure=np.ones((3, 3), dtype=bool))
    return Image.fromarray(np.where(retained, values, 0).astype(np.uint8))


def organic_edge(image, seed, foreground=None):
    """Return white RGB and transparent RGBA copies with a seeded brushy edge."""
    mask = vignette_mask(image.size, seed)
    if foreground is not None:
        if foreground.size != image.size:
            raise ValueError("Foreground mask size must match the image")
        mask = ImageChops.lighter(mask, foreground.convert("L"))
    mask = clean_alpha(mask)
    rgba = image.convert("RGBA")
    rgba.putalpha(mask)
    white = Image.new("RGB", image.size, "white")
    white.paste(rgba, mask=mask)
    return white, rgba


def validate_alpha(alpha, vignette, foreground):
    a, v, f = (np.asarray(m.convert("L")) > 128 for m in (alpha, vignette, foreground))
    if a.shape != v.shape or a.shape != f.shape:
        raise ValueError("Mask sizes must match")
    border = np.concatenate((a[0], a[-1], a[:, 0], a[:, -1]))
    ys, xs = np.where(a)
    fill = float(a.sum() / ((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1))) if xs.size else 1.0
    _, sizes = _components(a)
    stray_components = max(0, int(np.count_nonzero(sizes)) - 1)
    _, pinholes = _pinholes(a)
    metrics = dict(border_opaque=float(border.mean()), coverage=float(a.mean()), bbox_fill=fill,
                   foreground_outside=float((a & f & ~v).mean()), vignette_visible=float((v & ~f).mean()),
                   stray_components=stray_components, stray_pixels=int(sizes.sum() - sizes.max()),
                   pinholes=pinholes)
    metrics["passed"] = bool(metrics["border_opaque"] <= .02 and .15 < metrics["coverage"] < .75
                             and fill < .88 and metrics["foreground_outside"] >= .012
                             and metrics["vignette_visible"] >= .06
                             and stray_components == 0 and pinholes == 0)
    return metrics


def prepare_foreground(image, mask):
    """Reject scene-sized segmentation; fit a real cutout with a white safety margin."""
    a = np.asarray(mask) > 128
    bbox = mask.point(lambda p: 255 if p > 128 else 0).getbbox()
    if not bbox or not .015 < a.mean() < .75:
        return image, Image.new("L", image.size)
    x0, y0, x1, y1 = bbox
    if a.mean() > .48 and a.sum() / ((x1 - x0) * (y1 - y0)) > .94:
        return image, Image.new("L", image.size)
    width, height = image.size
    scale = min(width * .88 / (x1 - x0), height * .88 / (y1 - y0),
                np.sqrt(width * height * .32 / a.sum()))
    size = (max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale)))
    cutout = image.crop(bbox).resize(size, Image.Resampling.LANCZOS)
    fitted = mask.crop(bbox).resize(size, Image.Resampling.LANCZOS)
    position = ((width - size[0]) // 2, round(max(height * .06, height * .24 - size[1] * .35)))
    foreground = Image.new("L", image.size)
    foreground.paste(fitted, position)
    composed = image.copy()
    composed.paste(cutout, position, fitted)
    return composed, foreground


def generate_sticker(subject, seed=42, steps=4, guidance=2.0, renderer=None, max_attempts=3):
    """Generate an SDXL sticker; return (white RGB, transparent RGBA)."""
    if not subject or not subject.strip():
        raise ValueError("A sticker subject is required")
    if not 1.0 <= guidance <= 2.0:
        raise ValueError("Guidance must be between 1.0 and 2.0")
    if not 1 <= max_attempts <= 5:
        raise ValueError("Sticker attempts must be between 1 and 5")
    if renderer is None:
        from generation import generate_stickers
        return list(generate_stickers([(subject, seed)]))[0]
    for attempt in range(max_attempts):
        used_seed = (seed + attempt * 104729) % 2147483647
        original = renderer(POSITIVE_TEMPLATE.format(subject=subject.strip()), NEGATIVE_PROMPT,
                            steps=steps, seed=used_seed, guidance=guidance)
        try:
            image, foreground = prepare_foreground(original, subject_mask(original))
        except Exception as exc:
            print(f"Segmentation unavailable ({type(exc).__name__})", flush=True)
            image, foreground = original, Image.new("L", original.size)
        white, rgba = organic_edge(image, used_seed, foreground)
        result = validate_alpha(rgba.getchannel("A"), vignette_mask(image.size, used_seed), foreground)
        result.update(seed=used_seed, attempts=attempt + 1, fallback=False)
        print("STICKER_VALIDATION " + json.dumps(result), flush=True)
        if result["passed"]:
            break
    else:
        white, rgba = organic_edge(original, used_seed)
        result = validate_alpha(rgba.getchannel("A"), vignette_mask(original.size, used_seed), Image.new("L", original.size))
        result.update(seed=used_seed, attempts=max_attempts, fallback=True)
    rgba.info["validation"] = white.info["validation"] = result
    return white, rgba


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "samples")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    import generation

    sheet = Image.new("RGB", (1024, 1080), "white")
    draw = ImageDraw.Draw(sheet)
    records = []
    for index, (name, subject, seed) in enumerate(SUBJECTS):
        start = time.perf_counter()
        white, rgba = generate_sticker(subject, seed=seed)
        white.save(args.output / f"{name}.png")
        rgba.save(args.output / f"{name}-rgba.png")
        seconds = round(time.perf_counter() - start, 2)
        record = dict(name=name, subject=subject, seed=seed, steps=4, guidance=2.0, seconds=seconds)
        records.append(record)
        print(json.dumps(record), flush=True)
        x, y = (index % 2) * 512, (index // 2) * 540
        sheet.paste(white, (x, y))
        draw.text((x + 16, y + 516), f"{name} | seed {seed} | {seconds}s", fill="black")
        sheet.save(args.output / "sheet.png")
        (args.output / "timings.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
