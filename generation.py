"""The site's only renderer: serialized CPU SDXL + IP-Adapter batches."""
import os
import threading

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "2"

import torch
import sdxl_renderer
import stickers

lock = threading.Lock()


def generate_stickers(subjects_and_seeds):
    if not subjects_and_seeds:
        return
    if any(not subject.strip() for subject, _ in subjects_and_seeds):
        raise ValueError("A sticker subject is required")
    with lock:
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
            os.environ[name] = "2"
        torch.set_num_threads(2)
        if torch.get_num_interop_threads() != 2:
            torch.set_num_interop_threads(2)
        renderer = sdxl_renderer.load_sdxl_renderer([subject for subject, _ in subjects_and_seeds], sdxl_renderer.reference_embedding())
        try:
            for subject, seed in subjects_and_seeds:
                yield stickers.generate_sticker(subject, seed=seed, steps=4, guidance=2.0, renderer=renderer)
        finally:
            del renderer
            sdxl_renderer.release()
