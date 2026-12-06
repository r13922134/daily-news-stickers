"""Anonymous production-renderer benchmark; parent survives worker OOM when possible."""
import argparse
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "benchmark-results"
REPORT = OUTPUT / "report.json"
SUBJECTS = [
    ("a city skyline with a stock market chart", 142),
    ("a scientist looking through a telescope at night", 246),
    ("a football stadium crowd", 344),
]
BASE_FILES = [
    "model_index.json", "scheduler/*.json", "tokenizer/*", "tokenizer_2/*",
    "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
    "text_encoder_2/config.json", "text_encoder_2/model.fp16.safetensors",
    "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors",
    "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
]


def cache_home():
    return Path(os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface")))


def memory():
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        values[key] = int(value.split()[0]) * 1024
    return {"total_bytes": values["MemTotal"], "available_bytes": values["MemAvailable"],
            "used_bytes": values["MemTotal"] - values["MemAvailable"]}


def process_memory(pid):
    try:
        lines = Path(f"/proc/{pid}/status").read_text().splitlines()
    except FileNotFoundError:
        return 0
    return max((int(line.split()[1]) * 1024 for line in lines
                if line.startswith(("VmHWM:", "VmRSS:"))), default=0)


def oom_events():
    try:
        relative = next(line.split(":", 2)[2] for line in Path("/proc/self/cgroup").read_text().splitlines()
                        if line.startswith("0::"))
        path = Path("/sys/fs/cgroup") / relative.lstrip("/") / "memory.events"
        return {k: int(v) for k, v in (line.split() for line in path.read_text().splitlines())}
    except (OSError, StopIteration):
        return {}


def disk_usage(path):
    if not path.exists():
        return 0
    result = subprocess.run(["du", "-s", "-B1", str(path)], capture_output=True, text=True, check=True)
    return int(result.stdout.split()[0])


def read_report():
    return json.loads(REPORT.read_text()) if REPORT.exists() else {"status": "preparing", "disk": [], "images": []}


def write_report(data):
    OUTPUT.mkdir(exist_ok=True)
    temporary = REPORT.with_suffix(".tmp")
    serialized = redact(json.dumps(data, indent=2))
    temporary.write_text(serialized + "\n")
    temporary.replace(REPORT)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        Path(summary).write_text("# SDXL + IP-Adapter runner benchmark\n\n```json\n" +
                                 serialized + "\n```\n")


def redact(value):
    secret = os.environ.get("GEMINI_API_KEY")
    return value.replace(secret, "[REDACTED]") if secret else value


def save_worker(images):
    temporary = OUTPUT / "worker.tmp"
    temporary.write_text(redact(json.dumps(images, indent=2)) + "\n")
    temporary.replace(OUTPUT / "worker.json")


def snapshot(label):
    for command in (["nproc"], ["free", "-b"], ["df", "-B1", "/"]):
        subprocess.run(command, check=True)
    print(f"HF_HOME={cache_home()} HF_HUB_CACHE={os.environ.get('HF_HUB_CACHE', str(cache_home() / 'hub'))}", flush=True)
    usage = shutil.disk_usage("/")
    data = read_report()
    data["disk"].append({"label": label, "root_total_bytes": usage.total,
                         "root_free_bytes": usage.free, "root_used_bytes": usage.used,
                         "venv_bytes": disk_usage(ROOT / ".venv"),
                         "pip_cache_bytes": disk_usage(Path.home() / ".cache/pip"),
                         "hf_cache_bytes": disk_usage(cache_home())})
    data["hf_home"] = str(cache_home())
    data["nproc"] = int(subprocess.check_output(["nproc"], text=True).strip())
    data["runner_memory_at_" + label] = memory()
    data["hf_hub_cache"] = os.environ.get("HF_HUB_CACHE", str(cache_home() / "hub"))
    write_report(data)


def download():
    from huggingface_hub import hf_hub_download, snapshot_download
    snapshot_download("Lykon/dreamshaper-xl-lightning", allow_patterns=BASE_FILES, token=False)
    for filename in ("sdxl_models/image_encoder/config.json", "sdxl_models/image_encoder/model.safetensors",
                     "sdxl_models/ip-adapter_sdxl.safetensors"):
        hf_hub_download("h94/IP-Adapter", filename, token=False)
    hf_hub_download("anyMODE/vintage-posters-sdxl", "vintage_poster-000003.safetensors", token=False)


def worker(count):
    first_started = time.perf_counter()
    from generation import generate_stickers
    batch = generate_stickers(SUBJECTS[:count])
    images = []
    try:
        for index in range(count):
            started = first_started if index == 0 else time.perf_counter()
            white, _ = next(batch)
            elapsed = time.perf_counter() - started
            filename = f"sticker-{index + 1}.png"
            white.save(OUTPUT / filename)
            images.append({"image": filename, "subject": SUBJECTS[index][0], "seed": SUBJECTS[index][1],
                           "wall_seconds": round(elapsed, 3), "includes_model_load": index == 0,
                           "validation": white.info.get("validation"),
                           "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                           "runner_memory": memory()})
            save_worker(images)
            print(json.dumps(images[-1]), flush=True)
    finally:
        batch.close()
    if not all(image["validation"] and image["validation"].get("passed") and
               not image["validation"].get("fallback") for image in images):
        raise RuntimeError("Sticker validator failed or vignette-only fallback was used")


def full_refresh_worker(stub_generator=False):
    import news_service as news

    def stub(subject, seed):
        from PIL import Image, ImageDraw
        import stickers
        image = Image.new("RGB", (256, 256), "teal")
        foreground = Image.new("L", image.size)
        ImageDraw.Draw(foreground).ellipse((100, 12, 156, 230), fill=255)
        white, rgba = stickers.organic_edge(image, seed, foreground)
        validation = stickers.validate_alpha(rgba.getchannel("A"), stickers.vignette_mask(image.size, seed), foreground)
        validation.update(attempts=1, fallback=False, seed=seed)
        white.info["validation"] = rgba.info["validation"] = validation
        return white, rgba

    records = []

    class TimedRefresh(news.RefreshService):
        def images_for(self, stories):
            images = iter(super().images_for(stories))
            try:
                for story in stories:
                    started = time.perf_counter()
                    pair = next(images)
                    story["sticker_seconds"] = round(time.perf_counter() - started, 3)
                    records.append({"source": story["source"], "extracted": story.get("body_extracted", False),
                                    "words": len(story.get("body_en", "").split()),
                                    "translated": story.get("translated", False),
                                    "body_translated": story.get("body_translated", False),
                                    "sticker_seconds": story["sticker_seconds"],
                                    "includes_model_load": len(records) == 0,
                                    "validation": pair[0].info.get("validation"),
                                    "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                                    "runner_memory": memory()})
                    save_worker(records)
                    yield pair
            finally:
                images.close()

    state_parent = ROOT / "state"
    state_parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="runner-refresh-", dir=state_parent) as directory:
        service = TimedRefresh(news.Store(directory), generator=stub if stub_generator else None)
        service.trigger(force=True)
        with service.job:
            pass
        data = service.store.read()
        if service.get_status()["error"] or len(data["stories"]) != 5:
            raise RuntimeError("Production refresh failed; no complete edition published")
        data["benchmark"] = {"stub_generator": stub_generator,
                             "gemini": "enabled" if os.environ.get("GEMINI_API_KEY") else "gemini skipped"}
        (OUTPUT / "edition.json").write_text(redact(json.dumps(data, ensure_ascii=False, indent=2)) + "\n")
        shutil.copytree(service.store.current() / "images", OUTPUT / "edition-images")
    if not all(record["validation"] and record["validation"].get("passed") and
               not record["validation"].get("fallback") for record in records):
        raise RuntimeError("Published sticker validation failed or fallback used")
    print(f"FULL_REFRESH=PASS STORIES={len(records)} GEMINI={data['benchmark']['gemini']} STUB_GENERATOR={stub_generator}", flush=True)


def run(count, mode="benchmark", stub_generator=False):
    count = 5 if mode == "full_refresh" else count
    data = read_report()
    for path in [OUTPUT / "worker.json", OUTPUT / "edition.json", *OUTPUT.glob("sticker-*.png")]:
        path.unlink(missing_ok=True)
    shutil.rmtree(OUTPUT / "edition-images", ignore_errors=True)
    data.pop("error", None)
    initial = memory()
    data.update(status="running", count=count, mode=mode, stub_generator=stub_generator, threads=2, process_peak_rss_bytes=0,
                gemini="enabled" if mode == "full_refresh" and os.environ.get("GEMINI_API_KEY") else "gemini skipped",
                images=[], runner_peak_used_memory_bytes=initial["used_bytes"],
                runner_min_available_memory_bytes=initial["available_bytes"],
                runner_memory_start=initial, oom_events_before=oom_events())
    write_report(data)
    started = time.perf_counter()
    with (OUTPUT / "worker.log").open("w") as log:
        command = [sys.executable, str(Path(__file__).resolve()), "_worker", "--mode", mode]
        if mode == "benchmark":
            command += ["--count", str(count)]
        if stub_generator:
            command.append("--stub-generator")
        child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

        def capture():
            for line in child.stdout:
                log.write(redact(line))
                log.flush()

        reader = threading.Thread(target=capture)
        reader.start()
        while child.poll() is None:
            data["process_peak_rss_bytes"] = max(data["process_peak_rss_bytes"], process_memory(child.pid))
            current = memory()
            data["runner_peak_used_memory_bytes"] = max(data["runner_peak_used_memory_bytes"], current["used_bytes"])
            data["runner_min_available_memory_bytes"] = min(data["runner_min_available_memory_bytes"], current["available_bytes"])
            time.sleep(0.5)
        reader.join()
    worker_file = OUTPUT / "worker.json"
    data["images"] = json.loads(worker_file.read_text()) if worker_file.exists() else []
    data["process_peak_rss_bytes"] = max([data["process_peak_rss_bytes"]] +
                                         [image["process_peak_rss_bytes"] for image in data["images"]])
    data.update(exit_code=child.returncode, wall_seconds=round(time.perf_counter() - started, 3),
                runner_memory_end=memory(), oom_events_after=oom_events())
    data["oom_confirmed"] = data["oom_events_after"].get("oom_kill", 0) > data["oom_events_before"].get("oom_kill", 0)
    data["status"] = "pass" if child.returncode == 0 and len(data["images"]) == count else "fail"
    if child.returncode in (-9, 137) or data["oom_confirmed"]:
        data["error"] = "OOM confirmed" if data["oom_confirmed"] else "Worker SIGKILL: possible OOM; inspect runner logs"
    elif data["status"] == "fail":
        data["error"] = "Worker failed; inspect worker.log"
    write_report(data)
    print(redact(json.dumps(data, indent=2)), flush=True)
    if data["status"] != "pass":
        print(data["error"], file=sys.stderr, flush=True)
        print("\n".join((OUTPUT / "worker.log").read_text().splitlines()[-40:]), file=sys.stderr, flush=True)
        raise SystemExit(1)


def finalize():
    data = read_report()
    if data["status"] != "pass":
        data["status"] = "fail"
        data.setdefault("error", "Benchmark did not finish: setup failure, cancellation, or possible OOM; inspect job logs")
    write_report(data)
    snapshot("end")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["snapshot", "download", "run", "_worker", "finalize"])
    parser.add_argument("--label", default="manual")
    parser.add_argument("--count", type=int, choices=range(1, 4), default=3)
    parser.add_argument("--mode", choices=["benchmark", "full_refresh"], default="benchmark")
    parser.add_argument("--stub-generator", action="store_true", help="Local full_refresh dry run only; no diffusion")
    args = parser.parse_args()
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "REFRESH_TOKEN"):
        os.environ.pop(key, None)
    if args.mode != "full_refresh" or args.action not in ("run", "_worker"):
        os.environ.pop("GEMINI_API_KEY", None)
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    OUTPUT.mkdir(exist_ok=True)
    if args.action == "snapshot":
        snapshot(args.label)
    elif args.action == "download":
        download()
    elif args.action == "run":
        run(args.count, args.mode, args.stub_generator)
    elif args.action == "_worker":
        if args.mode == "full_refresh":
            full_refresh_worker(args.stub_generator)
        else:
            worker(args.count)
    else:
        finalize()


if __name__ == "__main__":
    main()
