"""Anonymous production-renderer benchmark; parent survives worker OOM when possible."""
import argparse
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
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
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(REPORT)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        Path(summary).write_text("# SDXL + IP-Adapter runner benchmark\n\n```json\n" +
                                 json.dumps(data, indent=2) + "\n```\n")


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
            (OUTPUT / "worker.json").write_text(json.dumps(images, indent=2) + "\n")
            print(json.dumps(images[-1]), flush=True)
    finally:
        batch.close()
    if not all(image["validation"] and image["validation"].get("passed") and
               not image["validation"].get("fallback") for image in images):
        raise RuntimeError("Sticker validator failed or vignette-only fallback was used")


def run(count):
    data = read_report()
    for path in [OUTPUT / "worker.json", *OUTPUT.glob("sticker-*.png")]:
        path.unlink(missing_ok=True)
    data.pop("error", None)
    data.update(status="running", count=count, threads=2, process_peak_rss_bytes=0,
                images=[], runner_peak_used_memory_bytes=0, runner_memory_start=memory(), oom_events_before=oom_events())
    write_report(data)
    started = time.perf_counter()
    with (OUTPUT / "worker.log").open("w") as log:
        child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_worker", "--count", str(count)],
                                 stdout=log, stderr=subprocess.STDOUT)
        while child.poll() is None:
            data["process_peak_rss_bytes"] = max(data["process_peak_rss_bytes"], process_memory(child.pid))
            data["runner_peak_used_memory_bytes"] = max(data["runner_peak_used_memory_bytes"], memory()["used_bytes"])
            time.sleep(0.5)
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
    print(json.dumps(data, indent=2), flush=True)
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
    args = parser.parse_args()
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GEMINI_API_KEY"):
        os.environ.pop(key, None)
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    OUTPUT.mkdir(exist_ok=True)
    if args.action == "snapshot":
        snapshot(args.label)
    elif args.action == "download":
        download()
    elif args.action == "run":
        run(args.count)
    elif args.action == "_worker":
        worker(args.count)
    else:
        finalize()


if __name__ == "__main__":
    main()
