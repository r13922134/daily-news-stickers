---
title: Daily News Stickers
emoji: 📰
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 5.23.3
python_version: '3.10'
app_file: app.py
pinned: false
suggested_hardware: cpu-basic
models:
  - Lykon/dreamshaper-xl-lightning
  - anyMODE/vintage-posters-sdxl
  - h94/IP-Adapter
license: mit
---

# Daily News Stickers

Daily 5 English news stories with vintage SDXL stickers (GitHub Actions benchmark first).

Single-user English news dashboard with precomputed Traditional-Chinese text,
full article details and vintage stickers. Prepared locally for a future
`Luke0131/daily-news-stickers` Space; nothing deploys itself.

## GitHub runner benchmark (local preparation)

`.github/workflows/runner-benchmark.yml` runs only on manual dispatch on
`ubuntu-latest` with a 120-minute timeout. It installs the shipping CPU
requirements, anonymously downloads only the production SDXL/LoRA/IP-Adapter
files, then runs three fixed subjects through `generation.generate_stickers`
in a fresh worker process. No Gemini or HF secret is required. Rendering keeps
the site's two-thread limit, cutout, validator and bounded retry policy.

The default-on `free_disk` input removes preinstalled .NET, Android, GHC and
CodeQL toolchains. The nominal 14 GB free disk is tight: model weights plus the
Python environment can exhaust it. Resource snapshots before/after cleanup,
pip, model downloads and completion show the actual disk requirements.
Pip's download cache is disabled; installed environment/cache sizes are logged.

JSON, three stickers and worker diagnostics are uploaded from ignored
`benchmark-results/`; the complete report also appears in the job summary.
The first image's time includes imports/model load; later images reuse that
renderer. Peak RSS is cumulative worker VmHWM, polled every 0.5 seconds and
cross-checked with `getrusage`. Runner memory is `/proc/meminfo` total minus
available, not a sum of process RSS. SIGKILL is reported as *possible* OOM
unless cgroup `oom_kill` counters confirm it. Validation failure/fallback or
worker failure gives a nonzero job exit. If the entire VM dies, artifact and
summary finalization cannot be guaranteed; consult the Actions job failure.

Dispatch input `mode` defaults to `benchmark`. Select `full_refresh` for the
actual production `RefreshService` pipeline: default-topic RSS selection,
full-body extraction, optional Gemini enrichment/translation, five SDXL+IPA
stickers, and atomic publication into an isolated temporary store. No HF
dataset is read or written. The artifact additionally contains `edition.json`
and `edition-images/`. Each story records extraction/word counts, title/body
translation status, sticker timing and full validation including fragments.
The first sticker includes loading the batch renderer. Runner reports include
peak RSS, peak used/minimum available RAM, OOM counters and disk snapshots.

`GEMINI_API_KEY` is optional and referenced only in the full-refresh execution
step's environment. That separate job requires manual dispatch on this
non-fork public repository's `main` branch; no PR or other event can reach it.
Benchmark mode always strips API credentials. Without the secret, full refresh
records `gemini skipped` and retains English. Logs and exported JSON redact
the key; private staging state is outside the artifact directory.

Local full-refresh dry run (real RSS/extraction, stub images, no diffusion):

```sh
.venv/bin/python runner_benchmark.py run --mode full_refresh --stub-generator
.venv/bin/python runner_benchmark.py finalize
```

Local equivalent, using an already installed environment:

```sh
.venv/bin/python runner_benchmark.py snapshot --label start
.venv/bin/python runner_benchmark.py download
.venv/bin/python runner_benchmark.py snapshot --label after-model-download
.venv/bin/python runner_benchmark.py run --count 1
.venv/bin/python runner_benchmark.py finalize
```

## Local startup

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python app.py
# http://localhost:7860
```

The Space's Python/Gradio SDK starts `app.py`, which serves the FastAPI dashboard
on port 7860. The old `/studio` generator is removed. No login or account setup.
One process/worker only. HTTP startup is lightweight: model loading happens in
the serialized background refresh, not before the website becomes available.
Shutdown waits for the refresh worker; renderer cleanup completes before an
edition is published.

## Edition and full articles

Choose fixed topics and save. A refresh collects today's English RSS stories
using the **Asia/Taipei** date, deduplicates them and tries up to 30 candidates.
Sources are interleaved within topics. Selection spreads across topics with
today's candidates, preferring extracted articles within each topic rather than
dropping a topic whose articles need the RSS-summary fallback. Topics without
today's items cannot be represented. Trafilatura extracts the article body with
comments/tables excluded.
Fetches use an identifying user agent, HTTP redirects and 5s connect / 20s read
timeouts. Google News links are resolved to their publisher first (including
opaque redirect links). Failed, short or obvious subscription-wall extractions
fall back to the RSS summary; the detail view labels that fallback. Extraction
is best effort: it cannot bypass paywalls or guarantee every publisher's markup.

Home cards remain short summaries. Click a card for its large sticker, title,
summary, full body paragraphs and small source attribution link. The background
uses the same enlarged sticker, 76px blur, saturation and extracted non-white
colors. Back/Escape closes details. Every load starts in English; the language
choice is not persisted. The zh-TW toggle switches title, summary and body
instantly, without an API call. Rendering uses text nodes, not article HTML.

Gemini enriches the title/summary/visual subject and separately translates the
**entire body**, preserving paragraph order. Long articles are split into
approximately 5,000-character chunks, keeping paragraph boundaries where
possible. Each response must return the matching number of translated
paragraphs. Traditional-Chinese conversion uses Taiwan vocabulary. Calls are
serial, with 7s spacing between body chunks/articles and bounded transient-error
retries (1/2/4 seconds, respecting numeric Retry-After up to 120s). Free-tier
limits vary: quota failures retain English, never an empty edition. A failed
body chunk keeps the whole English body rather than publishing a partial
translation. Translation and extraction status are stored per story.

A refresh stages all five stories, full bodies, translations and images before
atomically swapping the snapshot; old snapshots/images are then deleted.
On startup or a visit, stale data triggers a background refresh. Refreshes are
single-flight, with a five-minute cooldown after a failed job.

For a **local text-only check** with existing stickers:
```sh
python refresh_text.py
```
This updates text atomically without image generation or remote writes. If the
old snapshot is from yesterday, it selects today's stories and reuses the five
old image files by position. Those images can therefore be unrelated to the
new stories: the snapshot is explicitly marked `images_reused_for_text_check`.
A normal refresh replaces them with matching new illustrations.

## Only production renderer: SDXL + IP-Adapter

- Base: `Lykon/dreamshaper-xl-lightning`.
- LoRA: [anyMODE/vintage-posters-sdxl](https://huggingface.co/anyMODE/vintage-posters-sdxl),
  `vintage_poster-000003.safetensors`, trigger `vntgpstr`, strength **0.8**.
- IP-Adapter: `h94/IP-Adapter`, `sdxl_models/ip-adapter_sdxl.safetensors`,
  matching CLIP vision encoder, scale **0.55**.
- User-supplied style image: `assets/style-reference.png`, bundled and used locally.
- 768×768, four steps, CFG 2.0, float32 CPU, two Torch/OpenMP/MKL/OpenBLAS/Numba threads.
- Reference encoding is computed once then freed. All five text embeddings are
  prepared together and text encoders freed before the UNet is streamed one
  tensor at a time from fp16 safetensors into float32 CPU parameters.
- One pipeline per edition batch, released afterward to avoid retaining old
  pipelines or text encoders between daily jobs. Loading/generation takes minutes.
- Every image uses the shared shrunk organic vignette + U2NetP foreground
  segmentation + alpha validator. Failed geometry retries deterministic new
  seeds, at most three attempts; a final flagged vignette-only fallback prevents
  plain rectangles. Geometry validation does not prove semantic subject accuracy.
- The small U2NetP segmentation model is bundled at `assets/u2netp.onnx`,
  checksum-verified by rembg, so there is no additional segmentation download.
  Source: [U-2-Net](https://github.com/xuebinqin/U-2-Net), Apache-2.0
  (see `assets/U2NET-LICENSE`); distributed by rembg.

Only the listed SDXL/LoRA/IP-Adapter weights are downloaded at runtime. There is
no shipped SD1.5/LCM branch or prompt-only generator. Historical experiments
remain locally under ignored `experiments/`; samples, evidence, logs, state and
virtual environments are also excluded from Git/Space uploads. Ensure uploads
honor `.gitignore`; do not recursively upload ignored local directories.

## Environment

- `GEMINI_API_KEY`: optional; absent means English fallback without API calls.
- `GEMINI_MODEL`: default `gemini-3.5-flash-lite`.
- `REFRESH_TOKEN`: enables protected `POST /refresh` with
  `Authorization: Bearer <token>`; missing token disables external refresh.
- `HF_TOKEN`: optional; absent is local-only mode.
- `HF_DATASET_REPO`: defaults to `Luke0131/daily-news-stickers-data` (private).
- `NEWS_DATA_DIR`: optional snapshot directory (default `state/`).
- `PORT`: default 7860.

With HF_TOKEN, the already-existing **private** dataset
`Luke0131/daily-news-stickers-data` is restored at startup and replaced on successful
refresh. Topics, complete story text/translation and images are mirrored.
Old remote files are deleted and `super_squash_history` is called. It does not
create accounts or repositories. Saved topics can be mirrored before an edition
exists. Keep tokens in environment/Space secrets, never files. Local checks leave
HF_TOKEN unset. No deployment has been performed.

Respect publisher terms and copyright when storing full articles. This is a
personal reader, not a public article redistribution service. The mirror must
stay private; original attribution links remain available in every view.

## Tests

```sh
python -m unittest -v
```

Tests mock network and model inference, covering extraction/fallback and
redirects, feed selection, chunk parsing and English retention, atomic snapshots,
private-mirror behavior, authorization, detail rendering and SDXL dispatch.
