# Reframer

Local, GPU-accelerated **16:9 to 9:16 vertical cinema reframing pipeline** and **desktop/LAN review Studio** for Windows 11 + NVIDIA CUDA GPUs.

## License & Third-Party Models

Reframer source code is free and open source under the [GNU Affero General Public License v3.0 only](LICENSE) (`AGPL-3.0-only`). This is compatible with the AGPL-3.0 terms for Ultralytics YOLO11. [Ultralytics license](https://github.com/ultralytics/ultralytics/blob/main/LICENSE)

`setup.ps1` downloads third-party pretrained weights under separate terms. CoTracker3 uses CC BY-NC 4.0, and InsightFace `buffalo_l` is limited to non-commercial research. The default setup is intended for personal, educational, and non-commercial open-source use within those terms. Commercial deployments must replace the restricted components or obtain separate commercial licenses. [Third-party licenses](THIRD_PARTY_LICENSES.md)

## Architecture

1. **Single-Pass Ingest (`pipeline/ingest.py`)** — NVDEC/FFmpeg decode into a low-res tap (`frames.rgb`), 720p `edit_proxy.mp4`, 25 fps analysis `proxy.mp4`, and `mix.wav`.
2. **Shot & Scene Detection (`pipeline/shots.py`, `pipeline/scenes.py`)** — CUDA `TransNetV2` cut/fade/dissolve detection, automatic matte/letterbox detection, and scene clustering.
3. **Audio & Visual Perception (`pipeline/vad.py`, `pipeline/analyze.py`, `pipeline/intelligence.py`, `pipeline/pose_focus.py`, `pipeline/point_tracker.py`)** — Demucs vocal separation, Silero VAD + YAMNet speech filtering, Faster-Whisper word timing, ECAPA speaker clustering, YOLOv8n-face + YuNet + LR-ASD active speaker scoring, YOLO11n-seg/pose, Depth-Anything-V2, ArcFace cast re-ID, RapidOCR text guard, DIS motion saliency, and CoTracker3 point tracking.
4. **Director, Scene Graph & Cinematography Planner (`pipeline/scene_graph.py`, `pipeline/director.py`, `pipeline/planner.py`, `pipeline/editorial.py`, `pipeline/qc.py`)** — Reverse-angle / OTS occluder graph, confidence-gated local `Qwen3-VL-8B-Instruct` via `llama-server.exe`, HiGHS LP camera path optimization, and perceptual QC flags.
5. **Studio UI (`studio/`, `studio_app/`)** — FastAPI backend + React/TypeScript/WebView2 review UI with live Source/Program monitors, reverse-angle framing choices, and CoTracker3 click-tracking.
6. **GPU Renderer (`pipeline/render.py`, `pipeline/nvenc.py`)** — Native FFmpeg NVDEC + crop/split-stack/blur-fit filter graph + `h264_nvenc` export (`1080x1920`).

## Requirements

- Windows 11 x64 and 64-bit CPython **3.11 or 3.12** for the pinned Windows CUDA dependency stack.
- NVIDIA RTX GPU with compute capability **7.5 or higher**, at least **8 GiB of dedicated VRAM**, a current NVIDIA driver, and working **H.264 NVENC**. **12 GiB or more** is recommended. Eligible RTX 20, 30, 40, and 50 series cards are the compatibility target. Physical end-to-end verification so far has been performed on an **RTX 4070 12 GB**.
- Git
- Node.js 20+ (with `npm`)

## Reproducible Setup (Fresh Clone)

### Automated Setup (PowerShell)

```powershell
git clone https://github.com/phonepyaesonemail-ai/Reframer.git
cd Reframer
git checkout v6-apex-cinema
.\setup.ps1
```

If a different Python version is on PATH, use `.\setup.ps1 -Python <path-to-python-3.11-or-3.12>`. Move an incompatible `.venv` aside before rerunning setup.

Setup, CLI, and Studio check the active NVIDIA device and driver, run a CUDA tensor operation, and encode two 1080×1920 H.264 frames with the bundled FFmpeg. Reframer reports total and free VRAM in MiB. An 8 GiB board can report slightly less than 8,192 MiB after driver reservations.

Analysis requires at least 3,072 MiB free, Studio tracking 2,048 MiB, and NVENC export 1,024 MiB. The local Qwen3-VL-8B-Instruct Director requires 6,656 MiB free for its default single inference slot. Close other GPU-heavy apps if a stage reports insufficient free memory. Reframer adjusts independent inference batch sizes while using the same models, precision, prompts, tracking settings, and export presets. Qwen runs with full GPU layer offload.

On RTX 50 series, setup installs the Blackwell-compatible CUDA 13.5 build of the same llama.cpp release. Use a current NVIDIA driver that supports that runtime. PyTorch uses the pinned CUDA 12.8 wheels across GPU generations.

The first analysis under this hardware policy builds a new checkpoint so results from earlier CPU fallbacks are excluded.

### Manual Setup

1. Create and activate `.venv`:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 torchaudio==2.7.1+cu128 --index-url https://download.pytorch.org/whl/cu128
   pip install -r requirements.txt
   ```
2. Build the Studio frontend:
   ```powershell
   cd studio_app
   npm ci
   npm run build
   cd ..
   ```
3. Provision all local model weights, `third_party/LR-ASD`, `onnxruntime-gpu`, FFmpeg, and CUDA `llama-server.exe`:
   ```powershell
   python -m pipeline.fetch_models --cuda-runtime --with-runtime
   python -m pipeline.gpu_check
   ```
4. Place source `.mp4` / `.mov` / `.mkv` files inside `input/`.

## Usage

Run full analysis + NVENC render (e.g., 2-minute smoke test):
```powershell
.\.venv\Scripts\python.exe cli.py --input input\your_video.mp4 --start 0 --duration 120
```

Common modes:
- `--analyze-only`: Run ingest through planning/QC without rendering MP4
- `--studio`: Open the native WebView2 desktop Studio on an analyzed plan
- `--serve-ui`: Serve the Studio UI over HTTP on `0.0.0.0:8000`
- `--render-only`: Re-render `1080x1920` MP4 from the finalized `work/<name>/reframe_plan.json`
- `--replace-baseline`: Activate the newly planned AI cut and save a one-time backup of the previous active plan
- `--style {cinema_balanced,dynamic_action,dialogue_tight,documentary_steady}`
- `--quality {mezzanine,high}` or `--lossless`
- `--director-endpoint http://127.0.0.1:8080/v1`: Use an existing local server hosting the same Qwen3-VL-8B-Instruct model.
- Batch mode: pass a folder to `--input` (e.g., `--input input`)

## AI Shot Editor

Press **E** in Studio to describe an edit. The Source and Program monitors show the staged framing while you play or scrub. **Enter** accepts the proposal as one undoable edit. **Esc** discards it. When a requested object needs a tracking seed, click it on the Source monitor.

Commands such as `no zoom`, `nudge left`, and `unmerge` run locally. Visual requests start the bundled Qwen3-VL model on demand. The model shuts down after five minutes of inactivity, and Studio releases its model and tracker before starting an export.

## Running Unit Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

The local integration checks use the analyzed 120-second `input/test_15m.mp4` excerpt and the built Studio.

```powershell
.\.venv\Scripts\python.exe -m tests.test_ai_editor --baseline --live --native --warm-track
```
