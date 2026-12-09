# Reframer

Local, GPU-accelerated **16:9 to 9:16 vertical cinema reframing pipeline** and **desktop/LAN review Studio** for Windows 11 + NVIDIA CUDA GPUs.

## Architecture

1. **Single-Pass Ingest (`pipeline/ingest.py`)** — NVDEC/FFmpeg decode into a low-res tap (`frames.rgb`), 720p `edit_proxy.mp4`, 25 fps analysis `proxy.mp4`, and `mix.wav`.
2. **Shot & Scene Detection (`pipeline/shots.py`, `pipeline/scenes.py`)** — CUDA `TransNetV2` cut/fade/dissolve detection, automatic matte/letterbox detection, and scene clustering.
3. **Audio & Visual Perception (`pipeline/vad.py`, `pipeline/analyze.py`, `pipeline/intelligence.py`, `pipeline/pose_focus.py`, `pipeline/point_tracker.py`)** — Demucs vocal separation, Silero VAD + YAMNet speech filtering, Faster-Whisper word timing, ECAPA speaker clustering, YOLOv8n-face + YuNet + LR-ASD active speaker scoring, YOLO11n-seg/pose, Depth-Anything-V2, ArcFace cast re-ID, RapidOCR text guard, DIS motion saliency, and CoTracker3 point tracking.
4. **Director, Scene Graph & Cinematography Planner (`pipeline/scene_graph.py`, `pipeline/director.py`, `pipeline/planner.py`, `pipeline/editorial.py`, `pipeline/qc.py`)** — Reverse-angle / OTS occluder graph, confidence-gated local `Qwen3-VL-8B-Instruct` via `llama-server.exe`, HiGHS LP camera path optimization, and perceptual QC flags.
5. **Studio UI (`studio/`, `studio_app/`)** — FastAPI backend + React/TypeScript/WebView2 review UI with live Source/Program monitors, reverse-angle framing choices, and CoTracker3 click-tracking.
6. **GPU Renderer (`pipeline/render.py`, `pipeline/nvenc.py`)** — Native FFmpeg NVDEC + crop/split-stack/blur-fit filter graph + `h264_nvenc` export (`1080x1920`).

## Requirements

- Windows 11 (x64) with an NVIDIA GPU (tested on RTX 4070 12 GB) and recent CUDA driver
- Python 3.11+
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

Pass `-SkipVLM` if you plan to supply an external OpenAI-compatible VLM server with `--director-endpoint`.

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
- `--director-endpoint http://127.0.0.1:8080/v1 --director-model Qwen3-VL-8B-Instruct`
- Batch mode: pass a folder to `--input` (e.g., `--input input`)

## AI Shot Editor

Press **E** in Studio to describe an edit. The Source and Program monitors show the staged framing while you play or scrub. **Enter** accepts the proposal as one undoable edit. **Esc** discards it. When a requested object needs a tracking seed, click it on the Source monitor.

Commands such as `no zoom`, `nudge left`, and `unmerge` run locally. Visual requests start the bundled Qwen3-VL model on demand. The model shuts down after five minutes of inactivity, and Studio releases its model and tracker before starting an export.

## Running Unit Tests

```powershell
.\.venv\Scripts\python.exe -m unittest tests\test_schemas.py tests\test_checkpoint.py tests\test_framing.py tests\test_reverse_angles.py tests\test_video_io.py
```

The local integration checks use the analyzed 120-second `input/test_15m.mp4` excerpt and the built Studio.

```powershell
.\.venv\Scripts\python.exe -m tests.test_ai_editor --baseline --live --native --warm-track
```
