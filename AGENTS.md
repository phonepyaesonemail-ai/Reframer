Environment: Windows 11 PowerShell, NVIDIA RTX 4070 12GB, target Python 3.11 venv inside C:\Users\phone\OneDrive\Desktop\Reframer.

Build a local, GPU-accelerated Python vertical video reframing pipeline (16:9 -> 9:16) inside the current directory (`C:\Users\phone\OneDrive\Desktop\Reframer`).

Target use case: High-volume feature film conversion (mixed 720p/1080p 16:9 sources) for a commercial vertical streaming app. Decouple AI inference from final rendering via a JSON plan and a lightweight local web triage UI.

### Architecture & Module Requirements

1. **Environment Setup**
   - Verify Python 3.11+, CUDA-enabled PyTorch (confirm `torch.cuda.is_available()` on RTX 4070), Git, and FFmpeg (with `h264_nvenc` / `hevc_nvenc`).
   - Create a `.venv`, install dependencies (`transnetv2-pytorch`, `ultralytics`, `opencv-python`, `scipy`, `fastapi`, `uvicorn`, `python-multipart`), and clone `https://github.com/Junhua-Liao/LR-ASD` into `third_party/LR-ASD` using its TalkSet fine-tuned weights (`weight/finetuning_TalkSet.model`, fallback to AVA weights if unavailable).

2. **Stage 1: Shot Detection (`pipeline/shots.py`)**
   - Use `transnetv2-pytorch` on CUDA to detect exact shot boundaries `[start_frame, end_frame]` at native source FPS.
   - Auto-detect and strip any baked-in horizontal letterbox bars via FFmpeg `cropdetect` before calculating the 9:16 crop width (`crop_w = int(active_h * 9 / 16)`).

3. **Stage 2: Per-Shot Tracking & Active Speaker Detection (`pipeline/analyze.py`)**
   - Process shot-by-shot so camera state resets cleanly on every cut.
   - **Important FPS handling:** LR-ASD expects 25 fps audio-visual alignment; resample temporary inference clips to 25 fps with 16kHz mono WAV for LR-ASD scoring, then map scores cleanly back to native source frame indices without timestamp drift.
   - Run face detection + tracking + LR-ASD per shot. When no faces are detected (or all ASD scores are below threshold), fall back to YOLOv8n/v11n person/object tracking (`ByteTrack`) weighted by bounding-box area + motion energy.
   - Output raw per-shot detections to `work/<video_name>/tracks.json`.

4. **Stage 3: Virtual Cinematographer Planner (`pipeline/planner.py`)**
   - Convert `tracks.json` into `work/<video_name>/reframe_plan.json` (one entry per shot, or sub-shots when executing virtual speaker cuts).
   - Rules:
     - **Speaker Hysteresis:** Require >= 0.8s sustained LR-ASD score lead before switching speakers; execute a **hard virtual cut** (split the shot entry) instead of panning across empty space.
     - **Deadzone + Static Lock:** If a single subject stays within the central 25% horizontal deadzone, lock a single static `x` coordinate for the entire shot (zero jitter). Only emit smooth pan keyframes (Savitzky-Golay smoothed) when a tracked subject walks outside the deadzone.
     - **Low-Confidence / Wide Flagging:** If bounding boxes are tiny (<4% of frame height), confidence is low, or 2+ speakers are separated by >45% frame width with rapid back-and-forth turns, default to static center (or highest-scoring speaker) AND set `"needs_review": true` with `"flag_reason"` (`LOW_CONF`, `WIDE_TWO_SHOT`, `NO_SUBJECT`).
   - Design `reframe_plan.json` cleanly so an optional Demucs vocal-stem stage or VapourSynth TensorRT upscaler can be plugged in later without changing the schema.

5. **Stage 4: Fast Browser Triage UI (`ui/app.py`)**
   - Build a single-page FastAPI web UI (`http://0.0.0.0:8000` so other LAN PCs can access it) that filters strictly to `"needs_review": true` shots.
   - Generate lightweight JPEG contact strips (or 2-second low-res preview clips) showing the full 16:9 frame with a bright 9:16 crop rectangle overlay.
   - Bind keyboard hotkeys for rapid triage:
     - `1` = Left (25% X), `2` = Center (50% X), `3` = Right (75% X), `4` = Split-Stack Top/Bottom (for 2-shots), `5` = Blur-Fit (full width over blurred background, for titles/wide scenes), `Space` = Approve as-is, and Mouse Click on the preview image to set exact custom X.
   - Saving updates `reframe_plan.json` immediately and marks `"needs_review": false`.

6. **Stage 5: Headless GPU Renderer (`pipeline/render.py`)**
   - Read finalized `reframe_plan.json` and render `1080x1920` MP4 using FFmpeg + `h264_nvenc` (`-rc vbr -cq 18 -preset p6`, Lanczos scaling, Rec.709 color tags, original audio stream copied losslessly via `-c:a copy`).
   - Support all three layout modes per shot: standard `crop` (static or piecewise-linear pan), `split_stack` (two 1080x960 crops stacked vertically), and `blur_fit` (16:9 scaled to width 1080 over blurred 9:16 background).
   - Provide a single CLI entry point `cli.py` supporting `--input`, `--start`, `--duration`, `--analyze-only`, `--serve-ui`, `--render-only`, and batch folder mode.

### Verification Gate (Execute Automatically)
1. First run a **2-minute smoke test** (`--start 0 --duration 120`) on `input/test_20m.mp4` to verify GPU utilization, zero FPS/audio drift, clean cuts, and render output. Print timing breakdown per stage and number of flagged shots.
2. Once the 2-minute smoke test succeeds cleanly, run the full 20-minute benchmark on `input/test_20m.mp4`, print the total wall-clock time and flagged-shot count, and launch the Triage UI so I can inspect the flagged cuts before final render.
