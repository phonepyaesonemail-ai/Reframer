import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from pipeline.media import read, save

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm"}


def current_plan(work):
    plan = work / "reframe_plan_v2.json"
    return plan if plan.is_file() else work / "reframe_plan.json"


def inputs(path):
    source = path.resolve().relative_to(Path.cwd().resolve())
    if source.is_file():
        return [source]
    if not source.is_dir():
        raise ValueError(f"Input does not exist: {path}")
    files = sorted(p for p in source.iterdir() if p.is_file() and
                   p.suffix.lower() in VIDEO_EXTENSIONS)
    for file in files:
        file.resolve().relative_to(Path.cwd().resolve())
    if not files or len({p.stem.casefold() for p in files}) != len(files):
        raise ValueError("Batch folder must contain videos with distinct base names")
    return files


def timed(timings, name, step, *args):
    print(f"Starting {name}", flush=True)
    start = perf_counter()
    result = step(*args)
    timings[name] = round(perf_counter()-start, 3)
    print(f"{name} finished in {timings[name]:.3f}s", flush=True)
    return result


def run(source, options):
    work = Path("work") / source.stem
    work.mkdir(parents=True, exist_ok=True)
    plan_path = work / "reframe_plan_v2.json"
    timings = {}
    if options.render_only:
        plan = read(current_plan(work))
        if plan["source"] != str(source):
            raise ValueError(f"Plan belongs to {plan['source']}")
    else:
        import torch
        from pipeline.analyze import analyze
        from pipeline.director import direct
        from pipeline.planner import plan as make_plan
        from pipeline.shots import detect

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA-enabled PyTorch and a supported NVIDIA GPU are required")
        print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, "
              f"{torch.cuda.get_device_name(0)}", flush=True)
        torch.cuda.reset_peak_memory_stats()
        with TemporaryDirectory(dir=work) as temp:
            meta = timed(timings, "shot_detection", detect, source, options.start,
                         options.duration, Path(temp))
            tracks = timed(timings, "tracking_asd", analyze, meta, Path(temp))
            save(work / "tracks_v2.json", tracks)
            torch.cuda.empty_cache()
            timed(timings, "vlm_director", direct, tracks, Path(temp), work / "director_v2.log",
                  options.director_endpoint, options.director_model)
            save(work / "tracks_v2.json", tracks)
            plan = timed(timings, "planning", make_plan, tracks)
            save(plan_path, plan)
        timings["peak_cuda_mib"] = round(torch.cuda.max_memory_allocated()/2**20, 1)
    flags = [entry for entry in plan["entries"] if entry["needs_review"]]
    report = dict(source=str(source), shots=len({entry["shot_id"] for entry in plan["entries"]}),
                  entries=len(plan["entries"]), flagged_shots=len({e["shot_id"] for e in flags}),
                  flagged_entries=len(flags), timings=timings)
    if plan.get("version", 1) >= 2:
        report["director"] = plan.get("director_summary")
        report["analysis"] = plan.get("analysis_timings")
    if not options.analyze_only:
        from pipeline.render import render

        output = work / ("vertical_v2.mp4" if plan.get("version", 1) >= 2 else "vertical.mp4")
        timed(timings, "rendering", render, plan, output)
        report["output"] = str(output)
    print(json.dumps(report, indent=2), flush=True)
    save(work / ("run_report_v2.json" if plan.get("version", 1) >= 2 else "run_report.json"), report)


def main():
    parser = argparse.ArgumentParser(description="Reframe local videos to 9:16")
    parser.add_argument("--input", type=Path, default=Path("input"), help="Video file or batch folder")
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--director-endpoint", help="Alternate loopback OpenAI-compatible VLM server")
    parser.add_argument("--director-model", default="Qwen3-VL-8B-Instruct",
                        help="Model name for an alternate director server")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--analyze-only", action="store_true")
    modes.add_argument("--render-only", action="store_true")
    modes.add_argument("--serve-ui", action="store_true")
    options = parser.parse_args()
    if options.start < 0 or (options.duration is not None and options.duration <= 0):
        parser.error("Start must be nonnegative and duration must be positive")
    if (options.render_only or options.serve_ui) and (options.start or options.duration is not None):
        parser.error("The existing plan defines the time range")
    try:
        sources = inputs(options.input)
    except ValueError as exc:
        parser.error(str(exc))
    if options.serve_ui:
        import uvicorn
        from ui.app import create_app

        plans = [current_plan(Path("work") / source.stem) for source in sources]
        plans = [path for path in plans if path.is_file()]
        if not plans:
            parser.error("No saved plans for the selected sources")
        uvicorn.run(create_app(plans), host="0.0.0.0", port=8000)
        return
    config = Path("third_party/runtime/ultralytics")
    config.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(config)
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    mpl_config = Path("third_party/runtime/matplotlib")
    mpl_config.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_config)
    for source in sources:
        run(source, options)


if __name__ == "__main__":
    main()
