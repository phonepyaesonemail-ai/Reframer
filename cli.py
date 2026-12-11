import argparse
import json
import os
import sys
from contextlib import ExitStack, nullcontext
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from pipeline.gpu_check import ANALYSIS_FREE_MIB, EXPORT_FREE_MIB, HardwareError, gpu_stage, preflight
from pipeline.media import gpu_samples, peak_device, read, save
from pipeline.schemas import RunReport
from pipeline.timeline import frame_count

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm"}


def current_plan(work):
    canonical = work / "reframe_plan.json"
    if canonical.is_file() and read(canonical).get("version",1)>=3:
        return canonical
    plan = work / "reframe_plan_v2.json"
    return plan if plan.is_file() else canonical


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
    plan_path = work / "reframe_plan.json"
    timings = {}
    checkpoint = None
    began = perf_counter()
    if options.render_only:
        plan = read(current_plan(work))
        if plan["source"] != str(source):
            raise ValueError(f"Plan belongs to {plan['source']}")
        prior_report = work/f"run_report_v{plan.get('version',1)}.json"
        if prior_report.is_file():
            prior = read(prior_report)
            if prior["source"]==plan["source"] and prior.get("source_range_frames",prior.get("frames"))==plan["frames"]:
                timings.update(prior["timings"])
    else:
        import torch
        from pipeline.analyze import analyze, audio_intelligence
        from pipeline.checkpoint import Checkpoint
        from pipeline.director import critique, direct, inference_backend
        from pipeline.ingest import ingest_proxies
        from pipeline.intelligence import inspect
        from pipeline.planner import plan as make_plan
        from pipeline.point_tracker import track_action
        from pipeline.pose_focus import inspect_pose
        from pipeline.qc import audit
        from pipeline.schemas import QCReport, plan_contract, tracks_contract
        from pipeline.shots import detect

        torch.cuda.reset_peak_memory_stats()
        checkpoint = Checkpoint(work,source,options.start,options.duration,
                                resume=options.resume and not options.force_reanalyze,
                                clean=options.clean_cache,
                                settings={"director":options.director_model,"endpoint":options.director_endpoint,
                                          "gpu_policy":"strict"})
        folder = checkpoint.folder
        with gpu_samples(work), ExitStack() as director_stack:
            director_backend = None

            def complete(messages,schema):
                nonlocal director_backend
                if director_backend is None:
                    director_backend = director_stack.enter_context(inference_backend(
                        work/"director_v6.log",options.director_endpoint,options.director_model))
                return director_backend(messages,schema)

            def stage(name,step,*,artifact=None,required=()):
                def execute():
                    with gpu_stage(name.replace("_"," "),ANALYSIS_FREE_MIB):
                        return step()
                return checkpoint.stage(timings,name,execute,artifact=artifact,required=required)

            meta = stage("ingest",lambda:ingest_proxies(source,options.start,options.duration,folder),
                         required=[folder/name for name in ("frames.rgb","proxy.mp4","edit_proxy.mp4")])
            meta = stage("shot_detection",lambda:detect(meta,folder),artifact="shots.json")
            meta.update(stage("audio_intelligence",lambda:audio_intelligence(meta,folder),
                              artifact="audio_intel.json",required=[folder/"vocals.wav"] if meta["audio"] else []))
            tracks = stage("tracking_asd",lambda:analyze(meta,folder,checkpoint.journal("tracking_asd")))
            tracks = stage("pose_focus",lambda:inspect_pose(tracks,folder,checkpoint.journal("pose_focus")))
            visual = {}
            def assess():
                inspect(tracks,folder,visual,checkpoint)
                return {"tracks":tracks,"timings":visual}

            result = stage("visual_intelligence",assess)
            timings.update(result["timings"])
            tracks = result["tracks"]
            tracks = stage("point_tracking",lambda:track_action(tracks,folder,checkpoint.journal("point_tracking")))
            from pipeline.scene_graph import build_scene_graph
            timed(timings,"scene_graph",build_scene_graph,tracks)
            tracks = stage("vlm_director",lambda:direct(tracks,folder,work/"director_v6.log",
                           options.director_endpoint,options.director_model,checkpoint.journal("vlm_director"),
                           backend=complete))
            from pipeline.text_guard import confirm_cached_text
            tracks = stage("ocr_confirmation",lambda:confirm_cached_text(tracks,folder))
            build_scene_graph(tracks)
            tracks = tracks_contract(tracks).model_dump(mode="json",exclude_none=True)
            save(work/"tracks_v6.json",tracks)

            def finish_plan():
                candidate = timed(timings,"planning",make_plan,tracks,options.style)
                timed(timings,"qc_first_pass",audit,candidate,tracks)
                candidate["vlm_critique"] = timed(timings,"vlm_critique",critique,candidate,tracks,folder,
                    work/"director_v6.log",options.director_endpoint,options.director_model,complete)
                return {"plan":candidate,"timings":{name:timings[name] for name in
                        ("planning","qc_first_pass","vlm_critique")}}

            framing_stage = f"framing_{options.style}"
            framing_hash = sha256()
            for module in ("planner.py","scene_graph.py","split_framing.py","qc.py","director.py","editorial.py","geometry.py","schemas.py"):
                framing_hash.update((Path("pipeline")/module).read_bytes())
            framing_key = f"{framing_stage}_{framing_hash.hexdigest()[:12]}"
            result = stage(framing_key,finish_plan)
            timings[framing_stage] = timings.pop(framing_key)
            director_stack.close()
            timings.update(result["timings"])
            ai = plan_contract(result["plan"]).model_dump(mode="json",exclude_none=True)
            for entry in ai["entries"]:
                entry.setdefault("risk_note",None)
                entry["editorial_decision"].setdefault("review_prompt",None)
            plan = ai
            if plan_path.is_file() and not options.benchmark_ai:
                prior = read(plan_path)
                same_span = all(prior[k]==ai[k] for k in ("first","frames","source","fps"))
                edited = (frame_count(prior)<prior["frames"] or any(
                    e.get("source")=="manual_ui" or e.get("approved") or e.get("manual_flag")
                    for e in prior["entries"]))
                if prior.get("version")==5 and not (work/"reframe_plan_v5.json").exists():
                    save(work/"reframe_plan_v5.json",prior)
                    if (work/"reframe_plan_ai.json").is_file():
                        save(work/"reframe_plan_ai_v5.json",read(work/"reframe_plan_ai.json"))
                if options.replace_baseline:
                    backup = work/"reframe_plan_prev_backup.json"
                    if not backup.exists():
                        backup.write_bytes(plan_path.read_bytes())
                    if (work/"reframe_plan_style.json").exists():
                        save(work/"reframe_plan_style.json",ai)
                elif edited:
                    from time import time_ns

                    save(work/f"reframe_plan_edit_backup_{time_ns()}.json",prior)
                    if same_span:
                        from studio.server import preserve_edits

                        plan = {**ai,"entries":preserve_edits(prior,ai)}
            qc = timed(timings,"qc_final",lambda:audit(plan,tracks,repair=False))
            if options.benchmark_ai:
                save(work/"qc_report_ai_candidate.json",QCReport.model_validate(qc).model_dump(mode="json"))
                save(work/"reframe_plan_ai_candidate.json",ai)
            else:
                save(work/"qc_report.json",QCReport.model_validate(qc).model_dump(mode="json"))
                save(work/"reframe_plan_ai.json",ai)
                save(plan_path,plan)
        timings["peak_cuda_mib"] = round(torch.cuda.max_memory_allocated()/2**20,1)
        timings["peak_device_mib"] = peak_device(work)
    flags = [entry for entry in plan["entries"] if entry["needs_review"]]
    report = dict(source=str(source), first=plan["first"], frames=frame_count(plan),
                  source_range_frames=plan["frames"],
                  shots=len({entry["shot_id"] for entry in plan["entries"]}),
                  entries=len(plan["entries"]), flagged_shots=len({e["shot_id"] for e in flags}),
                  flagged_entries=len(flags), timings=timings)
    report["virtual_cuts"] = sum(entry.get("real_cut") is False for entry in plan["entries"])
    report["resumed_stages"] = checkpoint.reused if checkpoint else []
    if plan.get("version", 1) >= 2:
        report["director"] = plan.get("director_summary")
        report["analysis"] = plan.get("analysis_timings")
    version = plan.get("version",1)
    if version>=3:
        report["shot_decode"] = plan.get("shot_decode")
        report["shot_decode_seconds"] = plan.get("shot_decode_seconds")
        report["proxy_decode"] = plan.get("proxy_decode")
        if options.benchmark_ai or (work/"qc_report.json").is_file():
            if options.benchmark_ai:
                from pipeline.qc import timeline_report

                qc = timeline_report(plan)
            else:
                qc = read(work/"qc_report.json")
            report["qc"] = qc["breakdown"]
            report["crop_empty_space"] = qc.get("crop_empty_space")
            report["crop_subject_coverage"] = qc.get("crop_subject_coverage")
        report["vlm_critique"] = plan.get("vlm_critique")
    if not options.analyze_only:
        from pipeline.export_size import estimate
        from pipeline.render import export_filename, export_target, render

        suffix = "_benchmark" if options.benchmark_ai else ""
        output = work / (f"vertical_v{version}{suffix}.mp4" if version>=2 else "vertical.mp4")
        if options.output:
            output = export_target(work,export_filename(options.output))
            if output.is_dir() or output.is_symlink():
                raise ValueError("Choose a filename that does not point to a folder or link.")
            if output.exists() and not options.overwrite:
                raise FileExistsError(f"{output.name} already exists. Use a new name or explicitly pass --overwrite.")
        quality = "lossless" if options.lossless else options.quality
        prediction = estimate(plan,quality,options.normalize_audio,options.sharpen_zoom)
        capture = gpu_samples(work,append=True) if version>=5 else nullcontext()
        with capture:
            def export():
                with gpu_stage("NVENC export",EXPORT_FREE_MIB):
                    backend = render(plan,output,options.normalize_audio,quality=quality,
                                     sharpen_zoom=options.sharpen_zoom,overwrite=not options.output or options.overwrite)
                stat = output.stat()
                return {"backend":backend,"bytes":stat.st_size,"mtime_ns":stat.st_mtime_ns}

            if checkpoint:
                hasher = sha256(json.dumps([plan,quality,options.normalize_audio,options.sharpen_zoom,output.name],
                                           sort_keys=True).encode())
                for module in ("render.py","nvenc.py","geometry.py"):
                    hasher.update((Path("pipeline")/module).read_bytes())
                signature = hasher.hexdigest()[:16]
                key = f"render_{signature}"
                cached = checkpoint.folder/f"{key}.json"
                if output.is_file() and cached.is_file():
                    stat,prior = output.stat(),read(cached)
                    if (stat.st_size,stat.st_mtime_ns)!=(prior["bytes"],prior["mtime_ns"]):
                        checkpoint.state["stages"].pop(key,None)
                state = checkpoint.stage(timings,key,export,required=[output])
                timings["rendering"] = timings.pop(key)
            else:
                state = timed(timings,"rendering",export)
            report["render_backend"] = state["backend"]
        if version>=5:
            timings["peak_device_mib"] = peak_device(work)
        report["export_size"] = {**prediction,"actual_bytes":output.stat().st_size}
        report["quality"] = quality
        report["output"] = str(output)
    report["elapsed"] = round(perf_counter()-began,3)
    if version>=6:
        report = RunReport.model_validate(report).model_dump(mode="json")
    print(json.dumps(report, indent=2), flush=True)
    suffix = "_benchmark" if options.benchmark_ai else ""
    name = (f"{output.stem}_report.json" if options.output else
            f"run_report_v{version}{suffix}.json" if version>=2 else "run_report.json")
    save(work/name,report)
    return report


def main():
    from pipeline.planner import STYLES

    parser = argparse.ArgumentParser(description="Reframe local videos to 9:16")
    parser.add_argument("--input", type=Path, default=Path("input"), help="Video file or batch folder")
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--normalize-audio",action="store_true",help="Encode normalized AAC at -16 LUFS")
    parser.add_argument("--quality",choices=("mezzanine","high"),default="mezzanine")
    parser.add_argument("--lossless",action="store_true",help="Export literal lossless RGB H.264")
    parser.add_argument("--output",help="Custom MP4 filename in the project's work directory")
    parser.add_argument("--overwrite",action="store_true",help="Allow overwriting a named export")
    parser.add_argument("--style",choices=STYLES,default="cinema_balanced")
    parser.add_argument("--sharpen-zoom",action="store_true",help="Apply luma detail recovery to zoomed and 720p shots")
    parser.add_argument("--resume",action=argparse.BooleanOptionalAction,default=True,
                        help="Resume cached stages for the same input and analysis options")
    parser.add_argument("--force-reanalyze",action="store_true",help="Start a fresh analysis checkpoint")
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--keep-cache",action="store_true",help="Keep checkpoints and proxies (default)")
    cache.add_argument("--clean-cache",action="store_true",help="Clear project checkpoints before analysis")
    parser.add_argument("--workers-io",type=int,default=2,help="Concurrent batch input probes")
    parser.add_argument("--benchmark-ai",action="store_true",
                        help="Export the complete AI plan separately and retain Studio edits")
    parser.add_argument("--replace-baseline",action="store_true",
                        help="Back up the active plan once and replace it with the new AI baseline")
    parser.add_argument("--director-endpoint", help="Alternate loopback OpenAI-compatible VLM server")
    parser.add_argument("--director-model", choices=("Qwen3-VL-8B-Instruct",), default="Qwen3-VL-8B-Instruct",
                        help="Required model name for an alternate Director server")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--analyze-only", action="store_true")
    modes.add_argument("--render-only", action="store_true")
    modes.add_argument("--serve-ui", action="store_true")
    modes.add_argument("--studio", action="store_true")
    options = parser.parse_args()
    if options.start < 0 or (options.duration is not None and options.duration <= 0):
        parser.error("Start must be nonnegative and duration must be positive")
    if (options.render_only or options.serve_ui or options.studio) and (options.start or options.duration is not None):
        parser.error("The existing plan defines the time range")
    if options.workers_io<1:
        parser.error("--workers-io must be positive")
    if options.benchmark_ai and (options.render_only or options.analyze_only or options.serve_ui or options.studio or options.replace_baseline):
        parser.error("--benchmark-ai requires analysis and export")
    if options.output and (options.analyze_only or options.serve_ui or options.studio):
        parser.error("--output requires an export")
    if (options.render_only or options.serve_ui or options.studio) and (options.force_reanalyze or options.clean_cache):
        parser.error("Cache regeneration requires analysis")
    try:
        sources = inputs(options.input)
    except ValueError as exc:
        parser.error(str(exc))
    if options.studio:
        from studio.launcher import launch

        if len(sources)!=1:
            parser.error("Select one source video for Studio")
        path = Path("work")/sources[0].stem/"reframe_plan.json"
        if not path.is_file() or read(path).get("version",1)<3:
            parser.error("Run analysis before opening Studio")
        launch(path)
        return
    if options.serve_ui:
        import uvicorn
        from studio.server import create_app

        if len(sources)!=1:
            parser.error("Select one source video for Studio")
        path=Path("work")/sources[0].stem/"reframe_plan.json"
        if not path.is_file() or read(path).get("version",1)<3:
            parser.error("Run analysis before serving Studio")
        app = create_app(path)
        if not app.state.hardware_error:
            from studio.launcher import require_build

            require_build()
        uvicorn.run(app,host="0.0.0.0",port=8000)
        return
    preflight("NVENC export" if options.render_only else "analysis",
              EXPORT_FREE_MIB if options.render_only else ANALYSIS_FREE_MIB)
    config = Path("third_party/runtime/ultralytics")
    config.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(config)
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    mpl_config = Path("third_party/runtime/matplotlib")
    mpl_config.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_config)
    ort_cuda = Path("third_party/runtime/ort-gpu")
    if (ort_cuda/"onnxruntime").is_dir():
        sys.path.insert(0,str(ort_cuda))
    if len(sources)==1:
        run(sources[0],options)
        return
    from concurrent.futures import ThreadPoolExecutor
    from pipeline.media import streams

    results = []
    with ThreadPoolExecutor(max_workers=options.workers_io) as executor:
        probes = {source:executor.submit(streams,source) for source in sources}
        for source,probe in probes.items():
            try:
                if not any(row["codec_type"]=="video" for row in probe.result()):
                    raise ValueError("Source contains no video stream")
                report = run(source,options)
                results.append({"source":str(source),"status":"complete","report":report})
            except Exception as exc:
                results.append({"source":str(source),"status":"failed","error":str(exc)})
                print(f"{source}: {exc}",flush=True)
    save(Path("work/batch_report.json"),{"projects":results})
    if any(row["status"]=="failed" for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except HardwareError as exc:
        raise SystemExit(str(exc)) from None
