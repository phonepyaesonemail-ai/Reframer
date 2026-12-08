"""Full v6 adversarial tests and repeatable 120-second release benchmark."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from pipeline.depth_focus import score_tracks
from pipeline.director import Critique, apply_critique, classify, contact_sheet, inference_backend
from pipeline.eval_metrics import evaluate
from pipeline.geometry import framing_boxes
from pipeline.ingest import ingest_proxies
from pipeline.media import ff, read, save, streams
from pipeline.planner import plan
from pipeline.qc import audit
from pipeline.render import render
from pipeline.shots import detect
from pipeline.subjects import choose
from pipeline.text_guard import TextGuard
from pipeline.vad import dialogue_intervals, speech_intervals
from pipeline.video_io import FrameReader
from tests.test_checkpoint import CrashResume
from tests.verify_v3 import probe
from tests.verify_v6 import check_export, check_warm_clicks


def vfr_and_aspect(folder):
    source = folder/"mixed_vfr.mp4"
    ff(["-v","error","-f","lavfi","-i","testsrc2=s=240x180:r=30:d=2",
        "-f","lavfi","-i","smptebars=s=320x134:r=30:d=2",
        "-f","lavfi","-i","testsrc=s=320x180:r=30:d=2",
        "-f","lavfi","-i","sine=frequency=440:sample_rate=48000:duration=6",
        "-filter_complex","[0:v]pad=320:180:40:0[a];[1:v]pad=320:180:0:22[b];"
        "[a][b][2:v]concat=n=3:v=1:a=0,select='not(eq(mod(n,4),1))'[v]",
        "-map","[v]","-map","3:a","-fps_mode","vfr","-c:v","libx264","-c:a","aac",source])
    meta = detect(ingest_proxies(source,0,None,folder),folder)
    assert meta["vfr_normalized"]
    for row in meta["shots"]:
        row.update(faces=[],objects=[],proxy_samples=[0,1])
    planned = plan(meta)
    rects = [next(e for e in planned["entries"] if e["start"]<=round(seconds*float(Fraction(meta["fps"])))<=e["end"])
             .get("active_rect",[meta["active_x"],meta["active_y"],meta["active_w"],meta["active_h"]])
             for seconds in (1,3,5)]
    assert abs(rects[0][0]-40)<=4 and abs(rects[1][1]-22)<=4 and rects[2][:2]==[0,0],rects
    output = folder/"vfr_vertical.mp4"
    render(planned,output)
    video,audio = streams(output)
    fps = Fraction(meta["fps"])
    timestamps = probe(output,"-select_streams","v","-show_frames","-show_entries","frame=pts")["frames"]
    assert len(timestamps)==meta["frames"]
    assert all(Fraction(video["time_base"])*f["pts"]==i/fps for i,f in enumerate(timestamps))
    assert abs(Fraction(audio["duration"])-len(timestamps)/fps)<Fraction(1024,48000)
    return {"vfr_sync":"passed","mixed_aspect":"passed"}


def dialogue(x=.64):
    n = 144
    faces = [dict(id=k,frame=frame,sample=round(frame*25/30),x=c,y=.45,w=.07,h=.18,
                  confidence=.94,score=.95 if (frame//36)%2==k else .10,
                  eye_y=.39,face_visible=True,sharpness_score=.80,focus_weight=.80)
             for k,c in [(0,.30),(1,x)] for frame in range(n)]
    shot = dict(start=0,end=n-1,shot_id=0,faces=faces,objects=[],proxy_samples=[0,120],
                clause_boundaries=[36,72,108],has_wide_text=False,transition_in="none")
    return dict(version=6,width=1280,height=720,active_y=0,active_h=720,first=0,frames=n,
                fps="30",shots=[shot],audio=True,vocal_intervals=[[0,n]])


def ots_fixture():
    height,width = 180,320
    image = np.full((height,width,3),78,np.uint8)
    mask = np.zeros((height,width),np.uint8)
    cv2.ellipse(mask,(274,129),(60,95),0,0,360,1,-1)
    image[mask!=0] = 132
    image = cv2.GaussianBlur(image,(0,0),6.)
    y,x = np.indices((40,24))
    image[61:101,84:108] = ((x+y)%2*160+44).astype(np.uint8)[:,:,None]
    depth = np.where(mask,.85,.2).astype(np.float32)
    samples = [(i,image) for i in range(5)]
    face = [dict(id=0,sample=i,frame=i,x=.30,y=.45,w=.075,h=.22,confidence=.95,
                 score=.9) for i,_ in samples]
    shoulder = [dict(id=22,sample=i,frame=i,x=.85,y=.72,w=.40,h=.62,confidence=.99,score=1.,
                     class_id=0,face_visible=False) for i,_ in samples]
    shot = dict(faces=face,objects=shoulder,proxy_samples=[0,5])
    score_tracks(shot,samples,[depth]*5,[[([.85,.72,.40,.62],0,mask)]]*5)
    assert all(d.get("is_ots_occluder") for d in shoulder)
    assert choose(shot)[0]==("faces",0)


def non_dialogue_fixture():
    rate = 16000
    time = np.arange(4*rate,dtype=np.float32)/rate
    chamber_chord = sum(.12*np.sin(2*np.pi*frequency*time) for frequency in (220.,277.18,329.63))
    noise = np.random.default_rng(501).normal(0,.035,len(time)).astype(np.float32)
    pitch = 166+36*np.sin(2*np.pi*.7*time)+4*np.sin(2*np.pi*5*time)
    phase = 2*np.pi*np.cumsum(pitch)/rate
    sustained_vowel = .16*(np.sin(phase)+.44*np.sin(2*phase)+.28*np.sin(4*phase))
    rejected = {}
    for name,samples in (("instrumental",chamber_chord),("noise",noise),("sustained_vowel",sustained_vowel)):
        spans = dialogue_intervals(samples,speech_intervals(samples))
        rejected[name] = round(1-sum(end-start for start,end in spans)/len(samples),4)
    return rejected


def synthetic_suite(folder):
    gates = vfr_and_aspect(folder)
    gates["crash_resume"] = "passed"
    CrashResume().test_director_resume()

    project = dialogue(.78)
    result = plan(project)
    qc = audit(result,project)
    cuts = [e["start"] for e in result["entries"] if not e["real_cut"]]
    assert cuts or qc["breakdown"]["WIDE_TWO_SHOT"],result["entries"]
    assert qc["breakdown"]["MICRO_CUT"]==qc["breakdown"]["FAST_PAN"]==0
    assert all(e["mode"]!="split_stack" for e in result["entries"])
    gates["rapid_banter_2shot"] = {"virtual_cuts":cuts,"wide_suggestions":qc["breakdown"]["WIDE_TWO_SHOT"]}
    for detection in project["shots"][0]["faces"]:
        detection["score"] = .87
    held = plan(project)
    audit(held,project)
    assert held["entries"][0].get("suggested_split_stack")
    assert all(e["mode"]!="split_stack" for e in held["entries"])
    quiet = dialogue(.78)
    quiet["vocal_intervals"] = []
    quiet["shots"][0]["clause_boundaries"] = []
    assert all(e["real_cut"] for e in plan(quiet)["entries"])

    project = dialogue(.40)
    result = plan(project)
    entry = result["entries"][0]
    assert entry.get("framing_state")=="TWO_SHOT_MID",entry
    for frame in (0,72,143):
        left,_,width,_ = framing_boxes(result,entry,frame)[0]
        for x in (.30,.40):
            a,b = (x-.035)*1280,(x+.035)*1280
            assert max(0,min(left+width,b)-max(left,a))/(b-a)>=.95
    gates["two_shot_close"] = "passed"

    ots_fixture()
    gates["ots_dialogue"] = "passed"

    guard = TextGuard.__new__(TextGuard)
    images = [(i,np.zeros((180,320,3),np.uint8)) for i in range(5)]
    for y,mode in ((148,"crop"),(65,"blur_fit")):
        project = dialogue()
        shot = project["shots"][0]
        shot["faces"] = [d for d in shot["faces"] if d["id"]==0]
        calls = []
        def ocr(image,**_):
            calls.append(image.shape)
            return ([[[65,y],[255,y],[255,y+13],[65,y+13]]] if len(calls)==5 else []),None
        guard.detector = ocr
        guard.scan(shot,images,.316)
        assert len(calls)==5 and plan(project)["entries"][0]["mode"]==mode,shot["text_regions"]
    gates["subtitle_vs_title"] = "passed"

    entry = {"mode":"crop","qc_flags":["EDGE_CLIP"],"keyframes":[{"x":.1}]}
    fixed = {"mode":"crop","qc_flags":[]}
    choice = Critique(choice="C",clipped_face=True,reason="The wider crop keeps the face inside the frame.")
    assert apply_critique(entry,{"C":fixed},choice)=="applied" and "keyframes" not in entry
    gates["visual_candidate_acceptance"] = 1.
    gates["synthetic_non_dialogue_rejection"] = non_dialogue_fixture()
    return gates


def archive_phase1(work):
    for original, archived in (("reframe_plan_ai.json","reframe_plan_ai_phase1.json"),
                               ("vertical_v6_benchmark.mp4","vertical_v6_phase1.mp4")):
        if (work/archived).is_file():
            continue
        if not (work/original).is_file() or read(work/"reframe_plan_ai.json").get("whisper_device"):
            raise FileNotFoundError(f"Missing archived Phase 1 benchmark artifact {archived}")
        shutil.copy2(work/original,work/archived)


def compare(work,synthetic,cold_report=None):
    full = read(work/"run_report_v6_benchmark.json")
    original = read(cold_report) if cold_report else full
    assert all(original[key]==full[key] for key in ("source","first","frames"))
    actual = read(work/"reframe_plan_ai.json")
    tracks = read(work/"tracks_v6.json")
    assert any("narrative_beat" in e for e in actual["entries"]), "Full v6 run required"
    from pipeline.qc import validate_split_stack
    for entry in actual["entries"]:
        assert entry["editorial_decision"]["rejected_alternatives"]
        if entry["mode"] in {"split_stack","blur_fit"}:
            assert entry["needs_review"] and entry["editorial_decision"]["review_prompt"]
            validate_split_stack(entry,actual)
    angle = next(e for e in actual["entries"] if e["start"]<=2350<=e["end"])
    assert angle.get("split_kind")=="cross_shot" and angle["split_sync_mode"]=="parallel_stretch"
    pair = []
    for key in ("top_panel","bottom_panel"):
        panel = angle[key]
        node = tracks["scene_graph"]["nodes"][panel["shot_id"]]
        backs = [s for s in node["subjects"] if s["is_ots_occluder"]]
        assert backs and not node["primary"]["is_ots_occluder"]
        assert panel["box"]["x"]==node["primary"]["x"]
        pair.append(dict(source_shot=panel["shot_id"],span=[panel["start"],panel["end"]],grammar=node["grammar"],
                         chosen_x=panel["box"]["x"],occluders=[(s["id"],s["x"]) for s in backs]))
    print("Studio shots 25 and 26, identified by source timecode",json.dumps(pair),flush=True)
    assert all(e.get("narrative_beat") and e.get("framing_rationale") and "risk_note" in e for e in actual["entries"])
    export = check_export(actual,Path(full["output"]))
    with TemporaryDirectory(dir=Path("work/checks")) as folder:
        studio = check_warm_clicks(actual,tracks,Path(folder))
    runs = {
        "v5":(read(work/"run_report_v5.json"),read(work/"reframe_plan_ai_v5.json"),work/"vertical_v5.mp4"),
        "phase1":(read(work/"run_report_v6_final_render.json"),read(work/"reframe_plan_ai_phase1.json"),
                  work/"vertical_v6_phase1.mp4"),
        "full":(full,actual,Path(full["output"])),
    }
    results = {}
    for key,(report,plan_data,output) in runs.items():
        print(f"Independent program evaluation for {key}",flush=True)
        timing = report["timings"]
        stages = ("shot_detection","tracking_asd","visual_intelligence","pose_focus","vlm_director",
                  "point_tracking","qc_final","rendering")
        extras = ("planning","qc_first_pass","vlm_critique") if key=="v5" else (
            "ingest","audio_intelligence","framing_cinema_balanced")
        total = sum(timing[k] for k in (*stages,*extras))
        memory_source = read(work/"run_report_v6_cold_verified.json") if key=="phase1" else (
            original if key=="full" else report)
        evaluation_plan = {**plan_data,"edit_proxy":actual.get("edit_proxy"),
                           "proxy_origin":actual.get("proxy_origin",0)}
        results[key] = dict(timings=timing,stage_seconds=round(total,3),
                            projected_two_hour_stage_hours=round(total/60,3),
                            peak_device_mib=max(memory_source["timings"]["peak_device_mib"],
                                                timing["peak_device_mib"]),
                            peak_cuda_mib=max(memory_source["timings"]["peak_cuda_mib"],timing["peak_cuda_mib"]),
                            render_fps=round(report["frames"]/timing["rendering"],3),
                            perceptual=evaluate(evaluation_plan,output,tracks),qc=report.get("qc"))
        if key=="full":
            results[key]["elapsed"] = original["elapsed"]
            results[key]["projected_two_hour_wall_hours"] = round(original["elapsed"]/60,3)
            if cold_report:
                results[key]["cold_run_composition"] = "before final framing revision"
                results[key]["framing_recheck_elapsed"] = report["elapsed"]
                results[key]["resumed_stages"] = report["resumed_stages"]
    full_eval = results["full"]["perceptual"]
    critique = full.get("vlm_critique") or {}
    director = full.get("director") or {}
    speedup = results["v5"]["stage_seconds"]/results["full"]["stage_seconds"]
    gate = {
        "max_cut_thumbnail_mae_lt_3": export["max_cut_thumbnail_mae"]<3,
        "device_vram_lt_10500_mib": results["full"]["peak_device_mib"]<10500,
        "low_motion_static_ge_80_pct": (full_eval["static_lock_ratio"] or 0)>=.80,
        "text_clip_le_2_pct": full_eval["text_clip_rate"] is not None and full_eval["text_clip_rate"]<=.02,
        "nvenc_le_40_seconds": full["timings"]["rendering"]<=40,
        "warm_click_le_600_ms": max(studio["warm_click_seconds"])<=.6,
        "threefold_speedup": speedup>=3.,
        "eye_line_in_band_ge_90_pct": (full_eval["eye_line_in_band_rate"] or 0)>=.90,
        "zero_observed_head_clips": full_eval["head_clip_rate"]==0,
        "face_shoulder_clipping_le_2_pct": (full_eval["chin_torso_clip_rate"] if
                                           full_eval["chin_torso_clip_rate"] is not None else 1)<=.02,
        "jerk_below_v5": (full_eval["camera_jerk_rms"] is not None and
                          full_eval["camera_jerk_rms"]<results["v5"]["perceptual"]["camera_jerk_rms"]),
        "zero_micro_cuts": full_eval["micro_cut_rate"]==0,
        "zero_fast_pans": full["qc"]["FAST_PAN"]==0,
        "critique_fixes_adversarial_crop": synthetic["visual_candidate_acceptance"]>0,
        "non_dialogue_rejection_ge_95_pct": min(synthetic.get("synthetic_non_dialogue_rejection",
                                                             {"unmeasured":0}).values())>=.95,
        "vlm_under_30_seconds": full["timings"]["vlm_director"]+full["timings"]["vlm_critique"]<=30.,
        "neural_audio_le_8_seconds": full["analysis"]["vad_waveform"]<=8.,
        "small_low_conf_flags_le_3": full["qc"]["WIDE_SMALL_SUBJECT"]+full["qc"]["LOW_CONF"]<=3,
    }
    if (actual["width"],actual["height"],Fraction(actual["fps"]))==(1920,1080,Fraction(30)):
        gate["render_1080p30_at_least_200_fps"] = results["full"]["render_fps"]>=200
    result = dict(reverse_pair=pair,synthetic=synthetic,versions=results,export=export,studio=studio,gates=gate,
                  speedup_over_v5=round(speedup,3),director=director,
                  vlm_gating_savings=director.get("gated",0)/max(1,director.get("total",0)),
                  critique=critique,critique_acceptance=critique.get("applied",0)/max(1,critique.get("requested",0)),
                  virtual_cuts=full.get("virtual_cuts"),flagged_shots=full["flagged_shots"],
                  speech=dict(whisper_device=tracks.get("whisper_device"),words=len(tracks.get("transcript",[])),
                              speaker_spans=len(tracks.get("audio_speakers",[])),
                              music_rejected_seconds=tracks.get("music_rejected_seconds")))
    save(work/"benchmark_v6.json",result)
    print(json.dumps(result,indent=2),flush=True)
    return all(gate.values())


def probe_director_runtime(work):
    from cli import gpu_samples, peak_device

    tracks = read(work/"tracks_v6.json")
    selected = [s for s in tracks["shots"] if s.get("vlm_requested")][:2]
    if len(selected)!=2:
        raise RuntimeError("The runtime probe needs two ambiguous shots from the full benchmark")
    folder = Path(tracks["edit_proxy"]).parent
    with FrameReader(folder/"proxy.mp4") as reader:
        sheets = [contact_sheet(reader,shot,tracks) for shot in selected]
    options = ("REFRAMER_FLASH_ATTENTION","REFRAMER_DIRECTOR_PARALLEL")
    prior = {key:os.environ.get(key) for key in options}
    results = []
    try:
        for flash,slots in (("off",1),("on",1),("on",2)):
            if slots==2 and results[-1]["peak_device_mib"]>9000:
                break
            os.environ.update(dict(zip(options,(flash,str(slots)))))
            run = work/"director_runtime"/f"{flash}_{slots}"
            run.mkdir(parents=True,exist_ok=True)
            started = perf_counter()
            with gpu_samples(run),inference_backend(run/"llama.log",None,"Qwen3-VL-8B-Instruct") as complete:
                loaded = perf_counter()
                def evaluate_one(job):
                    shot,(jpeg,labels,telemetry) = job
                    context = {"dialogue":shot.get("transcript","")[:160],"storyboard":[]}
                    return classify(complete,jpeg,labels,telemetry,context,shot.get("has_wide_text",False))
                with ThreadPoolExecutor(max_workers=slots) as pool:
                    decisions = list(pool.map(evaluate_one,zip(selected,sheets)))
                inferred = perf_counter()
            results.append(dict(flash_requested=flash,parallel_slots=slots,shot_ids=[s["shot_id"] for s in selected],
                                decisions=len(decisions),startup_seconds=round(loaded-started,3),
                                request_seconds=round(inferred-loaded,3),peak_device_mib=peak_device(run)))
    finally:
        for key,value in prior.items():
            if value is None:
                os.environ.pop(key,None)
            else:
                os.environ[key] = value
    save(work/"director_runtime_v6.json",results)
    print(json.dumps(results,indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-only",action="store_true")
    parser.add_argument("--reuse-run",action="store_true",help="Evaluate an existing Full v6 export")
    parser.add_argument("--cold-report",type=Path,help="Cold run report if the export was revised with --resume")
    parser.add_argument("--probe-vlm-only",action="store_true",help="Benchmark local VLM runtime configurations")
    args = parser.parse_args()
    os.environ.setdefault("YOLO_CONFIG_DIR","third_party/runtime/ultralytics")
    os.environ.setdefault("YOLO_OFFLINE","true")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    work = Path("work/test_15m")
    if args.probe_vlm_only:
        probe_director_runtime(work)
        return
    Path("work/checks").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=Path("work/checks")) as folder:
        synthetic = synthetic_suite(Path(folder))
    print(json.dumps(synthetic),flush=True)
    if args.synthetic_only:
        return
    archive_phase1(work)
    if not args.reuse_run:
        subprocess.run([sys.executable,"-u","cli.py","--input","input/test_15m.mp4","--start","0",
                        "--duration","120","--benchmark-ai","--force-reanalyze"],check=True)
    if not compare(work,synthetic,args.cold_report):
        raise SystemExit(1)


if __name__=="__main__":
    main()
