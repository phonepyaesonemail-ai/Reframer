"""Verify the local 120-second Phase 1 benchmark and hot Studio clicks."""
from contextlib import contextmanager
from fractions import Fraction
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from pipeline.geometry import compose, composed_frame
from pipeline.video_io import FrameReader
from pipeline.media import read, save, streams, tool
from pipeline.qc import PENALTIES, timeline_report
from pipeline.subjects import candidate_groups
from tests.studio_api_smoke import call, get, live
from tests.verify_v3 import packets, probe


@contextmanager
def samples(path,indices,width,height):
    selected = "+".join(f"eq(n,{i})" for i in indices)
    args = [tool("ffmpeg"),"-nostdin","-v","error","-threads","8","-i",str(path),
            "-map","0:v:0","-an","-vf",f"select='{selected}'","-fps_mode","passthrough",
            "-frames:v",str(len(indices)),"-threads","2","-pix_fmt","bgr24","-f","rawvideo","pipe:1"]
    with subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as process:
        try:
            def frames():
                for _ in indices:
                    data = process.stdout.read(width*height*3)
                    assert len(data)==width*height*3
                    yield np.frombuffer(data,dtype=np.uint8).reshape(height,width,3)
            yield frames()
        finally:
            if process.poll() is None:
                process.kill()


def thumb(image):
    return cv2.resize(image,(54,96),interpolation=cv2.INTER_AREA).astype(np.float32)


def check_export(plan,output):
    video,audio = streams(output)
    fps = Fraction(plan["fps"])
    assert video["codec_name"]=="h264" and "h264_nvenc" in video.get("tags",{}).get("encoder","")
    assert (video["width"],video["height"],video["pix_fmt"])==(1080,1920,"yuv420p")
    assert video["color_space"]==video["color_primaries"]==video["color_transfer"]=="bt709"
    assert Fraction(video["avg_frame_rate"])==fps and Fraction(video["duration"])==120
    frames = probe(output,"-select_streams","v","-show_frames","-show_entries",
                   "frame=key_frame,pts")["frames"]
    assert len(frames)==plan["frames"]==3600
    assert all(Fraction(video["time_base"])*f["pts"]==i/fps for i,f in enumerate(frames))
    assert all(frames[e["start"]-plan["first"]]["key_frame"] for e in plan["entries"])
    copied = packets(output)
    assert copied==packets(plan["source"],True)[:len(copied)]
    end = (copied[-1]["pts"]+copied[-1]["duration"])*Fraction(audio["time_base"])
    assert abs(float(end-120))<1024/int(audio["sample_rate"])
    checks = [(f,e) for e in plan["entries"] for f in sorted({e["start"],e["end"]} |
              ({e["top_panel"]["end"],e["bottom_panel"]["start"],(e["start"]+e["end"])//2}
               if e.get("split_kind")=="cross_shot" else set()))]
    indexes = [f for f,_ in checks]
    errors = []
    with FrameReader(plan["source"],cache=4) as angles,samples(plan["source"],indexes,plan["width"],plan["height"]) as source,samples(
            output,[f-plan["first"] for f in indexes],1080,1920) as program:
        for (f,e),image,encoded in zip(checks,source,program):
            reference = composed_frame(angles.read,plan,e,f) if e.get("split_kind")=="cross_shot" else compose(image,plan,e,f)
            error = float(abs(thumb(reference)-thumb(encoded)).mean())
            errors.append((error,f,e["mode"]))
    assert len(errors)==len(checks)
    return dict(fps=str(fps),frames=len(frames),idr_at_entry_starts=len(plan["entries"]),
                identical_aac_packets=len(copied),aac_tail_ms=round(float(end-120)*1000,3),
                max_cut_thumbnail_mae=round(max(errors)[0],4),
                worst_cut_frames=sorted(errors,reverse=True)[:5])


def check_warm_clicks(plan,tracks,tmp):
    path = tmp/"reframe_plan.json"
    save(path,plan)
    save(tmp/"tracks_v6.json",tracks)
    with live(path,media=False) as address:
        project = get(address,"/api/project")
        assert project["media"]["proxy"]=="ready"
        compatible = [e for e in plan["entries"] if e.get("selected_track") and
                      35<=e["end"]-e["start"]<=95 and e["mode"]=="crop"]
        target = min(compatible,key=lambda e:abs(e["end"]-e["start"]-65))
        groups = candidate_groups(tracks["shots"][target["shot_id"]])
        detection = min(groups[tuple(target["selected_track"])],
                        key=lambda d:abs(d["frame"]-(target["start"]+target["end"])/2))
        revision = project["revision"]
        timing = []
        for click in range(3):
            start = perf_counter()
            result = json.loads(call(address,"/api/shot/track-object","POST",{
                "id":target["id"],"revision":revision,
                "seed_t_norm":(detection["frame"]-target["start"])/(target["end"]-target["start"]),
                "seed_x_norm":detection["x"]+click*.003,"seed_y_norm":detection["y"]})[1])
            timing.append(round(perf_counter()-start,4))
            revision = result["revision"]
            points = result["keyframes"]
            assert points[0]["t_norm"]==0 and points[-1]["t_norm"]==1
            assert all(a["t_norm"]<b["t_norm"] for a,b in zip(points,points[1:]))
            assert len(points)>8 and result["entry"]["source"]=="manual_ui"
        base = read(path)
        revision = get(address,"/api/project")["revision"]
        previews = []
        for mode in ("crop","blur_fit"):
            e = next(e for e in base["entries"] if e["mode"]==mode)
            f = (e["start"]+e["end"])//2
            _,png = call(address,f"/api/program/{e['id']}/{f}?rev={revision}")
            assert png.startswith(b"\x89PNG") and cv2.imdecode(np.frombuffer(png,np.uint8),1).shape==(1920,1080,3)
            previews.append(mode)
    return dict(cold_click_seconds=timing[0],warm_click_seconds=timing[1:],preview_modes=previews)


def check_qc(plan,run):
    qc = timeline_report(plan)
    assert qc["breakdown"]==run["qc"]
    for key in ("flagged_shots","flagged_entries","crop_empty_space","crop_subject_coverage"):
        assert qc[key]==run[key],key
    weighted_score = 0
    for entry in qc["entries"]:
        score = max(0,100-sum(PENALTIES[flag] for flag in entry["qc_flags"]))
        assert entry["qc_score"]==score,entry["id"]
        weighted_score += score*(entry["end"]-entry["start"]+1)
    qc["frame_weighted_score"] = round(weighted_score/run["frames"],3)
    return qc


def main():
    work = Path("work/test_15m")
    plan = read(work/"reframe_plan_ai.json")
    run = read(work/"run_report_v6_benchmark.json")
    assert plan["version"]==6 and all(e.get("needs_review") for e in plan["entries"] if e["mode"] in {"split_stack","blur_fit"})
    assert run["render_backend"]=="ffmpeg_nvdec_filter_nvenc",run["render_backend"]
    resumed = run["resumed_stages"]
    assert {"ingest","vlm_director","point_tracking"}.issubset(resumed),resumed
    assert any(stage.startswith("render_") for stage in resumed),resumed
    qc = check_qc(plan,run)
    export = check_export(plan,Path(run["output"]))
    export["render_fps"] = round(export["frames"]/run["timings"]["rendering"],2)
    print(json.dumps(export),flush=True)
    with TemporaryDirectory(dir=Path("work/checks")) as folder:
        studio = check_warm_clicks(plan,read(work/"tracks_v6.json"),Path(folder))
    print(json.dumps(studio),flush=True)
    save(work/"phase1_verification_v6.json",{"export":export,"studio":studio,"qc":qc,"run":run})
    assert run["timings"]["rendering"]<=40,run["timings"]["rendering"]
    assert export["max_cut_thumbnail_mae"]<3.,export
    assert max(studio["warm_click_seconds"])<.5,studio


if __name__=="__main__":
    main()
