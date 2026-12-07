"""Run the native-frame, export, API, and quality gates for the v5 benchmark."""
import json
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from pipeline.geometry import compose, pose
from pipeline.media import read, save, streams
from pipeline.planner import occupancy, subject_path
from pipeline.subjects import candidate_groups
from tests.studio_api_smoke import call, check_media, get, live, until
from tests.verify_v3 import packets, probe


def post(base, url, body, expected=200):
    return json.loads(call(base,url,"POST",body,expected=expected)[1])


def verify_export(work, plan):
    output = work/"vertical_v5.mp4"
    video,audio = streams(output)
    fps = Fraction(plan["fps"])
    assert (video["codec_name"],video["width"],video["height"],video["pix_fmt"]) == (
        "h264",1080,1920,"yuv420p")
    assert "h264_nvenc" in video.get("tags",{}).get("encoder","")
    assert video["color_space"]==video["color_transfer"]==video["color_primaries"]=="bt709"
    assert audio["codec_name"]=="aac"
    assert Fraction(video["duration"])==120 and Fraction(video["avg_frame_rate"])==fps
    frames = probe(output,"-select_streams","v","-show_frames","-show_entries",
                   "frame=key_frame,pts")["frames"]
    assert len(frames)==plan["frames"]==3600
    assert all(Fraction(video["time_base"])*f["pts"]==i/fps for i,f in enumerate(frames))
    assert all(frames[e["start"]-plan["first"]]["key_frame"] for e in plan["entries"])
    copied = packets(output)
    assert copied==packets(plan["source"],True)[:len(copied)]
    end = (copied[-1]["pts"]+copied[-1]["duration"])*Fraction(audio["time_base"])
    offset_ms = round(float(end-120)*1000,3)
    assert abs(offset_ms)<=1000*1024/int(audio["sample_rate"])
    captures = [cv2.VideoCapture(str(p)) for p in (plan["source"],output)]
    errors = []
    try:
        for entry in plan["entries"]:
            for frame in {entry["start"],entry["end"]}:
                captures[0].set(cv2.CAP_PROP_POS_FRAMES,frame)
                captures[1].set(cv2.CAP_PROP_POS_FRAMES,frame-plan["first"])
                a,source = captures[0].read()
                b,program = captures[1].read()
                assert a and b,(entry["id"],frame)
                expected = compose(source,plan,entry,frame)
                def small(array):
                    return cv2.resize(array,(54,96),interpolation=cv2.INTER_AREA).astype(np.float32)
                error = float(abs(small(program)-small(expected)).mean())
                assert error<8,(entry["id"],frame,error)
                errors.append(error)
    finally:
        for capture in captures:
            capture.release()
    return dict(frames=len(frames),fps=str(fps),audio_packets_identical=len(copied),
                audio_end_offset_ms=offset_ms,verified_cut_frames=len(errors),
                cuts=len(plan["entries"])-1,max_cut_thumbnail_mae=round(max(errors),3))


def verify_api(work, master, tracks, run):
    with live(work/"reframe_plan.json") as base:
        assert b"Reframer Apex Cinema Studio" in call(base,"/")[1]
        check_media(base,work/"edit_proxy.mp4")
        project = get(base,"/api/project")
        assert project["plan"]==master
        assert project["id"] in [item["id"] for item in get(base,"/api/projects")]
        assert get(base,f"/api/project?project={project['id']}")["revision"]==project["revision"]
        estimate = post(base,"/api/export/estimate",{})
        high = post(base,"/api/export/estimate",{"quality":"high","normalize_audio":True,"sharpen_zoom":True})
        lossless = post(base,"/api/export/estimate",{"quality":"lossless"})
        assert high["audio_bitrate"]==192000 and estimate["bytes"]<high["bytes"]<lossless["bytes"]
        actual = (work/"vertical_v5.mp4").stat().st_size
        assert estimate["low_bytes"]<=actual<=estimate["high_bytes"]
        assert estimate["bytes"]==run["export_size"]["bytes"]
        assert abs(estimate["bytes"]-actual)/actual<.15
    print("Verified HTTP ranges, project discovery, and exact benchmark estimate inputs",flush=True)
    sandbox = Path("work/checks")
    sandbox.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=sandbox) as folder:
        test = Path(folder)
        path = test/"reframe_plan.json"
        save(path,master)
        save(test/"tracks_v5.json",tracks)
        with live(path,media=False) as base:
            project = get(base,"/api/project")
            rows = project["plan"]["entries"]
            subject = next(e for e in rows if e["mode"]=="crop" and 50<=e["end"]-e["start"]<=95
                           and e.get("selected_track"))
            detection = min(candidate_groups(tracks["shots"][subject["shot_id"]])[
                tuple(subject["selected_track"])],key=lambda d:abs(d["frame"]-(subject["start"]+subject["end"])/2))
            rev = project["revision"]
            begun = perf_counter()
            action = post(base,"/api/shot/track-object",dict(
                revision=rev,id=subject["id"], seed_t_norm=(detection["frame"]-subject["start"])/
                (subject["end"]-subject["start"]),seed_x_norm=detection["x"],seed_y_norm=detection["y"]))
            track_seconds = perf_counter()-begun
            points = action["keyframes"]
            assert points[0]["t_norm"]==0 and points[-1]["t_norm"]==1 and len(points)>=8
            assert all(0<=p["x"]<=1 and 0<=p["y"]<=1 and 1<=p["zoom"]<=1.4 for p in points)
            assert all(a["t_norm"]<b["t_norm"] for a,b in zip(points,points[1:]))
            assert action["entry"]["source"]=="manual_ui"
            assert read(path)["entries"][rows.index(subject)]["keyframes"]==points
            rows = read(path)["entries"]
            approved = next(e for e in rows if e["id"]!=subject["id"] and e["mode"]=="crop")
            approved.update(approved=True,needs_review=False,flag_reason=None)
            edited = next(e for e in rows if e["mode"]=="crop" and e["id"] not in (subject["id"],approved["id"]))
            b = dict(x=.66,y=.49,zoom=1.23)
            edited.update(mode="split_stack",source="manual_ui",manual_flag=True,
                          top_box=dict(x=.31,y=.52,zoom=1.16),bottom_box=b)
            bad = [{**e,"source":"ai"} if e["id"]==edited["id"] else e for e in rows]
            call(base,"/api/plan","PUT",{"entries":bad,"revision":action["revision"]},expected=422)
            result = json.loads(call(base,"/api/plan","PUT",{
                "entries":rows,"revision":action["revision"]})[1])
            saved = {e["id"]:e for e in result["entries"]}
            assert {"SPLIT_STACK","MANUAL_FLAG"}<=set(saved[edited["id"]]["qc_flags"])
            assert any("BLUR_FIT" in e.get("qc_flags",[]) and e["needs_review"] for e in saved.values())
            flags = read(test/"qc_report.json")["breakdown"]
            assert flags["BLUR_FIT"]>0 and flags["SPLIT_STACK"]==flags["MANUAL_FLAG"]==1
            begun = perf_counter()
            switched = post(base,"/api/replan",{"revision":result["revision"],"style":"dynamic_action"})
            replan_seconds = perf_counter()-begun
            assert replan_seconds<2 and switched["plan"]["style"]=="dynamic_action"
            updated = {e["id"]:e for e in get(base,"/api/project")["plan"]["entries"]}
            for hold in (subject,approved,edited):
                assert updated[hold["id"]]==saved[hold["id"]]
            assert updated[edited["id"]]["bottom_box"]==b
            assert updated[subject["id"]]["keyframes"]==points
            assert updated[approved["id"]]["approved"]
            # Compare the monitor's canonical native PNG to the encoder's input.
            capture = cv2.VideoCapture(master["source"])
            try:
                test_entries = [updated[subject["id"]],updated[edited["id"]],
                                next(e for e in updated.values() if e["mode"]=="blur_fit")]
                for e in test_entries:
                    frame = (e["start"]+e["end"])//2
                    capture.set(cv2.CAP_PROP_POS_FRAMES,frame)
                    ok,image = capture.read()
                    assert ok
                    _,data = call(base,f"/api/program/{e['id']}/{frame}?rev={switched['revision']}")
                    pixels = cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_COLOR)
                    assert np.array_equal(pixels,compose(image,master,e,frame))
            finally:
                capture.release()
            print(f"Verified CoTracker3 ({track_seconds:.3f}s), re-plan ({replan_seconds:.3f}s), "
                  "layout flags and canonical program pixels",flush=True)
        # A real short export exercises byte convergence without touching the benchmark MP4.
        preview = {**master,"first":0,"frames":120}
        preview["entries"] = [{**master["entries"][0],"start":0,"end":119,
                               "mode":"crop","interpolation":"static","keyframes":[]}]
        save(path,preview)
        with live(path,media=False) as base:
            job = post(base,"/api/export",{"sharpen_zoom":True},expected=202)
            samples = [job["estimate"]["bytes"]]
            def progress():
                status = get(base,"/api/export/status")
                assert status["state"]!="failed",status
                samples.append(status["estimate"]["bytes"])
                return status if status["state"]=="complete" else None
            completed = until(progress,45)
            final_bytes = (test/"vertical_v5.mp4").stat().st_size
            assert len(samples)>2 and completed["estimate"]["bytes"]==final_bytes
            assert completed["estimate"]["actual_bytes"]==final_bytes
    return dict(track_seconds=round(track_seconds,3),replan_seconds=round(replan_seconds,3),
                canonical_preview_modes=3,live_size_final_bytes=final_bytes,
                estimated_bytes=estimate["bytes"],actual_bytes=actual)


def same_subject_comparison(old, new, tracks):
    """Compare both cameras around the same observed foreground boxes."""
    totals = np.zeros(4)
    frames_count = 0
    ratio = new["active_h"]*9/16/new["width"]
    baseline = {frame:e for e in old["entries"] if e["mode"]=="crop"
                for frame in range(e["start"],e["end"]+1)}
    for e in new["entries"]:
        key = tuple(e.get("selected_track") or ())
        if e["mode"]!="crop" or not key:
            continue
        shot = tracks["shots"][e["shot_id"]]
        samples = np.array([f for f in range(e["start"],e["end"]+1) if f in baseline])
        group = candidate_groups(shot).get(key,[])
        if not group or not len(samples):
            continue
        xy,_,width,height = subject_path(shot,key,group,samples)
        old_path = np.array([pose(baseline[f],int(f)) for f in samples])
        new_path = np.array([pose(e,int(f)) for f in samples])
        old_coverage,old_empty = occupancy(xy,width,height,old_path,ratio)
        new_coverage,new_empty = occupancy(xy,width,height,new_path,ratio)
        totals += [old_coverage.sum(),new_coverage.sum(),old_empty.sum(),new_empty.sum()]
        frames_count += len(samples)
    return dict(zip(("v3_subject_coverage","v5_subject_coverage","v3_empty_space","v5_empty_space"),
                    map(float,np.round(totals/frames_count,4))),matched_frames=frames_count)


def main():
    work = Path("work/test_15m")
    plan = read(work/"reframe_plan.json")
    raw = read(work/"reframe_plan_ai.json")
    tracks = read(work/"tracks_v5.json")
    run = read(work/"run_report_v5.json")
    baseline = read(work/"run_report_v3.json")
    assert raw["version"]==5 and not any(e["mode"]=="split_stack" for e in raw["entries"])
    assert 0<run["timings"]["peak_device_mib"]<10500
    assert len({e["shot_id"] for e in raw["entries"]})==38
    output = verify_export(work,plan)
    print("Verified 3,600 timestamps, cut boundaries, Rec.709 NVENC, and AAC packet hashes",flush=True)
    api = verify_api(work,plan,tracks,run)
    report = dict(v3_5=baseline,v5=run,quality=same_subject_comparison(
        read(work/"reframe_plan_ai_v3.json"),raw,tracks),export_verification=output,
        api_verification=api,automatic_split_stack=0)
    save(work/"benchmark_quality_v5.json",report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
