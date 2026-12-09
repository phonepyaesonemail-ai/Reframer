"""Regression and opt-in end-to-end checks on a copy of the Studio timeline."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch
from contextlib import contextmanager
from threading import Lock
from urllib.error import URLError

import numpy as np

from pipeline.ai_editor import ResidentEditor, fast_path
from pipeline.export_size import estimate
from pipeline.geometry import box_rect, pose
from pipeline.media import read, save, streams
from pipeline.planner import camera_path, solve_entry
from pipeline.qc import apply_tags
from tests.studio_api_smoke import call, get, live, until
from tests.test_ai_editor import preview
from tests.verify_v3 import packets, probe

WORK = Path("work/test_15m")


def motion_metrics(xs, active):
    xs = np.asarray(xs)
    v = np.diff(xs)*30
    v = v[active]
    direction = np.sign(v.sum())
    return {
        "pauses":int(np.sum(abs(v)<.015)),
        "reversals":int(np.sum(v*direction<-.015)),
        "peak_velocity_step":float(np.max(abs(np.diff(v)))),
        "jerk_rms":float(np.sqrt(np.mean((np.diff(xs,3)*30**3)**2))),
    }


class Cinematography(unittest.TestCase):
    def test_fast_closeup_glides_and_stationary_stays_locked(self):
        frames = np.arange(100)
        progress = np.clip((frames-18)/64,0,1)
        clean = .19+.62*(progress**3*(10-15*progress+6*progress**2))
        raw = clean+np.where(frames%4==0,.009,-.003)
        group = [dict(frame=int(f),x=float(x),y=.47,w=.12,h=.39,confidence=.95)
                 for f,x in zip(frames,raw)]
        shot = {"start":0,"end":99,"proxy_samples":[0,84],"grammar":"SINGLE_PORTRAIT"}
        entry = dict(start=0,end=99,selected_track=["faces",1])
        ratio = 9/16*1080/1920
        solve_entry(entry,shot,group,ratio,30,"cinema_balanced")
        after = np.array([pose(entry,int(f))[0] for f in frames])
        half = ratio/2
        rail = np.column_stack([np.maximum(half,raw+.06-half),np.minimum(1-half,raw-.06+half)])
        before = camera_path(raw,rail,30,.4,acceleration=.45*ratio)
        if before is None:
            before = camera_path(raw,np.tile([half,1-half],(len(raw),1)),30,.4,acceleration=.45*ratio)
            before = np.clip(before,rail[:,0],rail[:,1])
        moving = np.flatnonzero(np.diff(clean)>.003)
        active = slice(int(moving[0]),int(moving[-1])+1)
        old,new = motion_metrics(before,active),motion_metrics(after,active)
        print("Fast-pan synthetic",json.dumps({"before":old,"after":new}),flush=True)
        self.assertEqual((new["pauses"],new["reversals"]),(0,0))
        self.assertLess(new["jerk_rms"],old["jerk_rms"]*.45)
        self.assertLess(new["peak_velocity_step"],old["peak_velocity_step"])
        self.assertTrue(all(abs(x-c)+.06<half+.002 for x,c in zip(raw,after)))
        self.assertTrue(all(p["zoom"]==1. for p in entry["keyframes"]))
        for center in (.25,.5,.75):
            hold = dict(start=0,end=99,selected_track=["faces",1])
            solve_entry(hold,shot,[{**d,"x":center+(d["x"]-x)} for x,d in zip(clean,group)],
                        ratio,30,"cinema_balanced")
            self.assertEqual((hold["interpolation"],hold["keyframes"]),("static",[]))

    def test_structural_phrasing_stays_local(self):
        for prompt in ("static","lock the camera","don't zoom so much","keep both people",
                       "make it smoother","put the other guy on top","merge with next shot",
                       "merge prev split","reset","track his hands","follow the horse"):
            with self.subTest(prompt=prompt):
                self.assertIsNotNone(fast_path(prompt))

    def test_dead_resident_model_restarts_once(self):
        started,stopped,phases=[],[],[]

        @contextmanager
        def server(*_, **__):
            started.append(1)
            try:
                yield "http://127.0.0.1","model"
            finally:
                stopped.append(1)

        response = {"choices":[{"message":{"content":json.dumps({
            "operations":[],"assistant_reply":"Which subject?","clarification_choices":["First","Second"]})}}]}
        lock = Lock()
        editor = ResidentEditor(lock)
        with (patch("pipeline.ai_editor.local_server",server),patch("pipeline.ai_editor.Timer"),
              patch("pipeline.ai_editor.request",side_effect=[response,URLError("crashed"),response])):
            with lock:
                editor.complete(WORK,b"jpeg","","A visual request",{},phases.append)
                editor.complete(WORK,b"jpeg","","Another request",{},phases.append)
                self.assertEqual((len(started),len(stopped)),(2,1))
                self.assertIn("Restarting local AI Director…",phases)
                editor.close()


def native_checks(path):
    from studio.launcher import launch

    original = read(path)
    pair = next(e for e in original["entries"] if e["start"]==2338)
    rows = [{**pair,"needs_review":True,"approved":False},*original["entries"][32:35],original["entries"][36]]
    apply_tags(rows[0],rows[0]["qc_flags"])
    save(path,{**original,"entries":rows})
    saved_pair = read(path)["entries"][0]

    def verify(window):
        js = window.evaluate_js

        def press(key,ctrl=False):
            js(f"document.body.dispatchEvent(new KeyboardEvent('keydown',{{key:{key!r},ctrlKey:{str(ctrl).lower()},bubbles:true}}))")

        def entries():
            return read(path)["entries"]

        def click(label):
            assert js(f"""(() => {{const b=[...document.querySelectorAll('button')].find(b=>b.textContent.trim().startsWith({label!r})); if(b)b.click(); return !!b}})()"""),label

        def submit(prompt,selector=".ai-actions"):
            press("e")
            assert js("document.activeElement.id==='ai-edit-prompt'")
            js(f"""(() => {{
                const p=document.activeElement;
                Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(p,{prompt!r});
                p.dispatchEvent(new Event('input',{{bubbles:true}}));
                p.form.requestSubmit();
            }})()""")
            def visible():
                detail=js("""document.querySelector('.ai-editor [role="alert"]')?.textContent ??
                    [...document.querySelectorAll('.ai-editor [role="status"]')].find(
                        el=>!el.textContent.includes('Thinking')&&!el.textContent.includes('Preparing')
                           &&!el.textContent.includes('Starting')&&!el.textContent.includes('Waiting')
                           &&!el.textContent.includes('Reading'))?.textContent ?? ''""")
                if detail and not js(f"!!document.querySelector({selector!r})"):
                    raise AssertionError((prompt,detail))
                return js(f"!!document.querySelector({selector!r})")
            until(visible,70)

        until(lambda:js("document.querySelector('[data-studio-ready]') && document.querySelectorAll('video').length===2"),30)
        js("""(() => {
            const editor=document.querySelector('.ai-editor');
            window.studioPhases=[];
            new MutationObserver(()=>window.studioPhases.push(editor.querySelector('.ai-progress')?.textContent))
                .observe(editor,{childList:true,subtree:true,characterData:true});
        })()""")
        submit("Focus on the guy in the red shirt with no zoom")
        assert js("studioPhases.some(v=>v?.includes('Starting local AI Director'))")
        assert js("studioPhases.some(v=>v?.includes('Thinking'))")
        assert entries()[0]==saved_pair
        assert js("document.querySelector('.monitor-grid').textContent.includes('AI Preview')")
        press("Enter")
        until(lambda:entries()[0]!=saved_pair,10)
        assert entries()[0]["bottom_panel"]["cast_id"]==saved_pair["bottom_panel"]["cast_id"]
        press("z",True)
        until(lambda:entries()[0]==saved_pair,10)
        submit("Focus on the grey shirt in a tight static portrait")
        press("Enter")
        until(lambda:entries()[0]["top_panel"]["box"]["zoom"]>1.08,10)
        press("z",True)
        until(lambda:entries()[0]==saved_pair,10)
        submit("Put the other guy on top")
        press("Enter")
        until(lambda:entries()[0]["top_panel"]["shot_id"]==29,10)
        press("z",True)
        until(lambda:entries()[0]==saved_pair,10)

        click("All Shots")
        for i in range(1,4):
            press("]")
            until(lambda:js(f"document.querySelector('.inspector .pane-heading').textContent.includes('#{i+1}')"),5)
            if entries()[i]["mode"]=="split_stack":
                press("4")
                until(lambda:entries()[i]["mode"]=="crop",8)
            press("4") if i!=2 else click("Manual Split")
            row = until(lambda:r if (r:=entries()[i])["mode"]=="split_stack" else None,10)
            assert row["source"]=="manual_ui"
            _,_,w,h = original.get("active_rect",(0,0,original["width"],original["active_h"]))
            l,r = [box_rect(w,h,9/8,box["x"],box["y"],box["zoom"]) for box in (row["top_box"],row["bottom_box"])]
            assert l[0]+l[2]<=r[0] or i==1, (l,r)
            # Hand editing remains available after split creation, even for overlapping picks.
            js("""(() => {
                const input=document.querySelector('[aria-label="Position X value"]');
                input.focus(); input.value='.58'; input.blur();
            })()""")
            until(lambda:abs(entries()[i]["top_box"]["x"]-.58)<.02,10)
        original_split=entries()[3]
        submit("Don't zoom so much")
        press("Enter")
        until(lambda:entries()[3]["top_box"]["zoom"]<original_split["top_box"]["zoom"],5)
        press("z",True)
        until(lambda:entries()[3]==original_split,8)
        press("t")
        until(lambda:js("!!document.querySelector('.tracking-armed .tracking-banner button')"),4)
        assert js("document.querySelector('.transport').textContent.includes('T ON')")
        press("t")
        until(lambda:js("!document.querySelector('.tracking-banner')"),4)
        submit("Track his hands",".tracking-banner")
        assert js("document.querySelector('.tracking-banner').textContent.includes('hands')")
        click("Turn OFF")
        until(lambda:js("!document.querySelector('.tracking-banner')"),4)
        press("t"); press("Escape")
        until(lambda:js("!document.querySelector('.tracking-banner')"),4)
        click("Crop")
        until(lambda:entries()[3]["mode"]=="crop",8)
        click("Pick Tracking Point")
        until(lambda:js("!!document.querySelector('.tracking-banner')"),4)
        assert js("document.querySelector('.motion-state').textContent.includes('Static Lock')")
        press("Escape")
        press("]")
        until(lambda:js("document.querySelector('.motion-state').textContent.includes('Tracking Active')"),4)
        before=entries()[4]
        click("Lock Camera")
        until(lambda:entries()[4]["interpolation"]=="static",5)
        assert entries()[4]["keyframes"]==before["keyframes"]
        click("Resume Motion")
        until(lambda:entries()[4]["interpolation"]==before["interpolation"],5)
        moving=entries()[4]
        submit("Make it smoother")
        assert entries()[4]==moving
        press("Enter")
        until(lambda:len(entries()[4]["keyframes"])>len(moving["keyframes"]),5)
        press("z",True)
        until(lambda:entries()[4]==moving,8)

    launch(path,verify=verify)
    print("Native model reframe, crop preview/accept/Undo, manual split 33–35 and tracking picker checks passed.",flush=True)


def export_checks(path):
    p = read(path)
    with live(path,media=False) as base:
        start = monotonic()
        call(base,"/api/export","POST",{"quality":"lossless"},expected=202)
        until(lambda:get(base,"/api/export/status")["percent"]>0,45)
        cancelled_at = monotonic()
        call(base,"/api/export/cancel","POST",{})
        until(lambda:get(base,"/api/export/status")["state"]=="cancelled",4)
        print("Cancellation after encoder progress",round(monotonic()-cancelled_at,2),"s",flush=True)
        call(base,"/api/export","POST",{"quality":"lossless"},expected=202)
        progress=[]
        def completed():
            s=get(base,"/api/export/status")
            progress.append(s["percent"])
            assert s["state"]!="failed",s
            return s if s["state"]=="complete" else None
        status=until(completed,220)
        assert any(45<=n<=48 for n in progress),progress
        output=Path(status["output"])
        video,audio=streams(output)
        assert (video["pix_fmt"],video["color_range"],video["color_space"],int(video["nb_frames"]))==("gbrp","pc","gbr",3600)
        assert packets(output)==packets(p["source"],True)[:int(audio["nb_frames"])]
        data=probe(output,"-select_streams","v","-show_packets","-show_entries","packet=pts,flags")["packets"]
        assert [row["pts"] for row in data]==list(range(3600))
        assert all("K" in data[e["start"]]["flags"] for e in p["entries"])
        info=estimate(p,"lossless")
        assert info["low_bytes"]<=output.stat().st_size<=info["high_bytes"]
        output.replace(WORK/"v64_lossless_studio.mp4")
        print("Studio lossless",json.dumps(status),"total seconds",round(monotonic()-start,2),flush=True)


def candidate_checks():
    from pipeline.planner import plan, smooth_samples
    from pipeline.qc import audit
    from pipeline.render import render
    from pipeline.subjects import candidate_groups

    tracks = read(WORK/"tracks_v6.json")
    before = WORK/"reframe_plan_ai_before_v04.json"
    previous = read(before) if before.is_file() else None
    candidate = plan(tracks)
    audit(candidate,tracks)
    rows = candidate["entries"]
    assert sum(e["mode"]=="blur_fit" for e in rows)<=5
    assert all(e.get("clip_rate",0)==0 for e in rows if e["mode"]=="crop")
    assert any(e["shot_id"]==30 and e.get("two_shot_tracks") for e in rows)
    standoff, = [e for e in rows if e["shot_id"]==31]
    assert standoff["mode"]=="blur_fit" and {"BLUR_FIT","WIDE_TWO_SHOT"}<=set(standoff["qc_flags"])
    assert standoff["needs_review"] and standoff["facing_pair"]["center_span"]>.3
    assert next(e for e in rows if e["shot_id"]==32)["selected_track"]==["objects",1]
    metrics = {}
    for sid in (20,21,23,34,36):
        now = next(e for e in rows if e["shot_id"]==sid)
        prior = next(e for e in previous["entries"] if e["shot_id"]==sid) if previous else None
        frames = list(range(now["start"],now["end"]+1))
        g = candidate_groups(tracks["shots"][sid])[tuple(now["selected_track"])]
        x = np.interp(frames,[d["frame"] for d in g],[d["x"] for d in g])
        v = np.diff(smooth_samples(x,30))*30
        l = int(np.argmax(abs(v)))
        r,bearing = l+1,np.sign(v[l])
        while l>0 and v[l-1]*bearing>.05:
            l-=1
        while r<len(v) and v[r]*bearing>.05:
            r+=1
        after = motion_metrics([pose(now,f)[0] for f in frames],slice(l,r))
        assert after["pauses"]==after["reversals"]==0
        metrics[sid] = {"active_source_frames":[frames[l],frames[r]],"after":after}
        if prior:
            baseline = motion_metrics([pose(prior,f)[0] for f in frames],slice(l,r))
            assert after["jerk_rms"]<baseline["jerk_rms"]
            metrics[sid]["before"] = baseline
    save(WORK/"v64_pan_metrics.json",metrics)
    save(WORK/"v64_ai_candidate.json",candidate)
    output=WORK/"v64_ai_candidate.mp4"
    start=monotonic()
    backend=render(candidate,output,progress=lambda *_:None)
    video,audio=streams(output)
    assert int(video["nb_frames"])==3600 and packets(output)==packets(candidate["source"],True)[:int(audio["nb_frames"])]
    print("Fresh AI candidate",backend,round(monotonic()-start,2),"s",json.dumps(metrics),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--native",action="store_true")
    parser.add_argument("--export",action="store_true")
    parser.add_argument("--candidate",action="store_true")
    args=parser.parse_args()
    active=WORK/"reframe_plan.json"
    original=active.read_bytes()
    try:
        with TemporaryDirectory(dir=WORK,ignore_cleanup_errors=True) as tmp:
            path=Path(tmp)/active.name
            path.write_bytes(original)
            (path.parent/"tracks_v6.json").write_bytes((WORK/"tracks_v6.json").read_bytes())
            if args.native:
                native_checks(path)
                from tests.studio_reverse_smoke import main as reverse_smoke
                reverse_smoke()
            if args.export:
                path.write_bytes(original)
                export_checks(path)
            if args.candidate:
                path.write_bytes(original)
                with live(path,media=False) as base:
                    current = get(base,"/api/project")
                    shot = next(e for e in current["plan"]["entries"] if e["start"]==2521)
                    kept_both = preview(base,current,shot,"Keep both people")
                    assert kept_both["used_backend"]=="local"
                    both = next(e for e in kept_both["proposed_entries"] if e["id"]==shot["id"])
                    assert len(both["two_shot_tracks"])==2 and both["zoom"]==1.
                    assert path.read_bytes()==original
                    result = json.loads(call(base,"/api/replan","POST",{
                        "revision":current["revision"],"style":"documentary_steady"})[1])
                    kept = {e["id"]:e for e in result["plan"]["entries"]}
                    manual = [e for e in current["plan"]["entries"]
                              if e["source"]=="manual_ui" or e.get("split_kind")=="cross_shot" and e.get("approved")]
                    assert all(kept[e["id"]]==e for e in manual)
                    print("Style replan preserved",len(manual),"manual entries and approved split edits exactly.",flush=True)
                candidate_checks()
    finally:
        assert active.read_bytes()==original,"Saved Studio timeline changed"
        print("Saved plan SHA-256",sha256(original).hexdigest(),flush=True)


if __name__=="__main__":
    main()
