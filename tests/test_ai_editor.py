import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import sleep
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from pipeline.ai_editor import (AIEditPlan, NudgeCrop, ResidentEditor, SplitAndReframe, TrackFraming,
                                VisibleTrack, adjust_camera, execute)
from pipeline.director import request
from pipeline.media import read, save
from tests.studio_api_smoke import call, get, live, until
from tests.test_reverse_angles import fixture
from tests.verify_v6 import check_export, check_warm_clicks, samples

WORK = Path("work/test_15m")
ENDPOINT = "/api/shot/ai-edit/preview"


class AIEditorTests(unittest.TestCase):
    def test_rejects_absolute_coordinates(self):
        from pydantic import ValidationError

        with self.assertRaises(ValidationError):
            AIEditPlan.model_validate({
                "operations":[{"op":"reframe_track","track_id":1,"framing":"center",
                               "zoom":"no_zoom","motion":"static","x":.42,"y":.5}],
                "assistant_reply":"Centered the subject.","clarification_choices":[]})

    def test_nudge_preserves_manual_panel_keyframes(self):
        points = [dict(t_norm=0.,x=.4,y=.5,zoom=1.2),dict(t_norm=1.,x=.5,y=.5,zoom=1.2)]
        top = dict(start=10,end=19,box=dict(x=.4,y=.5,zoom=1.2),keyframes=deepcopy(points))
        row = dict(mode="split_stack",split_kind="cross_shot",split_sync_mode="parallel_stretch",
                   start=10,end=29,top_panel=top,bottom_panel=deepcopy(top))
        adjust_camera(row,14,NudgeCrop(op="nudge_crop",dx=.025,dy=0.,dzoom=0.,panel="top"),1)
        self.assertEqual(top["keyframes"],[{**p,"x":p["x"]+.025} for p in points])
        self.assertEqual(row["bottom_panel"]["keyframes"],points)

    def test_reset_restores_reverse_pair_from_one_angle(self):
        from pipeline.planner import plan

        tracks = fixture()
        baseline = plan(tracks)
        paired, = baseline["entries"]
        a,b = paired["merged_from_entries"]
        sequential = {**baseline,"entries":[a,b]}
        proposed,ids,_ = execute(sequential,b["id"],b["start"],["reset to ai"],tracks["shots"],
                                 baseline["entries"],{},"reset to ai")
        self.assertEqual(proposed,[paired])
        self.assertEqual(ids,sorted([a["id"],b["id"]]))

    def test_split_reframes_the_two_halves_independently(self):
        tracks = fixture()
        shot = tracks["shots"][0]
        shot["faces"] += [{**d,"x":.35,"id":2,"cast_id":"C2"} for d in shot["faces"]]
        row = dict(id=0,shot_id=0,start=shot["start"],end=shot["end"],mode="crop")
        plan = {**tracks,"entries":[row],"style":"cinema_balanced"}
        framing = TrackFraming(track_id=1,framing="center",zoom="no_zoom",motion="static")
        op = SplitAndReframe(op="split_and_reframe",at="midpoint",first=framing,second=framing)
        labels = {1:VisibleTrack(0,("faces",1),"C0","gray"),2:VisibleTrack(0,("faces",2),"C2","red")}
        proposed,ids,_ = execute(plan,0,110,[op],tracks["shots"],[],labels,
                                 "Start on the grey shirt then cut to the red shirt halfway")
        self.assertEqual([(r["start"],r["end"],r["selected_track"][1]) for r in proposed],
                         [(100,114,1),(115,130,2)])
        self.assertEqual(ids,[0,1])

    def test_five_minute_idle_timer_and_stale_expiry(self):
        from contextlib import contextmanager

        stopped = []

        @contextmanager
        def server(*args, **kwargs):
            self.assertEqual(kwargs["image_tokens"],448)
            try:
                yield "http://127.0.0.1","local-model"
            finally:
                stopped.append(True)

        result = {"choices":[{"message":{"content":json.dumps({"operations":[],
            "assistant_reply":"Which actor?","clarification_choices":["Focus on [1]","Focus on [2]"]})}}]}
        lock = Lock()
        editor = ResidentEditor(lock)
        with (patch("pipeline.ai_editor.local_server",server),
              patch("pipeline.ai_editor.request",return_value=result),
              patch("pipeline.ai_editor.Timer") as timer):
            with lock:
                editor.complete(WORK,b"jpeg","","Ambiguous request",{})
                stale = editor.generation
                editor.complete(WORK,b"jpeg","","Second request",{})
                current = editor.generation
            self.assertEqual(timer.call_args.args[0],300)
            editor.expire(stale)
            self.assertEqual(stopped,[])
            editor.expire(current)
            self.assertEqual(stopped,[True])


def preview(base, doc, entry, prompt, frame=None):
    return request(base,ENDPOINT,dict(revision=doc["revision"],id=entry["id"],prompt=prompt,
                                    frame=entry["start"] if frame is None else frame),timeout=240)


def fast_checks(base, path):
    doc = get(base,"/api/project")
    rows = deepcopy(doc["plan"]["entries"])
    crop = next(e for e in rows if e["mode"]=="crop")
    pair = next(e for e in rows if e.get("split_kind")=="cross_shot")
    before = path.read_bytes()
    timing = {}
    for prompt,row in (("no zoom",crop),("blur fit",crop),("nudge left",crop),
                       ("swap panels",pair),("unmerge",pair)):
        result = preview(base,doc,row,prompt)
        assert result["used_backend"]=="local" and result["proposed_entries"],result
        changed = next(e for e in result["proposed_entries"] if e["id"]==row["id"])
        assert result["latency_ms"]<50,result["latency_ms"]
        timing[prompt] = result["latency_ms"]
        if prompt=="swap panels":
            assert changed["top_panel"]==pair["bottom_panel"] and changed["bottom_panel"]==pair["top_panel"]
        if prompt=="unmerge":
            assert changed==pair["merged_from_entries"][0]
        if prompt=="nudge left":
            assert changed["x"]==max(0,crop["x"]-.04)
        if prompt=="no zoom":
            assert changed["zoom"]==1. and all(p["zoom"]==1. for p in changed.get("keyframes",[]))
        if prompt=="blur fit":
            assert changed["mode"]=="blur_fit"
    assert path.read_bytes()==before and not (path.parent/"ai_editor.log").exists()
    print("Fast paths in ms",timing,flush=True)


def visual_checks(base, path):
    doc = get(base,"/api/project")
    before = path.read_bytes()
    pair = next(e for e in doc["plan"]["entries"] if e["start"]==2338)
    a,b = pair["merged_from_entries"]
    sequential = preview(base,doc,pair,"unmerge")["proposed_entries"]
    doc = json.loads(call(base,"/api/plan","PUT",{"revision":doc["revision"],"entries":sequential})[1])
    result = preview(base,doc,a,"Focus on the man in the grey shirt with no zoom and a locked camera",2355)
    print("Visual reframe", {k:v for k,v in result.items() if k!="proposed_entries"},flush=True)
    assert result["used_backend"]=="qwen3-vl" and result["affected_ids"]==[a["id"]],result
    selected = next(e for e in result["proposed_entries"] if e["id"]==a["id"])
    assert selected["selected_track"]==a["selected_track"]
    assert selected["zoom"]==1. and selected["interpolation"]=="static",(selected["zoom"],selected["interpolation"],selected.get("selected_track"))
    for direction,row,frame in (("next",a,2355),("previous",b,2425)):
        result = preview(base,doc,row,f"Merge this with the {direction} shot as a split screen and put the red plaid shirt on top",frame)
        print("Visual merge",direction,{k:v for k,v in result.items() if k!="proposed_entries"},flush=True)
        merged = result["proposed_entries"]
        assert merged,result
        proposed = next(e for e in merged if e["id"]==a["id"])
        assert proposed["top_panel"]["shot_id"]==b["shot_id"] and proposed["bottom_panel"]["shot_id"]==a["shot_id"]
    result = preview(base,doc,a,"Follow his hands throughout the shot",2355)
    print("Visual handoff", {k:v for k,v in result.items() if k!="proposed_entries"},flush=True)
    assert result["handoff"]=="click_track" and not result["proposed_entries"],result
    assert get(base,"/api/project")["revision"]==doc["revision"]
    assert path.read_bytes()!=before
    call(base,"/api/plan","PUT",{"revision":doc["revision"],"entries":merged})
    call(base,"/api/export","POST",{},expected=202)
    status = until(lambda:s if (s:=get(base,"/api/export/status"))["state"] in {"complete","failed"} else None,120)
    assert status["state"]=="complete" and 0<status["peak_device_mib"]<10500,status
    print("Studio GPU handoff",status["peak_device_mib"],"MiB",status["seconds"],"s",flush=True)


def native_checks(path):
    from studio.launcher import launch

    plan = read(path)
    pair = next(e for e in plan["entries"] if e.get("split_kind")=="cross_shot")
    initial = [pair]
    save(path,{**plan,"entries":initial})

    def verify(window):
        js = window.evaluate_js

        def press(key, control=False):
            js(f"document.body.dispatchEvent(new KeyboardEvent('keydown',{{key:{key!r},ctrlKey:{str(control).lower()},bubbles:true}}))")

        def shot_rows():
            return read(path)["entries"]

        def submit(prompt, selector=".ai-actions"):
            press("e")
            assert js("document.activeElement.id==='ai-edit-prompt'")
            js(f"""(() => {{
                const p=document.activeElement;
                Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(p,{prompt!r});
                p.dispatchEvent(new Event('input',{{bubbles:true}}));
                p.form.requestSubmit();
            }})()""")
            until(lambda:js(f"!!document.querySelector({selector!r})"),15)

        until(lambda:js("Array.from(document.querySelectorAll('video')).filter(v=>v.readyState>=2).length===2"),30)
        js("""(() => {
            const c=document.querySelector('canvas[aria-label="Source framing canvas"]').getContext('2d');
            const stroke=c.strokeRect;
            c.strokeRect=function(...args) {
                if(this.getLineDash().join(',')==='6,4') window.studioSawGhost=true;
                return stroke.apply(this,args);
            };
        })()""")
        submit("swap panels")
        assert shot_rows()==initial
        until(lambda:js("window.studioSawGhost===true"),5)
        js("document.querySelector('button[aria-label=Play]').click()")
        until(lambda:js("!document.querySelector('audio').paused"),10)
        positions = js("Array.from(document.querySelectorAll('video')).map(v=>v.currentTime)")
        sleep(.6)
        assert all(b>a+.05 for a,b in zip(positions,js(
            "Array.from(document.querySelectorAll('video')).map(v=>v.currentTime)")))
        press("Escape")
        until(lambda:js("!document.querySelector('.ai-actions')"),5)
        assert shot_rows()==initial
        submit("unmerge")
        assert shot_rows()==initial
        press("Enter")
        accepted = pair["merged_from_entries"]
        until(lambda:shot_rows()==accepted,10)
        js("""(() => {
            const c=document.querySelector('canvas[aria-label="Source framing canvas"]');
            const r=c.getBoundingClientRect();
            const x=r.x+r.width*.42, y=r.y+r.height*.5;
            c.setPointerCapture=()=>{};
            for(const [name,dx] of [['pointerdown',0],['pointermove',32],['pointerup',32]])
                c.dispatchEvent(new PointerEvent(name,{pointerId:1,clientX:x+dx,clientY:y,bubbles:true,button:0,buttons:1}));
        })()""")
        until(lambda:shot_rows()!=accepted,10)
        press("z",True)
        until(lambda:shot_rows()==accepted,10)
        press("c")
        until(lambda:js("!!document.querySelector('[aria-label^=\"Apply Merge reverse shot\"]')"),20)
        js("""(() => {
            const fetchOriginal=window.fetch;
            window.fetch=function(url,options) {
                if(!String(url).includes('/api/shot/ai-edit/preview')) return fetchOriginal(url,options);
                window.fetch=fetchOriginal;
                return Promise.resolve(new Response(JSON.stringify({
                    proposed_entries:[],affected_ids:[],assistant_reply:'Click the hands to track them.',
                    clarification_choices:[],handoff:'click_track',used_backend:'qwen3-vl',latency_ms:1
                }),{headers:{'Content-Type':'application/json'}}));
            };
        })()""")
        submit("Follow his hands",".tracking-cursor")
        assert js("document.querySelector('.track-hint')?.textContent.includes('Click the hands')")
        press("Escape")
        press("z",True)
        until(lambda:shot_rows()==initial,10)

    launch(path,verify=verify)
    print("Native preview playback, Discard, Accept, manual drag and exact two-step Undo passed.",flush=True)


def verify_baseline(plan):
    output = WORK/"vertical_v6.mp4"
    metrics = check_export(plan,output)
    entries = plan["entries"]
    assert all(e["clip_rate"]==0 and e["zoom"]==1. and
               all(p["zoom"]==1. for p in e.get("keyframes",[])) for e in entries
               if e["mode"]=="crop" and e.get("shot_scale") in {"ECU","CU","MS"})
    pair = next(e for e in entries if e.get("split_kind")=="cross_shot")
    assert (pair["start"],pair["end"],pair["flag_reason"])==(2338,2467,"REVERSE_SHOT_MERGE")
    indices = [(e["start"]+e["end"])//2-plan["first"] for e in entries]
    cols,w,h = 8,148,258
    sheet = np.full(((len(entries)+cols-1)//cols*h,cols*w,3),23,dtype=np.uint8)
    with samples(output,indices,1080,1920) as frames:
        for i,(entry,frame) in enumerate(zip(entries,frames)):
            y,x = (i//cols)*h,(i%cols)*w
            sheet[y+4:y+212,x+15:x+132] = cv2.resize(frame,(117,208),interpolation=cv2.INTER_AREA)
            if entry["mode"]=="blur_fit":
                why = "OCR title" if entry["has_wide_text"] else "Wide composition"
            elif entry["mode"]=="split_stack":
                why = "Reverse angles"
            elif entry.get("flag_reason"):
                why = entry["flag_reason"].replace("_"," ").capitalize()
            else:
                why = "Tracked subject"
            for dy,label in ((229,f"#{i+1:02}  {entry['mode']}"),(246,why)):
                cv2.putText(sheet,label,(x+7,y+dy),cv2.FONT_HERSHEY_SIMPLEX,.40,(238,238,238),1,cv2.LINE_AA)
    assert cv2.imwrite(str(WORK/"v6_final_contact.jpg"),sheet)
    save(WORK/"v63_export_verification.json",metrics)
    print("Baseline export",metrics,flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live",action="store_true",help="Run the real model and Studio GPU export")
    parser.add_argument("--native",action="store_true",help="Run the native Studio preview and undo test")
    parser.add_argument("--baseline",action="store_true",help="Verify frame/audio parity and generate the contact sheet")
    parser.add_argument("--warm-track",action="store_true",help="Measure warm Click-to-Track latency")
    args = parser.parse_args()
    plan = read(WORK/"reframe_plan.json")
    modes = Counter(e["mode"] for e in plan["entries"])
    assert modes["blur_fit"]<=5 and modes["split_stack"]>=1
    if args.baseline:
        verify_baseline(plan)
    with TemporaryDirectory(dir=WORK) as folder:
        path = Path(folder)/"reframe_plan.json"
        save(path,plan)
        save(path.parent/"tracks_v6.json",read(WORK/"tracks_v6.json"))
        if args.live or not args.native:
            with live(path,media=args.live) as base:
                fast_checks(base,path)
                if args.live:
                    visual_checks(base,path)
        if args.native:
            save(path,plan)
            native_checks(path)
        if args.warm_track:
            print("Click-to-Track",check_warm_clicks(plan,read(WORK/"tracks_v6.json"),path.parent),flush=True)
    print("AI Shot Editor checks passed.",flush=True)


if __name__=="__main__":
    main()
