import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

import cv2
import numpy as np

from pipeline.director import request
from pipeline.media import read, save
from tests.studio_api_smoke import call, get, live, until
from tests.verify_v6 import check_export, check_warm_clicks, samples

WORK = Path("work/test_15m")
ENDPOINT = "/api/shot/ai-edit/preview"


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
    cast = doc["plan"]["scene_graph"]["nodes"][a["shot_id"]]["primary"]["cast_id"]
    sequential = preview(base,doc,pair,"unmerge")["proposed_entries"]
    doc = json.loads(call(base,"/api/plan","PUT",{"revision":doc["revision"],"entries":sequential})[1])
    result = preview(base,doc,a,f"Focus on the front-facing actor {cast} with no zoom and a locked camera",2355)
    print("Visual reframe", {k:v for k,v in result.items() if k!="proposed_entries"},flush=True)
    assert result["used_backend"]=="qwen3-vl" and result["affected_ids"]==[a["id"]],result
    selected = next(e for e in result["proposed_entries"] if e["id"]==a["id"])
    assert selected["zoom"]==1. and selected["interpolation"]=="static",(selected["zoom"],selected["interpolation"],selected.get("selected_track"))
    result = preview(base,doc,a,"Merge this and the next shot as a split screen and put the person from the next angle on top",2355)
    print("Visual merge", {k:v for k,v in result.items() if k!="proposed_entries"},flush=True)
    merged = result["proposed_entries"]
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

        def submit(prompt):
            press("e")
            assert js("document.activeElement.id==='ai-edit-prompt'")
            js(f"""(() => {{
                const p=document.activeElement;
                Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(p,{prompt!r});
                p.dispatchEvent(new Event('input',{{bubbles:true}}));
                p.form.requestSubmit();
            }})()""")
            until(lambda:js("!!document.querySelector('.ai-actions')"),15)

        until(lambda:js("Array.from(document.querySelectorAll('video')).filter(v=>v.readyState>=2).length===2"),30)
        submit("swap panels")
        assert shot_rows()==initial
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
        press("z",True)
        until(lambda:shot_rows()==initial,10)

    launch(path,verify=verify)
    print("Native preview playback, Discard, Accept, manual drag and exact two-step Undo passed.",flush=True)


def verify_baseline(plan):
    output = WORK/"vertical_v6.mp4"
    metrics = check_export(plan,output)
    entries = plan["entries"]
    assert all(e.get("clip_rate",0)==0 and e["zoom"]==1. for e in entries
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
