"""Exercise both native decoders, all sync modes, saved edits and undo on the actual reverse angles."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

import cv2
import numpy as np

from pipeline.media import read,save
from pipeline.geometry import composed_frame
from pipeline.video_io import FrameReader
from studio.launcher import launch
from tests.studio_api_smoke import call,get,live,until
from tests.verify_v6 import thumb


def main():
    project = Path("work/test_15m")
    plan = read(project/"reframe_plan_ai.json")
    pair = next(e for e in plan["entries"] if e.get("split_kind")=="cross_shot" and e["start"]<=2350<=e["end"])
    with TemporaryDirectory(dir="work/checks",ignore_cleanup_errors=True) as folder:
        path = Path(folder)/"reframe_plan.json"
        save(path,{**plan,"entries":[pair]})
        def check(window):
            js = window.evaluate_js
            def button(label):
                return js(f"""(() => {{const b=Array.from(document.querySelectorAll('button')).find(b=>b.textContent.trim()==={label!r}); if(b)b.click(); return !!b}})()""")
            def rows():
                return read(path)["entries"]
            until(lambda:js("document.querySelectorAll('video').length===2 && Array.from(document.querySelectorAll('video')).every(v=>v.readyState>=2)"),30)
            js("document.querySelector('button[aria-label=Play]').click()")
            until(lambda:js("!document.querySelector('audio').paused"),10)
            first = js("Array.from(document.querySelectorAll('video')).map(v=>v.currentTime)")
            sleep(.7)
            second = js("Array.from(document.querySelectorAll('video')).map(v=>v.currentTime)")
            assert all(.05<b-a<1. for a,b in zip(first,second)),(first,second)
            js("document.querySelector('button[aria-label=Pause]').click()")
            for title,mode in (("Lip-Sync Turn","lip_sync_turn"),("Condense Beat","condense_beat"),("Parallel Stretch","parallel_stretch")):
                assert button(title)
                until(lambda:rows()[0]["split_sync_mode"]==mode,10)
            assert button("Unmerge to Sequential Cuts")
            until(lambda:len(rows())==2,10)
            assert rows()==pair["merged_from_entries"],"Unmerge changed the original sequential cuts"
            assert js("document.querySelectorAll('video').length===1")
            js("document.querySelector('button[aria-label=Undo]').click()")
            until(lambda:len(rows())==1,10)
            assert button("Unmerge to Sequential Cuts")
            until(lambda:len(rows())==2,10)
            js("document.body.dispatchEvent(new KeyboardEvent('keydown',{key:'c',bubbles:true}))")
            until(lambda:js("!!document.querySelector('[aria-label^=\"Apply Merge reverse shot\"]')"),20)
            js("document.querySelector('[aria-label^=\"Apply Merge reverse shot\"]').click()")
            until(lambda:len(rows())==1,10)
            assert rows()[0]["merged_from_entries"]==pair["merged_from_entries"]
        launch(path,verify=check)
        with live(path,media=False) as base,FrameReader(plan["source"]) as source:
            result = get(base,"/api/project")
            row = result["plan"]["entries"][0]
            for mode in ("lip_sync_turn","parallel_stretch","condense_beat"):
                row.update(split_sync_mode=mode,end=(row["start"]+max(p["end"]-p["start"] for p in
                    (row["top_panel"],row["bottom_panel"])) if mode=="condense_beat" else row["bottom_panel"]["end"]))
                import json
                result = json.loads(call(base,"/api/plan","PUT",{"revision":result["revision"],"entries":[row]})[1])
                for f in (row["start"],(row["start"]+row["end"])//2,row["end"]):
                    png = call(base,f"/api/program/{row['id']}/{f}?rev={result['revision']}")[1]
                    actual = cv2.imdecode(np.frombuffer(png,np.uint8),1)
                    expected = composed_frame(source.read,plan,row,f)
                    error = np.abs(thumb(actual)-thumb(expected)).mean()
                    assert error<3,(mode,f,error)
        print("Both native panel decoders moved, all sync modes passed, Compare merged the pair, and Unmerge restored both original entries exactly.",flush=True)


if __name__=="__main__":
    main()

