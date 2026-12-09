"""Check 3x camera geometry, independent panel animation and real Studio exports."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
from pydantic import ValidationError

from pipeline.ai_editor import ReframeTrack, VisibleTrack, execute, fast_path
from pipeline.geometry import (
    box_rect, clamp_pose, composed_frame, framing_boxes, panel_rect, resolve_panel_frame,
)
from pipeline.media import ff, read, save, streams
from pipeline.nvenc import source_boxes
from pipeline.planner import STYLES
from pipeline.schemas import PlanEntry
from pipeline.video_io import FrameReader
from tests.studio_api_smoke import call, get, live, until
from tests.test_ai_editor import preview
from tests.test_reverse_angles import fixture
from tests.verify_v3 import packets, probe
from tests.verify_v6 import thumb

WORK = Path("work/test_15m")


def camera(x,y,zoom,finish=None):
    pose = dict(x=x,y=y,zoom=zoom)
    if finish:
        pose.update(interpolation="linear",keyframes=[
            dict(t_norm=0.,x=x,y=y,zoom=zoom),
            dict(zip(("t_norm","x","y","zoom"),(1.,*finish)))])
    return pose


def timeline(source):
    def shot(ident, first,last, transform):
        return dict(id=ident,shot_id=ident,start=first,end=last,mode="crop",
                    source="manual_ui",needs_review=False,**transform)
    a = shot(0,0,19,camera(0.,0.,3.))
    b = shot(1,20,39,camera(1.,1.,1.,(1.,0.,3.)))
    same = {**shot(2,40,59,{}),"mode":"split_stack","split_kind":"same_shot",
            "top_box":camera(0.,1.,1.8,(1.,0.,3.)),"bottom_box":camera(1.,0.,2.6,(0.,1.,1.2))}
    left = shot(3,60,74,camera(.5,.5,1.))
    right = shot(4,75,89,camera(.5,.5,1.))
    def panel(entry,box,rect):
        return {**{k:entry[k] for k in ("shot_id","start","end")},
                "box":{k:box[k] for k in ("x","y","zoom")},
                "interpolation":box["interpolation"],"keyframes":box["keyframes"],"active_rect":rect}
    cross = {**left,"end":89,"mode":"split_stack","split_kind":"cross_shot","split_sync_mode":"parallel_stretch",
             "top_panel":panel(left,camera(1.,0.,1.2,(0.,1.,3.)),[8,6,624,348]),
             "bottom_panel":panel(right,camera(0.,1.,2.6,(1.,0.,1.0)),[16,8,608,344]),
             "merged_from_entries":[left,right]}
    return dict(version=6,source=str(source),edit_proxy=str(source),proxy_origin=0,first=0,frames=90,
                width=640,height=360,active_h=360,active_y=0,crop_w=202,fps="60",audio=True,
                style="cinema_balanced",entries=[a,b,same,cross],scene_graph={"edges":[{"shots":[3,4]}],"nodes":[]})


class ZoomGeometry(unittest.TestCase):
    def test_limits_preserve_crop_and_panel_geometry(self):
        for width,height in ((1920,1080),(3840,2160),(1001,719),(700,1001)):
            plan=dict(width=width+32,height=height+12,active_y=0,active_h=height+12)
            entry=dict(active_rect=[14,6,width,height])
            for aspect in (9/16,9/8):
                for zoom in (1.,1.2,1.8,2.2,2.6,3.):
                    for x,y in ((0.,0.),(0.,1.),(1.,0.),(1.,1.)):
                        cx,cy,z=clamp_pose(plan,x,y,zoom,aspect,entry)
                        r=box_rect(width,height,aspect,x,y,z)
                        half_w=r[2]/(2*width)
                        half_h=r[3]/(2*height)
                        self.assertAlmostEqual(cx,half_w if x==0 else 1-half_w)
                        self.assertAlmostEqual(cy,half_h if y==0 else 1-half_h)
                        self.assertEqual(r,box_rect(width,height,aspect,cx,cy,z))
                        l,t,w,h=r
                        self.assertTrue(0<=l<=width-w and 0<=t<=height-h)
                        self.assertLessEqual(abs(w-h*aspect),(1+aspect)/2+1e-9)

    def test_schema_bounds_order_and_conservative_auto_styles(self):
        p=timeline("ignored.mp4")
        self.assertLessEqual(max(v.zoom for v in STYLES.values()),1.4)
        for e in p["entries"]:
            self.assertEqual(PlanEntry.model_validate(e).model_dump(exclude_unset=True,mode="json"),e)
        for target in ("top_box","bottom_panel"):
            row=deepcopy(p["entries"][2 if target=="top_box" else 3])
            row[target]["keyframes"][-1]["zoom"]=3.01
            with self.assertRaises(ValidationError):
                PlanEntry.model_validate(row)
        self.assertIsNotNone(fast_path("zoom to 2.2x on top panel"))

    def test_numeric_zoom_in_a_subject_reframe_accepts_three_x(self):
        tracks=fixture()
        shot=tracks["shots"][0]
        top=camera(.25,.5,1.2)
        bottom=camera(.75,.5,1.4)
        row=dict(id=0,shot_id=0,start=shot["start"],end=shot["end"],mode="split_stack",
                 split_kind="same_shot",top_box=top,bottom_box=bottom,source="manual_ui")
        plan={**tracks,"entries":[row],"style":"cinema_balanced"}
        labels={1:VisibleTrack(0,("faces",1),"C0","red")}
        op=ReframeTrack(op="reframe_track",track_id=1,framing="center",zoom="tight",motion="static")
        proposed,_,_=execute(plan,0,110,[op],tracks["shots"],[],labels,
                             "Focus on the red shirt on the top panel and zoom to 3.00x.")
        self.assertEqual(proposed[0]["top_box"]["zoom"],3.)
        self.assertEqual(proposed[0]["bottom_box"],bottom)

    def test_panel_curves_interpolate_independently(self):
        p=timeline("ignored.mp4")
        same,cross=p["entries"][2:]
        a0,b0=framing_boxes(p,same,40)
        a1,b1=framing_boxes(p,same,59)
        self.assertLess(a1[2],a0[2])
        self.assertGreater(b1[2],b0[2])
        for key in ("top_panel","bottom_panel"):
            f0,f1=(resolve_panel_frame(cross,key,i) for i in (60,89))
            r0,r1=[panel_rect(p,cross[key],f) for f in (f0,f1)]
            self.assertEqual(r1[2]<r0[2],key=="top_panel")


def export_checks(path):
    plan=read(path)
    with live(path,media=False) as base,FrameReader(plan["source"],cache=32) as reader:
        doc=get(base,"/api/project")
        for index,field,prompt in ((0,None,"zoom to 2.2x"),(2,"top_box","zoom to 2.2x on top panel"),
                                   (3,"bottom_panel","zoom to 2.6x on bottom B panel")):
            e=plan["entries"][index]
            result=preview(base,doc,e,prompt,(e["start"]+e["end"])//2)
            assert result["used_backend"]=="local" and result["proposed_entries"],result
            proposed=result["proposed_entries"][index]
            if field:
                untouched={"top_box":"bottom_box","bottom_panel":"top_panel"}[field]
                assert e[untouched]==proposed[untouched]
                assert any(k["zoom"]==float(prompt.split()[2][:-1]) for k in proposed[field]["keyframes"])
            else:
                assert proposed["zoom"]==2.2
        refused=preview(base,doc,plan["entries"][2],"zoom to 3.1x on bottom panel",41)
        assert not refused["proposed_entries"] and "3.00x" in refused["assistant_reply"],refused
        invalid=deepcopy(plan["entries"])
        invalid[2]["bottom_box"]["zoom"]=3.001
        call(base,"/api/plan","PUT",{"revision":doc["revision"],"entries":invalid},expected=422)
        changed=deepcopy(plan["entries"])
        changed[0]["zoom"]=2.15
        edit=json.loads(call(base,"/api/plan","PUT",{"revision":doc["revision"],"entries":changed})[1])
        assert get(base,"/api/project")["plan"]["entries"][0]["zoom"]==2.15
        edit=json.loads(call(base,"/api/plan","PUT",{"revision":edit["revision"],"entries":plan["entries"]})[1])
        revision=edit["revision"]
        references={}
        for e in plan["entries"]:
            for f in (e["start"],(e["start"]+e["end"])//2,e["end"]):
                png = call(base,f"/api/program/{e['id']}/{f}?rev={revision}")[1]
                image=cv2.imdecode(np.frombuffer(png,np.uint8),1)
                expected=thumb(composed_frame(reader.read,plan,e,f))
                actual=thumb(image)
                assert np.abs(expected-actual).mean()<3.5,(e["id"],f,np.abs(expected-actual).mean())
                references[f]=actual
        for quality in ("mezzanine","high","lossless"):
            call(base,"/api/export","POST",{"quality":quality},expected=202)
            def complete():
                status=get(base,"/api/export/status")
                assert status["state"]!="failed",status
                return status if status["state"]=="complete" else None
            status=until(complete,60)
            assert "nvenc" in status["backend"],status
            output=Path(status["output"])
            video,audio=streams(output)
            assert video["avg_frame_rate"]=="60/1" and int(video["nb_frames"])==90
            assert audio["codec_name"]=="aac"
            copied=packets(output)
            assert copied and copied==packets(plan["source"])[:len(copied)]
            assert video["pix_fmt"]==("gbrp" if quality=="lossless" else "yuv420p")
            pts=probe(output,"-select_streams","v","-show_packets","-show_entries","packet=pts")["packets"]
            assert [v["pts"] for v in pts]==list(range(90))
            with FrameReader(output) as rendered:
                errors={f:round(float(np.abs(thumb(rendered.read(f))-expected).mean()),3)
                        for f,expected in references.items()}
            print(quality,"max preview MAE",max(errors.values()),errors,flush=True)
            assert max(errors.values())<3.5,(quality,errors)


def native_checks(path):
    from studio.launcher import launch

    plan=read(path)
    def verify(window):
        js=window.evaluate_js
        def press(key,ctrl=False,shift=False):
            js(f"document.body.dispatchEvent(new KeyboardEvent('keydown',{{key:{key!r},ctrlKey:{str(ctrl).lower()},shiftKey:{str(shift).lower()},bubbles:true}}))")
        def click(label):
            assert js(f"""(() => {{const b=[...document.querySelectorAll('button')].find(b=>b.textContent.trim().startsWith({label!r})); if(b)b.click();return !!b}})()"""),label
        def numeric(label,value):
            js(f"""(() => {{const el=document.querySelector('[aria-label="{label} value"]');
                            el.focus(); el.value={value!r}; el.blur()}})()""")
        def slider(value):
            js(f"""(() => {{
                const input=document.querySelector('input[type=range][aria-label=Zoom]');
                Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(input,{value!r});
                input.dispatchEvent(new InputEvent('input',{{bubbles:true}}));
                input.dispatchEvent(new PointerEvent('pointerup',{{bubbles:true}}));
            }})()""")
        def location(index):
            until(lambda:js(f"document.querySelector('.inspector .pane-heading').textContent.trim().endsWith('#{index}')"),8)
        def row(i):
            return read(path)["entries"][i]
        def resize(i,panel=0):
            entry=row(i)
            frame=entry["start"]
            if entry.get("split_kind")=="cross_shot":
                field=("top_panel","bottom_panel")[panel]
                rect=panel_rect(plan,entry[field],resolve_panel_frame(entry,field,frame))
            else:
                rect=source_boxes(plan,entry,frame)[panel]
            js(f"""(() => {{
                const c=document.querySelector('[aria-label="Source framing canvas"]');
                const rect=c.getBoundingClientRect(), w=Math.min(rect.width,rect.height*640/360), h=w*360/640;
                const [x,y,cw,ch]={list(rect)};
                const left=rect.x+(rect.width-w)/2+x*w/640, top=rect.y+(rect.height-h)/2+y*h/360;
                c.setPointerCapture=()=>{{}};
                for(const [kind,dx,dy] of [['down',0,0],['move',.5,.5],['up',.5,.5]])
                    c.dispatchEvent(new PointerEvent('pointer'+kind,{{button:0,pointerId:1,bubbles:true,
                        clientX:left+cw*w*dx/640,clientY:top+ch*h*dy/360}}));
            }})()""")
        def live_draw(i,minimum_frames):
            js("""(() => {
                window.liveRects=[];
                const ctx=document.querySelector('[aria-label="Vertical program preview"]').getContext('2d');
                if(!window.zoomDraw){
                    window.zoomDraw=ctx.drawImage.bind(ctx);
                    ctx.drawImage=(...args)=>{
                        if(args.length===9)window.liveRects.push([
                            [...document.querySelectorAll('video')].indexOf(args[0]),args[6],args.slice(1,5)]);
                        window.zoomDraw(...args);
                    };
                }
                document.querySelector('button[aria-label=Play]').click();
            })()""")
            until(lambda:js(f"new Set(window.liveRects.map(a=>a[2].join(','))).size>={minimum_frames}"),10)
            js("document.querySelector('button[aria-label=Pause]')?.click()")
            actual=js("window.liveRects")
            entry=row(i)
            destinations=sorted({r[1] for r in actual})
            assert len(destinations)==(2 if i>=2 else 1),actual
            for panel,destination in enumerate(destinations):
                frames=range(entry["start"],entry["end"]+1)
                if i==3:
                    field=("top_panel","bottom_panel")[panel]
                    expected={panel_rect(plan,entry[field],resolve_panel_frame(entry,field,f)) for f in frames}
                else:
                    expected={source_boxes(plan,entry,f)[panel] for f in frames}
                matches={(decoder,tuple(rect)) for decoder,y,rect in actual if y==destination}
                assert matches and all(rect in expected for _,rect in matches),(i,panel,matches)
                assert {decoder for decoder,_ in matches}==({1-panel} if i==3 else {0}),actual
        until(lambda:js("!!document.querySelector('[data-studio-ready]') && document.querySelector('video').readyState>=2"),25)
        assert js("document.querySelector('input[type=range][aria-label=Zoom]').max==='3'")
        click("All Shots")
        numeric("Zoom","2.15")
        until(lambda:row(0)["zoom"]==2.15,8)
        press("z",True)
        until(lambda:row(0)["zoom"]==3.,8)
        press("z",True,True)
        until(lambda:row(0)["zoom"]==2.15,8)
        resize(0)
        until(lambda:row(0)["zoom"]==3.,8)
        press("z",True)
        until(lambda:row(0)["zoom"]==2.15,8)
        press("]"); location(2)
        js("""document.querySelector('button[aria-label="Loop shot"]').click()""")
        live_draw(1,4)
        press("]"); location(3)
        click("Top A")
        numeric("Zoom","2.20")
        until(lambda:row(2)["top_box"]["keyframes"][0]["zoom"]==2.2,8)
        resize(2)
        until(lambda:row(2)["top_box"]["keyframes"][0]["zoom"]==3.,8)
        press("z",True)
        until(lambda:row(2)["top_box"]["keyframes"][0]["zoom"]==2.2,8)
        original_top=deepcopy(row(2)["top_box"])
        click("Bottom B")
        resize(2,1)
        until(lambda:row(2)["bottom_box"]["keyframes"][0]["zoom"]==3.,8)
        assert row(2)["top_box"]==original_top
        press("z",True)
        until(lambda:row(2)["bottom_box"]["keyframes"][0]["zoom"]==2.6,8)
        press("z",True,True)
        until(lambda:row(2)["bottom_box"]["keyframes"][0]["zoom"]==3.,8)
        live_draw(2,4)
        press("]"); location(4)
        click("Top A")
        slider("1.80")
        until(lambda:row(3)["top_panel"]["keyframes"][0]["zoom"]==1.8,8)
        click("Bottom B")
        numeric("Position X","0.0")
        numeric("Zoom","2.70")
        until(lambda:row(3)["bottom_panel"]["keyframes"][0]["zoom"]==2.7,8)
        assert row(3)["top_panel"]["keyframes"][0]["zoom"]==1.8
        for index,field,zoom in ((1,"bottom_panel",2.7),(0,"top_panel",1.8)):
            click("Bottom B" if index else "Top A")
            resize(3,index)
            until(lambda:row(3)[field]["keyframes"][0]["zoom"]==3.,8)
            press("z",True)
            until(lambda:row(3)[field]["keyframes"][0]["zoom"]==zoom,8)
        click("Bottom B")
        press("."); press("."); press("k")
        until(lambda:len(row(3)["bottom_panel"]["keyframes"])==3,8)
        press("z",True)
        until(lambda:len(row(3)["bottom_panel"]["keyframes"])==2,8)
        live_draw(3,4)
        print("Native WebView2 60 fps source, independent panel transforms, keys and Undo/Redo passed.",flush=True)
    launch(path,verify=verify)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--native",action="store_true")
    args=parser.parse_args()
    active=WORK/"reframe_plan.json"
    original=active.read_bytes()
    try:
        with TemporaryDirectory(dir=WORK,ignore_cleanup_errors=True) as directory:
            root=Path(directory); source=root/"source.mp4"; path=root/"reframe_plan.json"
            ff(["-loglevel","error","-f","lavfi","-i","testsrc2=size=640x360:rate=60:duration=1.5",
                "-f","lavfi","-i","anullsrc=channel_layout=stereo:sample_rate=48000","-shortest","-c:a","aac",
                "-c:v","libx264","-crf","13","-pix_fmt","yuv420p","-color_primaries","bt709",
                "-color_trc","bt709","-colorspace","bt709",source])
            save(path,timeline(source))
            if args.native:
                native_checks(path)
            else:
                export_checks(path)
    finally:
        assert active.read_bytes()==original,"The saved timeline was modified"


if __name__=="__main__":
    main()
