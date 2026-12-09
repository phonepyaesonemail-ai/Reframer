from contextlib import contextmanager
import base64
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import uvicorn

from pipeline.media import read, save, streams
from studio.server import StudioProject, create_app


@contextmanager
def live(path, *, media=True):
    project=StudioProject(path)
    if not media:
        project.prepare=lambda:None
    app=create_app(path,project=project)
    listener=socket.socket()
    listener.bind(("127.0.0.1",0))
    listener.listen()
    address=f"http://127.0.0.1:{listener.getsockname()[1]}"
    server=uvicorn.Server(uvicorn.Config(app,log_level="error"))
    thread=Thread(target=server.run,kwargs={"sockets":[listener]},daemon=True)
    thread.start()
    try:
        until(lambda:server.started,15)
        yield address
    finally:
        server.should_exit=True
        thread.join(timeout=10)
        listener.close()


def until(check,seconds):
    end=monotonic()+seconds
    while monotonic()<end:
        result=check()
        if result:
            return result
        sleep(.3)
    raise AssertionError("Timed out waiting for Studio")


def call(base,path,method="GET",body=None,headers=None,expected=200):
    request=Request(base+path,method=method,data=json.dumps(body).encode() if body is not None else None,
                    headers={"Content-Type":"application/json",**(headers or {})})
    try:
        response=build_opener(ProxyHandler({})).open(request,timeout=20)
    except HTTPError as exc:
        response=exc
    with response as r:
        data=r.read()
        assert r.status==expected,(path,r.status,data[:500])
        return r.headers,data


def get(base,path):
    return json.loads(call(base,path)[1])


def check_media(base, direct):
    def ready():
        media=get(base,"/api/media/status")
        assert media["proxy"]!="error" and media["waveform"]!="error",media
        return media["proxy"]==media["waveform"]=="ready"
    until(ready,240)
    video,audio=streams(direct)
    assert video["width"]<=1280 and video["height"]<=720
    assert video["pix_fmt"]=="yuv420p" and video["has_b_frames"]==0
    assert "h264_nvenc" in video.get("tags",{}).get("encoder","")
    assert audio["codec_name"]=="aac"
    headers,data=call(base,"/api/media/proxy",headers={"Range":"bytes=5-1028"},expected=206)
    assert headers["Accept-Ranges"]=="bytes" and headers["Content-Type"]=="video/mp4"
    size=direct.stat().st_size
    assert headers["Content-Range"]==f"bytes 5-1028/{size}"
    with direct.open("rb") as stream:
        stream.seek(5)
        assert stream.read(1024)==data
        stream.seek(-19,2)
        suffix=stream.read()
    assert call(base,"/api/media/proxy",headers={"Range":"bytes=-19"},expected=206)[1]==suffix
    call(base,"/api/media/proxy",headers={"Range":f"bytes={size}-"},expected=416)
    assert get(base,"/api/waveform")["hz"] in (20,25) and get(base,"/api/waveform")["peaks"]


def main():
    work=Path("work/test_15m")
    path=work/"reframe_plan.json"
    master=read(path)
    with live(path) as base:
        assert b"Reframer Apex Cinema Studio" in call(base,"/")[1]
        project=get(base,"/api/project")
        assert project["plan"]["entries"]==master["entries"]
        check_media(base,Path(master.get("edit_proxy",work/"edit_proxy.mp4")))
        e=project["plan"]["entries"][0]
        assert call(base,f"/api/thumbs/{e['id']}")[1].startswith(b"\xff\xd8")
        if e.get("selected_track") and e["selected_track"][0]=="faces":
            comparison=get(base,f"/api/shot/{e['id']}/framings?rev={project['revision']}")
            assert len(comparison["choices"])>=2
            assert all(c["entry"].get("needs_review") for c in comparison["choices"] if c["entry"]["mode"]=="split_stack")
            assert get(base,"/api/project")["revision"]==project["revision"]
    with TemporaryDirectory(dir=work) as folder:
        test=Path(folder)
        # Keep the authoritative source and timing, but render just the test interval.
        entry={**master["entries"][0],"id":0,"start":0,"end":89,"mode":"crop",
               "x":.5,"y":.5,"zoom":1,"interpolation":"static","keyframes":[],"needs_review":True}
        plan={**{k:v for k,v in master.items() if k!="scene_graph"},"first":0,"frames":90,"entries":[entry]}
        path=test/"reframe_plan.json"
        save(path,plan)
        with live(path,media=False) as base:
            project=get(base,"/api/project")
            previous=project["revision"]
            before=path.read_bytes()
            choices=get(base,f"/api/shot/0/framings?rev={previous}")
            assert choices["frames"]==[13,44,76]
            assert choices["choices"][0]["entry"]==plan["entries"][0]
            assert all(base64.b64decode(choice["preview"].split(",")[1]).startswith(b"\xff\xd8")
                       for choice in choices["choices"])
            assert path.read_bytes()==before
            call(base,"/api/shot/0/framings?rev=stale",expected=409)
            call(base,f"/api/shot/9/framings?rev={previous}",expected=404)
            def edit(entries,expected=200):
                nonlocal previous
                payload={"entries":entries,"revision":previous}
                result=json.loads(call(base,"/api/plan","PUT",payload,expected=expected)[1])
                if expected==200:
                    previous=result["revision"]
            full=next(c["entry"] for c in choices["choices"] if c["title"]=="Full composition")
            edit([full])
            saved=get(base,"/api/project")["plan"]["entries"][0]
            assert (saved["source"],saved["mode"],saved["approved"])==("manual_ui","blur_fit",False)
            assert saved["framing_rationale"]==full["framing_rationale"]
            edit([entry])
            entry.update(x=.64,y=.46,zoom=1.21,source="manual_ui",interpolation="ease_in_out",
                         keyframes=[{"t_norm":0,"x":.62,"y":.45,"zoom":1.21},
                                    {"t_norm":1,"x":.71,"y":.51,"zoom":1.25}])
            edit([entry])
            a={**entry,"end":44}
            b={**entry,"id":1,"start":45,"mode":"split_stack","keyframes":[],"interpolation":"static",
               "top_box":{"x":.20,"y":.53,"zoom":1.4},"bottom_box":{"x":.80,"y":.47,"zoom":1.4}}
            edit([a,{**b,"source":"ai"}],expected=422)
            edit([a,{**b,"top_box":b["bottom_box"]}])
            assert read(path)["entries"][1]["top_box"]==b["bottom_box"]
            edit([a,b])
            b.update(approved=True,needs_review=False,flag_reason=None)
            edit([a,b])
            call(base,"/api/plan","PUT",{"entries":[a,b],"revision":"stale"},expected=409)
            updated=read(path)
            assert updated["entries"][1]["bottom_box"]==b["bottom_box"]
            assert updated["entries"][1]["approved"] and updated["entries"][0]["keyframes"][1]["zoom"]==1.25
            assert not read(path.with_suffix(".json.bak"))["entries"][1]["approved"]
            job=json.loads(call(base,"/api/export","POST",{"quality":"mezzanine","normalize_audio":False},
                                expected=202)[1])
            assert job["state"]=="running"
            def result():
                state=get(base,"/api/export/status")
                assert state["state"]!="failed",state
                return state if state["state"]=="complete" else None
            exported=until(result,80)
            output=test/f"vertical_v{plan['version']}.mp4"
            assert exported["percent"]==100 and output.is_file()
            video,audio=streams(output)
            assert video["nb_frames"]=="90" and video["pix_fmt"]=="yuv420p" and audio["codec_name"]=="aac"
            size=output.stat().st_size
            call(base,"/api/export","POST",{"quality":"lossless"},expected=202)
            call(base,"/api/export/cancel","POST",{})
            def cancelled():
                state=get(base,"/api/export/status")
                assert state["state"]!="failed",state
                return state["state"]=="cancelled"
            until(cancelled,15)
            assert output.stat().st_size==size
            call(base,"/api/export","POST",{"quality":"high","normalize_audio":True},expected=202)
            until(result,80)
            video,audio=streams(output)
            assert video["pix_fmt"]=="yuv420p" and audio["sample_rate"]=="48000"
            call(base,"/api/export","POST",{"quality":"lossless"},expected=202)
            until(result,80)
            assert streams(output)[0]["pix_fmt"]=="gbrp"
    assert read(work/"reframe_plan.json")==master
    print("Passed React static serving, proxy ranges, waveform, thumbnails, optimistic editing, "
          "backup, split-stack authorization, progress/export, and cancellation.",flush=True)


if __name__=="__main__":
    main()
