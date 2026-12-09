"""Exercise shot removal, undo-style restore, re-planning, and edited A/V export."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from pipeline.media import ff, read, save, streams, tool
from tests.studio_api_smoke import call, get, live, until
from tests.verify_v3 import probe


def fixture(folder):
    source = folder/"source.mp4"
    args = ["-loglevel","error"]
    colors = ["red","lime","blue","yellow","magenta"]
    for color in colors:
        args.extend(["-f","lavfi","-i",f"color=c={color}:s=320x180:r=30:d=1"])
    args.extend(["-f","lavfi","-i","aevalsrc=0.5*sin(2*PI*220*(1+floor(t))*t):s=48000:d=5",
                 "-filter_complex","".join(f"[{i}:v]" for i in range(5))+"concat=n=5:v=1:a=0[v]",
                 "-map","[v]","-map","5:a","-c:v","h264_nvenc","-c:a","aac",source])
    ff(args)
    shots = [dict(start=i*30,end=i*30+29,proxy_samples=[i*25,(i+1)*25],
                  faces=[],objects=[]) for i in range(5)]
    meta = dict(version=6,source=str(source),fps="30",width=320,height=180,
                active_y=0,active_h=180,crop_w=101,first=0,source_frames=150,frames=150,
                audio=True,audio_bitrate=96_000,style="cinema_balanced")
    entries = [dict(id=i,shot_id=i,start=s["start"],end=s["end"],mode="crop",
                    approved=False,real_cut=True,needs_review=False)
               for i,s in enumerate(shots)]
    save(folder/"tracks_v6.json",{**meta,"shots":shots})
    plan = {**meta,"entries":entries}
    save(folder/"reframe_plan_ai.json",plan)
    path = folder/"reframe_plan.json"
    save(path,plan)
    return path


def verify_media(output):
    video,audio = streams(output)
    assert video["nb_frames"]=="60" and float(video["duration"])==2
    assert audio["codec_name"]=="aac" and abs(float(audio["duration"])-2)<.024
    frames = probe(output,"-select_streams","v","-show_frames","-show_entries",
                   "frame=key_frame,pts")["frames"]
    assert [frame["pts"] for frame in frames]==list(range(60))
    assert frames[0]["key_frame"] and frames[30]["key_frame"]
    capture = cv2.VideoCapture(str(output))
    try:
        for index,expected in ((10,[0,255,0]),(40,[0,255,255])):
            capture.set(cv2.CAP_PROP_POS_FRAMES,index)
            ok,image = capture.read()
            assert ok
            actual = image[960,540].astype(int)
            assert np.max(np.abs(actual-expected))<28,(index,actual,expected)
    finally:
        capture.release()
    raw = subprocess.check_output([tool("ffmpeg"),"-v","error","-i",str(output),"-map","0:a:0",
                                   "-ar","48000","-ac","1","-f","f32le","pipe:1"])
    decoded = np.frombuffer(raw,dtype="<f4")
    for start,stop,frequency in ((4800,43200,440),(52800,91200,880)):
        samples = decoded[start:stop]
        frequencies = np.fft.rfftfreq(len(samples),1/48000)
        measured = frequencies[np.argmax(abs(np.fft.rfft(samples*np.hanning(len(samples)))))]
        assert abs(measured-frequency)<2,(measured,frequency)


def main():
    work = Path("work/checks")
    work.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=work) as temp:
        folder = Path(temp)
        path = fixture(folder)
        with live(path,media=False) as base:
            master = get(base,"/api/project")
            revision = master["revision"]
            entries = master["plan"]["entries"]

            def put(rows,expected=200):
                nonlocal revision
                result = json.loads(call(base,"/api/plan","PUT",{"revision":revision,"entries":rows},
                                         expected=expected)[1])
                if expected==200:
                    revision = result["revision"]
                return result

            kept = [entries[1],entries[3]]
            put([{**kept[0],"start":-1}],expected=422)
            put([kept[0],{**kept[1],"start":50}],expected=422)
            put(kept)
            assert [e["id"] for e in read(path)["entries"]]==[1,3]
            put(entries)
            assert [e["id"] for e in get(base,"/api/project")["plan"]["entries"]]==list(range(5))
            put([])
            assert not get(base,"/api/project")["plan"]["entries"]
            call(base,"/api/export","POST",{},expected=422)
            put(kept)
            result = json.loads(call(base,"/api/replan","POST",{"revision":revision,
                                "style":"dynamic_action"})[1])
            assert [(e["start"],e["end"]) for e in result["plan"]["entries"]]==[(30,59),(90,119)]
            assert len(result["baseline"])==5
            estimate = json.loads(call(base,"/api/export/estimate","POST",{})[1])
            assert estimate["duration"]==2 and estimate["audio_bitrate"]==192_000
            call(base,"/api/export","POST",{},expected=202)

            def completed():
                status = get(base,"/api/export/status")
                assert status["state"]!="failed",status
                return status if status["state"]=="complete" else None

            status = until(completed,45)
            verify_media(Path(status["output"]))
    print("Verified shot deletion, restoration, re-plan persistence, and frame-accurate audio/video export.")


if __name__=="__main__":
    main()
