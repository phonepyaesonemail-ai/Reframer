import json
import subprocess
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from pipeline.geometry import compose
from pipeline.media import read,save,streams,tool


def probe(path,*args):
    return json.loads(subprocess.check_output([tool("ffprobe"),"-v","error",*args,
                                               "-of","json",str(path)]))


def packets(path,interval=False):
    return probe(path,*(["-read_intervals","%+121"] if interval else []),"-select_streams","a",
                 "-show_packets","-show_data_hash","sha256","-show_entries",
                 "packet=pts,duration,data_hash")["packets"]


def main():
    folder=Path("work/test_15m")
    output=folder/"vertical_v3.mp4"
    plan=read(folder/"reframe_plan.json")
    ai=read(folder/"reframe_plan_ai.json")
    assert plan["version"]==3 and not any(e["mode"]=="split_stack" for e in ai["entries"])
    video,audio=streams(output)
    fps=Fraction(plan["fps"])
    assert (video["codec_name"],video["width"],video["height"])==("h264",1080,1920)
    assert video["pix_fmt"] in {"gbrp","yuv420p"}
    assert Fraction(video["duration"])==120 and Fraction(video["avg_frame_rate"])==fps
    frames=probe(output,"-select_streams","v","-show_frames","-show_entries",
                 "frame=key_frame,pts")["frames"]
    assert len(frames)==plan["frames"]==3600
    assert all(Fraction(video["time_base"])*f["pts"]==i/fps for i,f in enumerate(frames))
    assert all(frames[e["start"]-plan["first"]]["key_frame"] for e in plan["entries"])
    master=packets(plan["source"],True)
    copied=packets(output)
    assert copied==master[:len(copied)]
    end=(copied[-1]["pts"]+copied[-1]["duration"])*Fraction(audio["time_base"])
    source=cv2.VideoCapture(plan["source"])
    program=cv2.VideoCapture(str(output))
    checked=0
    errors=[]
    try:
        for e in plan["entries"]:
            for f in {e["start"],e["end"]}:
                source.set(cv2.CAP_PROP_POS_FRAMES,f)
                program.set(cv2.CAP_PROP_POS_FRAMES,f-plan["first"])
                a,image=source.read()
                b,pixels=program.read()
                assert a and b,(e["id"],f)
                reference=compose(image,plan,e,f)
                if video["pix_fmt"]=="gbrp":
                    assert np.array_equal(pixels,reference),(e["id"],f)
                else:
                    down=lambda x:cv2.resize(x,(54,96),interpolation=cv2.INTER_AREA).astype(np.float32)
                    error=float(np.abs(down(pixels)-down(reference)).mean())
                    assert error<12,(e["id"],f,error)
                    errors.append(error)
                checked+=1
    finally:
        source.release()
        program.release()
    report=dict(frames=len(frames),fps=str(fps),audio_packets_identical=len(copied),
                audio_end_offset_ms=round(float(end-120)*1000,3),checked_frames=checked,
                max_cut_thumbnail_mae=round(max(errors,default=0),3),pixel_format=video["pix_fmt"],
                cuts=len(plan["entries"])-1,automatic_split_stack=0)
    save(folder/"smoke_verification_v3.json",report)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
