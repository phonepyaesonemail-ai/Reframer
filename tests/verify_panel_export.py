"""Check both panels against mapped native frames, including the reaction portions."""
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from pipeline.geometry import panel_rect,resolve_panel_frame
from pipeline.media import read,save,streams
from pipeline.render import render
from pipeline.video_io import FrameReader
from tests.verify_v6 import thumb


def panel_thumbnails(reader,plan,row,key):
    frames = sorted({resolve_panel_frame(row,key,f) for f in range(row["start"],row["end"]+1)})
    thumbnails = {}
    for frame in frames:
        image = reader.read(frame)
        x,y,w,h = panel_rect(plan,row[key],frame)
        panel = cv2.resize(image[y:y+h,x:x+w],(1080,960),interpolation=cv2.INTER_LANCZOS4)
        panel[-1 if key=="top_panel" else 0] = (18,13,11)
        thumbnails[frame] = cv2.resize(panel,(54,48),interpolation=cv2.INTER_AREA).astype(np.float32)
    return thumbnails


def verify():
    folder = Path("work/test_15m")
    plan = read(folder/"reframe_plan_ai.json")
    entry = next(e for e in plan["entries"] if e.get("split_kind")=="cross_shot" and e["start"]<=2350<=e["end"])
    results = []
    fps = Fraction(plan["fps"])
    with TemporaryDirectory(dir="work/checks") as scratch:
        for mode in ("parallel_stretch","lip_sync_turn","condense_beat"):
            row = {**entry,"split_sync_mode":mode}
            if mode=="condense_beat":
                row["end"] = row["start"]+max(p["end"]-p["start"] for p in (row["top_panel"],row["bottom_panel"]))
            total = row["end"]-row["start"]+1
            clip = {**plan,"entries":[row],"first":row["start"],"frames":total}
            output = Path(scratch)/(mode+".mp4")
            render(clip,output)
            video,audio = streams(output)
            duration = total/fps
            assert int(video["nb_frames"])==total
            assert abs(Fraction(audio["duration"])-duration)<Fraction(1024,int(audio["sample_rate"]))
            errors = []
            with (FrameReader(plan["source"]) as a,FrameReader(plan["source"]) as b,
                  FrameReader(output) as program):
                top = panel_thumbnails(a,plan,row,"top_panel")
                bottom = panel_thumbnails(b,plan,row,"bottom_panel")
                for f in range(row["start"],row["end"]+1):
                    ref = np.vstack((top[resolve_panel_frame(row,"top_panel",f)],
                                     bottom[resolve_panel_frame(row,"bottom_panel",f)]))
                    output_frame = program.read(f-row["start"])
                    encoded = thumb(output_frame)
                    errors.append(float(np.abs(ref-encoded).mean()))
                    if mode=="parallel_stretch" and f==(row["start"]+row["end"])//2:
                        pair = [reader.read(resolve_panel_frame(row,key,f)) for reader,key in
                                ((a,"top_panel"),(b,"bottom_panel"))]
                        preview = np.hstack([cv2.resize(im,(320,180)) for im in pair])
                        cv2.imwrite("work/checks/v62-pair-source.jpg",preview)
                        cv2.imwrite("work/checks/v62-pair-program.jpg",cv2.resize(output_frame,(270,480)))
            result = dict(mode=mode,frames=len(errors),max_mae=round(max(errors),4))
            print(result,flush=True)
            assert max(errors)<3,result
            results.append(result)
    save(Path("work/checks/v62-panel-verification.json"),results)


if __name__=="__main__":
    verify()

