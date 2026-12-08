"""Check both panels against mapped native frames, including the reaction portions."""
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from pipeline.geometry import compose,resolve_panel_frame
from pipeline.media import read,save,streams
from pipeline.render import render
from pipeline.video_io import FrameReader
from tests.verify_v6 import thumb


def verify():
    folder = Path("work/test_15m")
    plan = read(folder/"reframe_plan_ai.json")
    entry = next(e for e in plan["entries"] if e.get("split_kind")=="cross_shot" and e["start"]<=2350<=e["end"])
    results = []
    fps = Fraction(plan["fps"])
    with TemporaryDirectory(dir="work/checks") as scratch:
        for mode in ("parallel_stretch","lip_sync_turn","condense_beat"):
            row = {**entry,"split_sync_mode":mode}
            total = row["end"]-row["start"]+1
            if mode=="parallel_stretch":
                output = folder/"vertical_v6_benchmark.mp4"
                offset = row["start"]-plan["first"]
            else:
                if mode=="condense_beat":
                    row["end"] = row["start"]+max(p["end"]-p["start"] for p in (row["top_panel"],row["bottom_panel"]))
                clip = {**plan,"entries":[row],"first":row["start"],"frames":total}
                output = Path(scratch)/(mode+".mp4")
                render(clip,output)
                offset = 0
                video,audio = streams(output)
                duration = (row["end"]-row["start"]+1)/fps
                assert int(video["nb_frames"])==row["end"]-row["start"]+1
                assert abs(Fraction(audio["duration"])-duration)<Fraction(1024,int(audio["sample_rate"]))
            errors = []
            with (FrameReader(plan["source"],cache=2) as a,FrameReader(plan["source"],cache=2) as b,
                  FrameReader(output) as program):
                for f in range(row["start"],row["end"]+1):
                    pair = [reader.read(resolve_panel_frame(row,key,f)) for reader,key in
                            ((a,"top_panel"),(b,"bottom_panel"))]
                    ref = thumb(compose(pair,plan,row,f))
                    encoded = thumb(program.read(f-row["start"]+offset))
                    errors.append(float(np.abs(ref-encoded).mean()))
                    if mode=="parallel_stretch" and f==(row["start"]+row["end"])//2:
                        preview = np.hstack([cv2.resize(im,(320,180)) for im in pair])
                        cv2.imwrite("work/checks/v62-pair-source.jpg",preview)
                        cv2.imwrite("work/checks/v62-pair-program.jpg",cv2.resize(program.read(f-row["start"]+offset),(270,480)))
            result = dict(mode=mode,frames=len(errors),max_mae=round(max(errors),4))
            print(result,flush=True)
            assert max(errors)<3,result
            results.append(result)
    save(Path("work/checks/v62-panel-verification.json"),results)


if __name__=="__main__":
    verify()

