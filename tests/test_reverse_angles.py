from copy import deepcopy
from fractions import Fraction
import unittest

import numpy as np
from pydantic import ValidationError

from pipeline.editorial import merged_entry
from pipeline.geometry import resolve_panel_frame
from pipeline.planner import plan,write_path
from pipeline.qc import audit,validate_split_stack
from pipeline.schemas import PlanEntry


def fixture():
    shots = []
    for sid,(front,back) in enumerate(((.68,.25),(.32,.78))):
        start = 100+sid*31
        shot = dict(shot_id=sid,start=start,end=start+30,faces=[],objects=[],proxy_samples=[0,26])
        for i in range(31):
            base = dict(frame=start+i,sample=round(i*25/30),confidence=.93)
            shot["faces"].append(dict(base,id=1,x=front,y=.32,w=.08,h=.20,score=.1,cast_id=f"C{sid}",
                                      face_visible=True,sharpness_score=.8,depth_foreground_score=.43))
            shot["objects"].append(dict(base,id=3,x=back,y=.55,w=.43,h=.88,score=.95,class_id=0,
                                        face_visible=False,sharpness_score=.77,depth_foreground_score=.95))
        shots.append(shot)
    return dict(fps="30",first=100,frames=62,width=1280,height=720,active_h=720,active_y=0,
                shots=shots,audio=True,source="input/fixture.mp4")


class ReverseAngles(unittest.TestCase):
    def test_graph_and_unmerge(self):
        tracks = fixture()
        output = plan(tracks)
        audit(output,tracks)
        entry, = output["entries"]
        self.assertEqual(entry["split_kind"],"cross_shot")
        self.assertTrue(entry["needs_review"])
        self.assertEqual(entry["flag_reason"],"REVERSE_SHOT_MERGE")
        graph = output["scene_graph"]
        a,b = deepcopy(entry["merged_from_entries"])
        rebuilt = merged_entry(a,b,graph["edges"][0],graph["nodes"])
        self.assertEqual(rebuilt["merged_from_entries"],[a,b])
        for shot,original in zip(tracks["shots"],[a,b]):
            self.assertTrue(all(d["is_ots_occluder"] for d in shot["objects"]))
            self.assertEqual(original["selected_track"],["faces",1])
            with self.assertRaises(ValueError):
                validate_split_stack({**original,"mode":"split_stack","top_box":entry["top_panel"]["box"],
                                      "bottom_box":entry["bottom_panel"]["box"]},output)
        PlanEntry.model_validate(entry)
        with self.assertRaises(ValidationError):
            PlanEntry.model_validate({**entry,"end":entry["end"]-1})

    def test_automatic_occluder_track_is_repaired_and_manual_camera_survives_replan(self):
        from studio.server import preserve_edits

        tracks = fixture()
        fresh = plan(tracks)
        original = deepcopy(fresh["entries"][0]["merged_from_entries"])
        original[0].update(source="ai",approved=True,selected_track=["objects",3],x=.25,
                           interpolation="linear",keyframes=[dict(t_norm=0.,x=.25,y=.5,zoom=1.)])
        prior = {**fresh,"entries":original}
        restored = preserve_edits(prior,fresh)
        first,second = restored
        self.assertEqual(first["selected_track"],["faces",1])
        original[0]["source"]="manual_ui"
        self.assertEqual(preserve_edits(prior,fresh)[0],original[0])
        self.assertEqual(first["x"],.68)
        self.assertEqual(first["keyframes"],[])
        self.assertEqual(second["start"],131)
        audit({**fresh,"entries":restored},tracks)
        self.assertEqual(first["flag_reason"],"OTS_TARGET_REPAIRED")
        self.assertTrue(first["needs_review"])
        self.assertEqual(prior["entries"][0]["x"],.25)

    def test_mapping(self):
        entry = plan(fixture())["entries"][0]
        for mode in ("parallel_stretch","lip_sync_turn","condense_beat"):
            entry.update(split_sync_mode=mode,end=130 if mode=="condense_beat" else 161)
            for key in ("top_panel","bottom_panel"):
                p = entry[key]
                mapped = [resolve_panel_frame(entry,key,f) for f in range(100,entry["end"]+1)]
                self.assertTrue(all(p["start"]<=v<=p["end"] for v in mapped))
                if mode=="lip_sync_turn":
                    self.assertEqual(mapped[p["start"]-100:p["end"]-99],list(range(p["start"],p["end"]+1)))
                    self.assertGreater(len(set(mapped[:31] if key=="bottom_panel" else mapped[31:])),2)
                else:
                    self.assertEqual(mapped,[round(p["start"]+Fraction(i*30,entry["end"]-100)) for i in range(len(mapped))])

    def test_continuity_and_simplification(self):
        tracks = fixture()
        tracks["shots"][1]["scene_id"] = 2
        self.assertFalse(plan(tracks)["scene_graph"]["edges"])
        e = dict(start=0,end=30)
        t = np.arange(31)
        path = np.column_stack([t/100+.3,t*0+.5,t*0+1])
        write_path(e,t,path)
        self.assertEqual(len(e["keyframes"]),2)
        write_path(e,t,path*0+[.62,.5,1])
        self.assertEqual((e["interpolation"],e["keyframes"]),("static",[]))

