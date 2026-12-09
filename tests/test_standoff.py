"""Protect facing actors through silent standoffs and simultaneous reactions."""
from copy import deepcopy
import unittest

from pipeline.geometry import framing_boxes
from pipeline.planner import plan
from pipeline.qc import apply_tags, audit
from pipeline.scene_graph import build_scene_graph
from pipeline.schemas import plan_contract


def facing_tracks(height=.11, *, first=0, intent="silent_reaction"):
    frames = 90
    faces = []
    for frame in range(frames):
        # A nearby false positive should not displace either of the principal actors.
        faces.append(dict(kind="faces",id=3,x=.5,y=.34,w=.012,h=.025,frame=frame,
                          sample=frame,confidence=.9,score=.15))
        if frame>=first:
            for ident, x, cast in ((1,.31,"C1"),(2,.69,"C2")):
                faces.append(dict(id=ident,x=x,y=.38,w=.075,h=height,frame=frame,sample=frame,
                                  confidence=.95,score=.15,cast_id=cast))
    return dict(version=6,width=1920,height=1080,active_y=0,active_h=1080,crop_w=608,
                source="standoff.mp4",fps="30",audio=False,first=0,frames=frames,
                shots=[dict(start=0,end=frames-1,shot_id=0,faces=faces,proxy_samples=[0,frames],
                            direction=dict(shot_intent=intent),transcript="")])


class StandoffTests(unittest.TestCase):
    def assertWideStandoff(self,tracks):
        proposed = plan(tracks)
        audit(proposed,tracks)
        plan_contract(proposed)
        entry, = proposed["entries"]
        self.assertEqual(entry["mode"],"blur_fit")
        self.assertEqual((entry["start"],entry["end"]),(0,89))
        self.assertEqual(entry["facing_pair"]["tracks"],[["faces",1],["faces",2]])
        self.assertEqual(entry["facing_pair"]["center_span"],.38)
        self.assertTrue({"BLUR_FIT","WIDE_TWO_SHOT"}<=set(entry["qc_flags"]))
        self.assertTrue(entry["needs_review"])
        for field in ("framing_rationale","review_prompt"):
            self.assertIn("both facing actors",entry["editorial_decision"][field])
            self.assertIn("0.38",entry["editorial_decision"][field])
            self.assertIn("0.3164",entry["editorial_decision"][field])
        self.assertIsNone(entry["selected_track"])
        return entry

    def test_silent_wide_standoff_preserves_both_actors(self):
        tracks = facing_tracks(first=18)
        build_scene_graph(tracks)
        self.assertEqual(tracks["scene_graph"]["nodes"][0]["grammar"],"TWO_SHOT_FACING")
        entry = self.assertWideStandoff(tracks)
        # Older cached graphs can lack the facing pair metadata.
        del tracks["scene_graph"]["nodes"][0]["facing_pair"]
        self.assertWideStandoff(tracks)
        with self.assertRaisesRegex(ValueError,"preserve both"):
            apply_tags({**entry,"mode":"crop"},[])
        manual = {**entry,"mode":"crop","source":"manual_ui","zoom":3.}
        apply_tags(manual,[])
        self.assertEqual(manual["zoom"],3.)

    def test_facial_reactions_receive_two_valid_independent_panels(self):
        tracks = facing_tracks(height=.25)
        proposed = plan(tracks)
        audit(proposed,tracks)
        plan_contract(proposed)
        entry, = proposed["entries"]
        self.assertEqual(entry["split_kind"],"same_shot")
        self.assertEqual(entry["panel_isolation"]["top_track"],{"kind":"faces","track_id":1})
        self.assertEqual(entry["panel_isolation"]["bottom_track"],{"kind":"faces","track_id":2})
        self.assertTrue({"SPLIT_STACK","ZOOM_FRAMING"}<=set(entry["qc_flags"]))
        self.assertTrue(entry["needs_review"])
        self.assertIn("both expressions",entry["editorial_decision"]["review_prompt"])
        for frame in range(90):
            left,right = framing_boxes(proposed,entry,frame)
            self.assertLessEqual(left[0]+left[2],right[0])
            self.assertTrue(left[0]<.31*1920<left[0]+left[2])
            self.assertTrue(right[0]<.69*1920<right[0]+right[2])

    def test_expression_split_with_missing_visibility_uses_full_width(self):
        entry = self.assertWideStandoff(facing_tracks(height=.25,first=18))
        self.assertIn("tracked isolation is unreliable",entry["editorial_decision"]["framing_rationale"])

    def test_brief_separation_in_a_reaction_does_not_force_full_width(self):
        candidate = plan(facing_tracks(first=35))
        self.assertEqual({entry["mode"] for entry in candidate["entries"]},{"crop"})
        self.assertNotIn("facing_pair",candidate["scene_graph"]["nodes"][0])

    def test_credible_dialogue_keeps_the_speaker_edit_available(self):
        tracks = facing_tracks(height=.25,intent="dialogue_speaker")
        shot = tracks["shots"][0]
        shot["transcript"] = "An audible line."
        tracks["vocal_intervals"] = [[0,89]]
        for face in shot["faces"]:
            if face["id"]==1:
                face["score"] = .95
        candidate = plan(tracks)
        self.assertEqual({e["mode"] for e in candidate["entries"]},{"crop"})
        self.assertTrue(all(e.get("framing_state")!="FACING_STANDOFF" for e in candidate["entries"]))
        silent = deepcopy(tracks)
        silent["shots"][0]["has_voiceover"] = True
        self.assertEqual({e["mode"] for e in plan(silent)["entries"]},{"split_stack"})
