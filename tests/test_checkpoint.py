"""A simulated interruption after 15 shots must replay continuity exactly."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pipeline.checkpoint import Checkpoint
from pipeline.director import direct
from pipeline.media import read


class Reader:
    def __init__(self,*_,**__): pass
    def __enter__(self): return self
    def __exit__(self,*_): pass


@contextmanager
def model(*_):
    yield object()


class CrashResume(unittest.TestCase):
    def test_director_resume(self):
        root = Path("work/checks")
        root.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=root) as folder:
            work = Path(folder)
            source = work/"clip"
            source.write_text("checkpoint fixture")
            def execute(resume,fail):
                checkpoint = Checkpoint(work,source,0.,120.,resume=resume)
                tracks = {"width":1920,"active_y":0,"active_h":1080,"shots":[
                    {"id":i,"faces":[],"objects":[],"has_wide_text":False} for i in range(38)]}
                visited = []
                def sheet(reader,shot,data):
                    return shot["id"],{},{}
                def classify(complete,i,labels,telemetry,previous,text):
                    if fail and i==15:
                        raise RuntimeError("simulated interruption")
                    visited.append(i)
                    intent = ("silent_reaction" if previous["prev_intent"]=="dialogue_speaker"
                              else "dialogue_speaker")
                    return dict(shot_intent=intent,layout="crop",confidence=.85,
                                selected_track_id=None,gaze_direction="center",reason=str(i))
                with patch("pipeline.director.FrameReader",Reader),patch(
                    "pipeline.director.inference_backend",model),patch(
                    "pipeline.director.contact_sheet",sheet),patch("pipeline.director.classify",classify):
                    checkpoint.stage({},"vlm_director",lambda:direct(tracks,work,work/"model.log",
                        journal=checkpoint.journal("director")))
                return visited,read(checkpoint.folder/"vlm_director.json")
            with self.assertRaisesRegex(RuntimeError,"simulated interruption"):
                execute(True,True)
            resumed,result = execute(True,False)
            self.assertEqual(resumed,list(range(15,38)))
            clean,expected = execute(False,False)
            self.assertEqual(clean,list(range(38)))
            self.assertEqual(result,expected)
            reused,again = execute(True,False)
            self.assertEqual(reused,[])
            self.assertEqual(again,result)


if __name__=="__main__":
    unittest.main()
