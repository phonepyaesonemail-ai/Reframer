import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pydantic import ValidationError

from pipeline.media import save
from pipeline.schemas import QCReport, ReframePlan, TracksDocument, load_tracks


def geometry():
    return dict(width=1920,height=1080,active_y=0,active_h=1080,crop_w=607,fps="30000/1001",
                source="input/fixture.mp4",first=0,frames=30,audio=True)


class Schemas(unittest.TestCase):
    def test_round_trips(self):
        shot = dict(shot_id=0,start=0,end=29,active_rect=[32,64,1856,952],transcript="Example.")
        tracks = TracksDocument.model_validate({**geometry(),"shots":[shot]})
        self.assertEqual(TracksDocument.model_validate_json(tracks.model_dump_json()),tracks)
        row = dict(id=0,shot_id=0,start=0,end=28,mode="crop",active_rect=shot["active_rect"])
        plan = ReframePlan.model_validate({**geometry(),"entries":[row]})
        self.assertEqual(ReframePlan.model_validate_json(plan.model_dump_json()),plan)
        qc = QCReport(breakdown={"BLUR_FIT":0},flagged_entries=0,flagged_shots=0,entries=[])
        self.assertEqual(QCReport.model_validate_json(qc.model_dump_json()),qc)
        with self.assertRaises(ValidationError):
            ReframePlan.model_validate({**geometry(),"entries":[{**row,"mode":"split_stack"}]})

    def test_legacy_priority_and_migration(self):
        work = Path("work/checks")
        work.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=work) as temp:
            work = Path(temp)
            for version in (3,5,6):
                path = work/f"tracks_v{version}.json"
                save(path,{**geometry(),"version":version,"marker":version,
                           "shots":[dict(start=0,end=29,proxy_samples=[0,25],text_regions=[[.1,.2,.3,.4]])]})
                decoded = load_tracks(work)
                self.assertEqual((decoded["schema_version"],decoded["marker"]),(6,version))
                self.assertEqual(decoded["shots"][0]["shot_id"],0)
                self.assertEqual(decoded["shots"][0]["text_regions"][0]["x"],.1)
            self.assertEqual(json.loads(path.read_text())["marker"],6)


if __name__=="__main__":
    unittest.main()
