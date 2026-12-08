import unittest

from pipeline.geometry import framing_boxes
from studio.framing import held_portraits


class FramingChoices(unittest.TestCase):
    def test_two_faces_must_share_the_crop_and_the_screen(self):
        plan = dict(width=1920, height=1080, active_y=0, active_h=1080)
        entry = dict(start=30, end=59, selected_track=["faces", 1], mode="crop", interpolation="linear")

        def choices(second_x, second_frames, *, occluded=False):
            faces = [dict(id=track, frame=frame, x=x, y=.38, w=.06, h=.15,
                          confidence=.9, score=.8, is_ots_occluder=track == 2 and occluded)
                     for track, x, frames in [(1, .45, range(30, 60)), (2, second_x, second_frames)]
                     for frame in frames]
            return dict(held_portraits(plan, entry, dict(faces=faces, proxy_samples=[0, 25])))

        pair = choices(.55, range(30, 60))["Hold both faces"]
        self.assertEqual(pair["mode"], "crop")
        x, _, width, _ = framing_boxes(plan,pair,45)[0]
        self.assertLessEqual(x + .07*width, .42*1920)
        self.assertGreaterEqual(x + .93*width, .58*1920)
        self.assertIn("Steady portrait", choices(.92, range(30, 60)))
        self.assertNotIn("Hold both faces", choices(.92, range(30, 60)))
        self.assertNotIn("Hold both faces", choices(.55, range(30, 38)))
        self.assertNotIn("Hold both faces", choices(.55, range(30, 60), occluded=True))
