from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from pipeline.ingest import ingest_proxies
from pipeline.media import ff
from pipeline.shots import detect, scan_mattes, TAP_H, TAP_W
from pipeline.video_io import FrameReader


class VideoIO(unittest.TestCase):
    def test_random_seek_matches_sequential_open_gop(self):
        work = Path("work/checks")
        work.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=work) as temp:
            path = Path(temp)/"open_gop.mp4"
            ff(["-v","error","-f","lavfi","-i","testsrc2=s=320x180:r=30000/1001:d=4",
                "-c:v","libx264","-x264-params","open-gop=1:keyint=24:min-keyint=24:bframes=3",path])
            with FrameReader(path) as reader:
                baseline = [reader.read(i) for i in range(reader.count)]
            with FrameReader(path,cache=4) as reader:
                for i in [94,22,60,23,24,0,47,48,119,70,1,95]:
                    self.assertTrue(np.array_equal(reader.read(i),baseline[i]),i)

    def test_matte_bounded_and_vfr_ingest(self):
        work = Path("work/checks")
        work.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=work) as temp:
            folder = Path(temp)
            path = folder/"mixed_vfr.mp4"
            ff(["-v","error","-f","lavfi","-i","testsrc2=s=240x180:r=30:d=1",
                "-f","lavfi","-i","testsrc2=s=320x134:r=30:d=1",
                "-filter_complex","[0:v]pad=320:180:40:0[a];[1:v]pad=320:180:0:22[b];"
                "[a][b]concat=n=2:v=1:a=0,select='not(eq(mod(n,4),1))'[v]",
                "-map","[v]","-fps_mode","vfr","-c:v","libx264",path])
            info = ingest_proxies(path,0,None,folder)
            self.assertTrue(info["vfr_normalized"])
            self.assertTrue((folder/"normalized.mp4").is_file())
            frames = np.fromfile(folder/"frames.rgb",dtype=np.uint8).reshape(-1,TAP_H,TAP_W,3)
            l,t,w,h = scan_mattes(frames[4:12],320,180)
            self.assertLessEqual(abs(l-40),4)
            self.assertLessEqual(abs(w-240),8)
            l,t,w,h = scan_mattes(frames[-12:-4],320,180)
            self.assertLessEqual(abs(t-22),4)
            self.assertLessEqual(abs(h-134),8)
            project = detect(info,folder)
            self.assertTrue(any(s.get("active_rect") for s in project["shots"]))


if __name__=="__main__":
    unittest.main()
