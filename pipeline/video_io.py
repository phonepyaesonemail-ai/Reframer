"""Frame-indexed CFR access backed by native timestamps rather than OpenCV seeks."""
from collections import OrderedDict
from fractions import Fraction
import os
import subprocess

import numpy as np

from .media import seconds, streams, tool

_av_available = True


class FrameReader:
    def __init__(self,path,*,cache=0,hardware=None,pixel_format="bgr24"):
        global _av_available
        self.path,self.container,self.process = path,None,None
        self.pixel_format = pixel_format
        if _av_available:
            try:
                import av

                self.container = av.open(str(path),hwaccel=hardware)
            except (ImportError,OSError):
                _av_available = False
        if self.container:
            self.stream = self.container.streams.video[0]
            self.stream.codec_context.thread_count = 4
            self.fps = Fraction(self.stream.average_rate or self.stream.guessed_rate)
            self.width,self.height = self.stream.width,self.stream.height
            self.count = self.stream.frames or round(self.stream.duration*self.stream.time_base*self.fps)
            self.origin = self.stream.start_time or 0
            self.iterator = iter(self.container.decode(self.stream))
        else:
            if hardware:
                raise RuntimeError("PyAV CUDA device frames are unavailable")
            info = next(s for s in streams(path) if s["codec_type"]=="video")
            self.fps = Fraction(info["avg_frame_rate"])
            self.width,self.height = info["width"],info["height"]
            self.count = int(info.get("nb_frames") or round(Fraction(info["duration"])*self.fps))
        self.index = -1
        self.cache = OrderedDict()
        self.capacity = cache

    def frames(self,first,stop):
        if first<0 or stop<first:
            raise ValueError("Invalid frame interval")
        if first==stop:
            return
        if first<=self.index or first-self.index>30:
            # The seek index can point to an open-GOP keyframe whose DTS is
            # earlier than its PTS. Start before the reorder window.
            anchor = max(0,first-round(self.fps/2))
            pts = self.origin+int(Fraction(anchor,1)/self.fps/self.stream.time_base)
            self.container.seek(pts,stream=self.stream,backward=True)
            self.iterator = iter(self.container.decode(self.stream))
        target = first
        for frame in self.iterator:
            if frame.pts is None:
                continue
            self.index = round((frame.pts-self.origin)*self.stream.time_base*self.fps)
            if self.index<target:
                continue
            if self.index!=target:
                raise RuntimeError(f"Missing video frame {target}, found {self.index}")
            target += 1
            yield frame
            if target==stop:
                return
        raise RuntimeError(f"Video ended before requested frame {target}")

    def read(self,index):
        image = self.cache.get(index)
        if image is not None:
            self.cache.move_to_end(index)
            return image
        if not 0<=index<self.count:
            raise ValueError(f"Frame {index} is outside {self.path}")
        image = (next(self.frames(index,index+1)).to_ndarray(format=self.pixel_format)
                 if self.container else self.read_ffmpeg(index))
        if self.capacity:
            self.cache[index] = image
            if len(self.cache)>self.capacity:
                self.cache.popitem(last=False)
        return image

    def read_ffmpeg(self,index):
        if not self.process or index<=self.index or index-self.index>64:
            self.stop_pipe()
            self.process = subprocess.Popen(
                [tool("ffmpeg"),"-nostdin","-v","error","-threads","4","-ss",seconds(index,self.fps),
                 "-i",str(self.path),"-map","0:v:0","-an","-sn","-filter_threads","2",
                 "-threads","2","-fps_mode","passthrough","-pix_fmt",self.pixel_format,"-f","rawvideo","pipe:1"],
                stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
            self.index = index-1
        shape = (self.height*3//2,self.width) if self.pixel_format=="nv12" else (self.height,self.width,3)
        size = int(np.prod(shape))
        while self.index<index:
            data = self.process.stdout.read(size)
            if len(data)!=size:
                self.stop_pipe()
                raise RuntimeError(f"Could not decode frame {index} from {self.path}")
            self.index += 1
        return np.frombuffer(data,dtype=np.uint8).reshape(shape)

    def stop_pipe(self):
        if self.process:
            self.process.kill()
            self.process.stdout.close()
            self.process.wait()
            self.process = None

    def close(self):
        self.cache.clear()
        self.stop_pipe()
        if self.container:
            self.container.close()

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.close()


def render_source(plan):
    normalized = plan.get("normalized_video")
    return (normalized,plan["first"]) if normalized else (plan["source"],0)
