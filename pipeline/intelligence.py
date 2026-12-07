from fractions import Fraction
import gc
from time import perf_counter

import cv2
import torch

from .cast_memory import CastMemory
from .depth_focus import DepthFocus, score_tracks
from .saliency import saliency
from .text_guard import TextGuard

FRACTIONS = (.1,.3,.5,.7,.9)


def sampled_frames(capture, shot, proxy_count):
    first,stop = shot["proxy_samples"]
    frames = []
    last = None
    for fraction in FRACTIONS:
        sample = round(max(0,stop-first-1)*fraction)
        index = min(proxy_count-1,first+sample)
        if index != last:
            capture.set(cv2.CAP_PROP_POS_FRAMES,index)
            ok, image = capture.read()
            if not ok:
                raise RuntimeError(f"Unable to read proxy frame {index}")
            last = index
        frames.append((sample,image))
    return frames


def inspect(tracks, tmp, timings):
    stages = {"depth_focus": DepthFocus, "cast_reid": lambda: CastMemory(float(Fraction(tracks["fps"]))),
              "text_guard": TextGuard}
    timings.update(saliency=0., visual_sample_decode=0.)
    capture = cv2.VideoCapture(str(tmp/"proxy.mp4"))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count <= 0:
            raise RuntimeError("Unable to open proxy for visual analysis")
        def sample(shot):
            start = perf_counter()
            frames = sampled_frames(capture,shot,count)
            timings["visual_sample_decode"] += perf_counter()-start
            return frames

        # Keep short clips in RAM. Reuse the seekable proxy for feature films.
        samples = [sample(shot) for shot in tracks["shots"]] if len(tracks["shots"])<=100 else None
        def shot_samples():
            for i,shot in enumerate(tracks["shots"]):
                yield shot,samples[i] if samples is not None else sample(shot)

        for name,constructor in stages.items():
            start = perf_counter()
            model = constructor()
            for shot,frames in shot_samples():
                if name=="depth_focus":
                    score_tracks(shot,frames,model.maps([f for _,f in frames]))
                elif name=="cast_reid":
                    model.update(shot,frames)
                else:
                    model.scan(shot,frames,tracks["crop_w"]/tracks["width"])
            del model
            gc.collect()
            torch.cuda.empty_cache()
            timings[name] = perf_counter()-start
        for shot,frames in shot_samples():
            start = perf_counter()
            saliency(shot,frames)
            timings["saliency"] += perf_counter()-start
    finally:
        capture.release()
    for name in (*stages,"saliency","visual_sample_decode"):
        timings[name] = round(timings[name],3)
