from fractions import Fraction
from time import perf_counter

import cv2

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
    for name, constructor in stages.items():
        start = perf_counter()
        stages[name] = constructor()
        timings[name] = perf_counter()-start
    timings.update(saliency=0., visual_sample_decode=0.)
    capture = cv2.VideoCapture(str(tmp/"proxy.mp4"))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count <= 0:
            raise RuntimeError("Unable to open proxy for visual analysis")
        crop_ratio = tracks["crop_w"]/tracks["width"]
        for index,shot in enumerate(tracks["shots"],1):
            start = perf_counter()
            sample = sampled_frames(capture,shot,count)
            timings["visual_sample_decode"] += perf_counter()-start
            start = perf_counter()
            score_tracks(shot,sample,stages["depth_focus"].maps([f for _,f in sample]))
            timings["depth_focus"] += perf_counter()-start
            start = perf_counter()
            saliency(shot,sample)
            timings["saliency"] += perf_counter()-start
            start = perf_counter()
            stages["cast_reid"].update(shot,sample)
            timings["cast_reid"] += perf_counter()-start
            start = perf_counter()
            stages["text_guard"].scan(shot,sample,crop_ratio)
            timings["text_guard"] += perf_counter()-start
            if index % 10 == 0 or index == len(tracks["shots"]):
                print(f"Visual signals analyzed for {index}/{len(tracks['shots'])} shots",flush=True)
    finally:
        capture.release()
    for name in (*stages,"saliency","visual_sample_decode"):
        timings[name] = round(timings[name],3)
