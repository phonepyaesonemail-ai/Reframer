from fractions import Fraction
import gc
from time import perf_counter

import cv2
import numpy as np
import torch

from .cast_memory import CastMemory
from .depth_focus import DepthFocus, ForegroundMasks, score_tracks
from .saliency import saliency
from .text_guard import TextGuard
from .geometry import active_rect, crop_active
from .video_io import FrameReader

FRACTIONS = (.1,.3,.5,.7,.9)


def sampled_frames(reader, shot, plan):
    first,stop = shot["proxy_samples"]
    frames = []
    last = None
    for fraction in FRACTIONS:
        sample = round(max(0,stop-first-1)*fraction)
        index = min(reader.count-1,first+sample)
        if index != last:
            image = crop_active(reader.read(index),plan,shot)
            last = index
        frames.append((sample,image))
    return frames


def inspect(tracks, tmp, timings, checkpoint=None):
    stages = {"depth_focus": DepthFocus,"cast_reid": lambda: CastMemory(float(Fraction(tracks["fps"]))),
              "text_guard": TextGuard,"saliency":lambda:None}
    timings.update(saliency=0., visual_sample_decode=0.)
    with FrameReader(tmp/"proxy.mp4",cache=48) as reader:
        cache = {}
        segmenter = None
        for name,constructor in stages.items():
            start = perf_counter()
            journal = checkpoint.journal(name) if checkpoint else None
            cast = name=="cast_reid"
            model = None
            state = None
            for i,shot in enumerate(tracks["shots"]):
                if journal and (row:=journal.restore(i,shot)):
                    state = row.get("state")
                    continue
                if model is None:
                    model = constructor()
                    if cast and state is not None:
                        model.restore(state)
                if i in cache:
                    frames = cache[i]
                else:
                    sample_start = perf_counter()
                    frames = sampled_frames(reader,shot,tracks)
                    timings["visual_sample_decode"] += perf_counter()-sample_start
                    if len(tracks["shots"])<=100:
                        cache[i] = frames
                if name=="depth_focus":
                    if segmenter is None:
                        segmenter = ForegroundMasks()
                    images = [f for _,f in frames]
                    score_tracks(shot,frames,model.maps(images),segmenter.predict(images))
                elif cast:
                    model.update(shot,frames)
                    sample,image = frames[len(frames)//2]
                    faces = [d for d in shot["faces"] if abs(d["sample"]-sample)<=2]
                    if faces:
                        d = max(faces,key=lambda f:f["confidence"]*f["h"])
                        h,w = image.shape[:2]
                        x,y = d["x"],d["y"]+d["h"]
                        patch = image[max(0,int((y-.25*d["h"])*h)):int((y+.25*d["h"])*h),
                                      max(0,int((x-d["w"])*w)):int((x+d["w"])*w)]
                        if patch.size:
                            hsv = cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
                            hist = cv2.calcHist([hsv],[0,1],None,[12,4],[0,180,0,256]).ravel()
                            shot["clothing_hist"] = np.sqrt(hist/max(1,hist.sum())).tolist()
                elif name=="text_guard":
                    _,_,w,h = active_rect(tracks,shot)
                    model.scan(shot,frames,h*9/16/w)
                else:
                    saliency(shot,frames)
                if journal:
                    journal.save(i,shot,model.snapshot() if cast else None)
            del model
            segmenter = None
            gc.collect()
            torch.cuda.empty_cache()
            timings[name] = perf_counter()-start
    for name in (*stages,"saliency","visual_sample_decode"):
        timings[name] = round(timings[name],3)
    return tracks
