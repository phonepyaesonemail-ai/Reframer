"""Bounded CUDA CoTracker3 windows with bidirectional tracking from a seed."""
import gc
from contextlib import contextmanager
from fractions import Fraction
import importlib
import os
from statistics import median
from threading import Lock
from typing import Protocol

import cv2
import numpy as np
import torch

from .planner import dense_frames, solve_path, write_path
from .geometry import active_rect, scaled_rect
from .subjects import choose
from .video_io import FrameReader

GPU_LOCK = Lock()
INTERACTIVE_SIZE = (224,160)


class TrackerBackend(Protocol):
    def predict(self,images,seed,x,y,grid_width,grid_height): ...

    def close(self): ...


class CoTrackerBackend:
    def __init__(self,interactive=False):
        torch.hub.set_dir("third_party/models/torch-cache/hub")
        self.model = torch.hub.load("facebookresearch/co-tracker","cotracker3_online",
                                    trust_repo=True,skip_validation=True).cuda().eval()
        if interactive:
            self.model.interp_shape = INTERACTIVE_SIZE[::-1]
            self.model.model.model_resolution = self.model.interp_shape

    def predict(self,images,seed,x,y,grid_width,grid_height):
        return follow(self.model,images,seed,x,y,grid_width,grid_height)

    def close(self):
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


def create_backend(*,interactive=False) -> TrackerBackend:
    configured = os.environ.get("REFRAMER_TRACKER_BACKEND")
    if configured:
        module,name = configured.split(":",1)
        return getattr(importlib.import_module(module),name)(interactive=interactive)
    return CoTrackerBackend(interactive)


@contextmanager
def tracker():
    with GPU_LOCK:
        backend = create_backend()
        try:
            yield backend
        finally:
            backend.close()


def decode(reader,indices,active=None,*,size=(448,256),origin=0):
    result = []
    for frame in indices:
        image = reader.read(int(frame)-origin)
        if active is not None:
            x,y,w,h = active
            image = image[y:y+h,x:x+w]
        result.append(cv2.resize(image,size,interpolation=cv2.INTER_AREA)[:,:,::-1])
    return np.stack(result)


@torch.inference_mode()
def follow(model, images, seed, x, y, grid_width, grid_height):
    h,w = images.shape[1:3]
    offsets = np.array([(dx*grid_width,dy*grid_height)
                        for dy in (-1,0,1) for dx in (-1,0,1)])
    points = np.clip([x,y]+offsets,0,1)
    size = np.array([w-1,h-1])

    def direction(sequence):
        query = torch.as_tensor(np.column_stack([np.zeros(len(points)),points*size]),
                                dtype=torch.float32,device="cuda")[None]
        step = model.step
        # Fixed-size final window keeps the upstream online cache shape valid.
        window = 2*step
        for start in range(0,max(1,len(sequence)-step),step):
            indices = np.minimum(np.arange(start,start+window),len(sequence)-1)
            chunk = torch.as_tensor(sequence[indices],device="cuda").permute(0,3,1,2)[None].float()
            if start==0:
                model(chunk,queries=query,is_first_step=True)
            tracks, seen = model(chunk)
        return tracks[0,:len(sequence)].cpu().numpy()/size,seen[0,:len(sequence)].cpu().numpy()

    forward, visible = direction(images[seed:])
    if seed:
        reverse, reverse_visible = direction(images[seed::-1])
        forward = np.concatenate((reverse[:0:-1], forward))
        visible = np.concatenate((reverse_visible[:0:-1], visible))
    # Estimate the translation of the seed center rather than averaging whichever
    # side of the grid happens to remain visible during an occlusion.
    centers = np.full((len(images),2),np.nan)
    for i,(position,mask) in enumerate(zip(forward,visible)):
        usable = mask & np.isfinite(position).all(axis=1) & ((position>=0)&(position<=1)).all(axis=1)
        visible[i] = usable
        if usable.sum()>=2:
            centers[i] = [x,y]+np.median(position[usable]-points[usable],axis=0)
    centers[seed] = [x,y]
    valid = np.flatnonzero(np.isfinite(centers[:,0]))
    for axis in range(2):
        centers[:,axis] = np.interp(np.arange(len(images)),valid,centers[valid,axis])
    return centers.clip(0,1), visible.mean(axis=1)


def track_point_in_shot(video_path, shot_start, shot_end, seed_t_norm, seed_x_norm, seed_y_norm,
                        *, geometry=None, style="cinema_balanced", backend=None, reader=None,
                        origin=0, entry=None):
    from contextlib import nullcontext

    interactive = backend is not None
    with (nullcontext(reader) if reader else FrameReader(video_path)) as reader:
        fps = float(reader.fps)
        if not fps or shot_end<shot_start:
            raise ValueError("Invalid source or shot frame range")
        seed_frame = shot_start+round((shot_end-shot_start)*seed_t_norm)
        step = max(1,round(fps/(8 if interactive else 12)))
        indices = np.unique(np.r_[np.arange(shot_start,shot_end+1,step),seed_frame,shot_end])
        bounds = scaled_rect(geometry,entry or {},reader.width,reader.height) if geometry else None
        ratio = (bounds[3]/bounds[2] if bounds else reader.height/reader.width)*9/16
        images = decode(reader,indices,bounds,size=INTERACTIVE_SIZE if interactive else (448,256),origin=origin)
    with (nullcontext(backend) if backend else tracker()) as selected:
        points,_ = selected.predict(images,int(np.searchsorted(indices,seed_frame)),
                                    seed_x_norm,seed_y_norm,.012,.017)
    frames = np.unique(np.r_[dense_frames(shot_start,shot_end,fps,interactive=interactive),seed_frame])
    target = np.column_stack([np.interp(frames,indices,points[:,i]) for i in range(2)])
    from .planner import smooth_samples
    target = np.clip(smooth_samples(target,fps),0,1)
    path, _ = solve_path(frames,target,np.full(len(frames),.025),np.full(len(frames),.025),
                         np.ones(len(frames)),ratio,fps,style,click=True)
    entry = {"start":shot_start,"end":shot_end}
    write_path(entry,frames,path,force_keys=True)
    return entry["keyframes"]


def track_action(tracks,tmp,journal=None):
    fps = Fraction(tracks["fps"])
    candidates = []
    resumed = 0
    for i,shot in enumerate(tracks["shots"]):
        if journal and journal.restore(i,shot):
            resumed += 1
            continue
        key, group = choose(shot)
        first, stop = shot["proxy_samples"]
        if not group:
            intent = (shot.get("direction") or {}).get("shot_intent")
            if shot.get("has_wide_text") or intent=="title_or_text":
                continue
            motion = [{**d["foreground"],"sample":d["sample"]} for d in shot.get("saliency",[])
                      if d["camera_inliers"]>.55 and d["foreground"]["strength"]>10
                      and .07<d["foreground"]["x"]<.93 and .07<d["foreground"]["y"]<.93]
            group = [d for i,d in enumerate(motion) if any(
                abs(d["sample"]-other["sample"])<.45*(stop-first) and
                np.hypot(d["x"]-other["x"],d["y"]-other["y"])<.22
                for j,other in enumerate(motion) if i!=j)]
            if not group:
                continue
            key = ("foreground",0)
            group = [dict(d,w=.09,h=.12,confidence=min(.64,.36+d["strength"]/90)) for d in group]
        motion = np.ptp([d["x"] for d in group])
        persistence = len({d["sample"] for d in group})/(stop-first)
        hidden = np.mean([d.get("face_visible") is False for d in group])
        sparse_face = key[0]=="faces" and (persistence<.63 or hidden>.30) and motion>.045
        active_object = key[0]=="objects" and (motion>.09 or
                        median(d.get("motion_score",0.) for d in group)>.26)
        if stop-first>=6 and (sparse_face or active_object or key[0]=="foreground"):
            seed = max(group,key=lambda d:d["confidence"]*(.4+d.get("focus_weight",.4)))
            candidates.append((i,shot,key,group,seed))
    if candidates:
        with FrameReader(tmp/"proxy.mp4",cache=16) as reader, tracker() as backend:
            for i,shot,key,group,seed in candidates:
                first,stop = shot["proxy_samples"]
                seed_index = min(stop-1,first+seed["sample"])
                indices = np.unique(np.r_[np.arange(first,stop,3),seed_index,stop-1])
                bounds = scaled_rect(tracks,shot,reader.width,reader.height)
                images = decode(reader,indices,bounds)
                center,visibility = backend.predict(images,int(np.searchsorted(indices,seed_index)),
                                                    seed["x"],seed["y"],min(.055,seed["w"]*.30),
                                                    min(.08,seed["h"]*.30))
                width,height = (median(d[k] for d in group) for k in ("w","h"))
                shot["point_track"] = {"subject":list(key),"samples":[
                    dict(frame=min(shot["end"],max(shot["start"],tracks["first"]+round(i*fps/25))),
                         x=float(x),y=float(y),w=width,h=height,visibility=float(v))
                    for i,(x,y),v in zip(indices,center,visibility)]}
                if key[0]=="foreground":
                    confidence = median(d["confidence"] for d in group)
                    shot["foreground_subject"] = [
                        {**d,"sample":int(i-first),"id":0,"confidence":confidence}
                        for i,d in zip(indices,shot["point_track"]["samples"]) if d["visibility"]>=.33]
                if journal:
                    journal.save(i,shot)
    tracks["point_tracking"] = {"shots":len(candidates)+resumed,
                                "model":os.environ.get("REFRAMER_TRACKER_BACKEND","CoTracker3 online")}
    return tracks
