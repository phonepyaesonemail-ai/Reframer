"""Associate COCO head landmarks with the existing face and person tracks."""
from fractions import Fraction
from pathlib import Path

import numpy as np

from .analyze import proxy_slice
from .video_io import FrameReader

WEIGHTS = Path("third_party/models/yolo11n-pose.pt")


def landmarks(points, confidence):
    valid = confidence >= .35
    eyes = [i for i in (1, 2) if valid[i]]
    ears = [i for i in (3, 4) if valid[i]]
    shoulders = [i for i in (5, 6) if valid[i]]
    if eyes or valid[0]:
        anchor = points[eyes].mean(axis=0) if eyes else points[0]
    elif ears:
        anchor = points[ears].mean(axis=0)
    elif len(shoulders) == 2:
        anchor = points[shoulders].mean(axis=0)
        anchor[1] -= max(.025, abs(points[5, 0]-points[6, 0])*.65)
    else:
        return None
    gaze = "center"
    if valid[0] and (ears or len(shoulders) == 2):
        ref = points[ears or shoulders].mean(axis=0)
        span = abs(points[5, 0]-points[6, 0]) if len(shoulders)==2 else .08
        offset = points[0, 0]-ref[0]
        if abs(offset) > max(.009, span*.105):
            gaze = "right" if offset > 0 else "left"
    safe = [float(v) for v in np.r_[points[valid][:,:2].min(axis=0),points[valid][:,:2].max(axis=0)]]
    upper = points[[i for i in range(13) if valid[i]]]
    if len(upper):
        safe = [float(v) for v in np.r_[upper.min(axis=0),upper.max(axis=0)]]
    return {"eye_x":float(np.clip(anchor[0],0,1)), "eye_y":float(np.clip(anchor[1],0,1)),
            **({"shoulders":points[[5,6]].tolist()} if len(shoulders)==2 else {}),
            "face_confidence":float(max(confidence[:3])), "facing":gaze, "face_visible":bool(eyes or valid[0]),"body_safe_box":safe}


def inspect_pose(tracks, tmp, journal=None):
    from ultralytics import YOLO

    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Missing YOLO11 Pose weights at {WEIGHTS}")
    model = None
    fps = Fraction(tracks["fps"])
    with FrameReader(tmp/"proxy.mp4",cache=24) as reader:
        for i,shot in enumerate(tracks["shots"]):
            if journal and journal.restore(i,shot):
                continue
            if model is None:
                model = YOLO(str(WEIGHTS))
            first, stop = shot["proxy_samples"]
            for start in range(first, stop, 48):
                indices = list(range(start, min(stop,start+48), 4))
                with_frames = list(proxy_slice(reader,start,indices[-1]-start+1,tracks,shot))[::4]
                results = model.predict(with_frames, imgsz=480, half=True, device=0, verbose=False)
                for index, result in zip(indices, results):
                    if result.keypoints is None or result.keypoints.conf is None:
                        continue
                    frame = min(shot["end"],max(shot["start"],tracks["first"]+round(index*fps/25)))
                    detections = [
                        d for kind in ("faces","objects") for d in shot[kind]
                        if abs(d["sample"]-(index-first))<=2
                        and (kind=="faces" or d.get("class_id")==0)
                    ]
                    for points, conf, box in zip(result.keypoints.xyn.cpu().numpy(),
                                                 result.keypoints.conf.cpu().numpy(),
                                                 result.boxes.xywhn.cpu().numpy()):
                        signal = landmarks(points,conf)
                        if signal is None:
                            continue
                        x,y,w,h = box
                        signals = shot.setdefault("pose",[])
                        signals.append({**signal,"frame":frame,"x":float(x),"y":float(y),
                                        "w":float(w),"h":float(h)})
                        for d in detections:
                            head_distance = abs(d["x"]-signal["eye_x"])+abs(d["y"]-signal["eye_y"])
                            person_distance = abs(d["x"]-x)+abs(d["y"]-y)
                            is_person = "class_id" in d
                            distance = person_distance if is_person else head_distance
                            limit = max(.06,float(w)*.30) if is_person else max(.032,d["w"]*.65)
                            if distance < limit and distance < d.get("pose_distance",1):
                                d.update(signal,pose_distance=float(distance))
            if journal:
                journal.save(i,shot)
    return tracks
