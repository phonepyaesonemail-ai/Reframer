from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch


def box_bounds(det, width, height, scale=1.):
    x, y, w, h = (det[k] for k in ("x", "y", "w", "h"))
    return (max(0, int((x-w*scale/2)*width)), max(0, int((y-h*scale/2)*height)),
            min(width, int(np.ceil((x+w*scale/2)*width))),
            min(height, int(np.ceil((y+h*scale/2)*height))))


class DepthFocus:
    def __init__(self):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        weights = Path("third_party/models/depth-v2-small")
        self.processor = AutoImageProcessor.from_pretrained(weights, local_files_only=True,
                                                            use_fast=False)
        self.model = AutoModelForDepthEstimation.from_pretrained(
            weights, local_files_only=True, torch_dtype=torch.float16).cuda().eval()

    @torch.inference_mode()
    def maps(self, images):
        predictions = []
        for start in range(0, len(images), 5):
            batch = [cv2.cvtColor(x, cv2.COLOR_BGR2RGB) for x in images[start:start+5]]
            tensors = self.processor(images=batch,size={"height":392,"width":392},return_tensors="pt")
            with torch.autocast("cuda",dtype=torch.float16):
                depth = self.model(pixel_values=tensors.pixel_values.cuda().half()).predicted_depth
            maps = torch.nn.functional.interpolate(depth.float()[:, None],
                                                    size=batch[0].shape[:2], mode="bilinear",
                                                    align_corners=False)[:, 0].cpu().numpy()
            predictions.extend(maps)
        return predictions


class ForegroundMasks:
    def __init__(self):
        from ultralytics import YOLO

        weights = Path("third_party/models/yolo11n-seg.pt")
        if not weights.is_file():
            raise FileNotFoundError("Run python -m pipeline.fetch_models to provision segmentation")
        self.model = YOLO(str(weights))

    def predict(self,images):
        rows = []
        for image,result in zip(images,self.model.predict(images,imgsz=640,device=0,half=True,
                                                          conf=.20,verbose=False)):
            masks = []
            if result.masks is not None:
                boxes = result.boxes.xywhn.cpu().numpy()
                labels = result.boxes.cls.cpu().numpy().astype(int)
                h,w = image.shape[:2]
                for box,label,polygon in zip(boxes,labels,result.masks.xyn):
                    mask = np.zeros((h,w),np.uint8)
                    cv2.fillPoly(mask,[np.round(polygon*[w,h]).astype(np.int32)],1)
                    if mask.any():
                        masks.append((box,label,mask))
            rows.append(masks)
        return rows


def tag_occluders(shot,groups):
    faces = shot["faces"]
    for key,group in groups.items():
        if key[0]!="objects" or group[0].get("class_id")!=0:
            continue
        evidence = [d for d in group if "mask_depth" in d]
        if not evidence:
            continue
        hits = 0
        for d in evidence:
            def inside(face):
                return (abs(face["sample"]-d["sample"])<=4 and abs(face["x"]-d["x"])<d["w"]*.45 and
                        d["y"]-d["h"]*.52<=face["y"]<=d["y"]+d["h"]*.12 and
                        face.get("face_visible",True) and face["confidence"]>=.52)
            if (d.get("mask_touches_border") and d["sharpness_score"]<.25
                    and not d.get("face_visible") and not any(inside(f) for f in faces)
                    and any(f["sharpness_score"]>d["sharpness_score"]+.22 and
                            f.get("mask_depth",f.get("relative_depth",1.))<d["mask_depth"]-.08
                            for f in faces if abs(f["sample"]-d["sample"])<=4)):
                hits += 1
        if hits and hits/len(evidence)>=.35:
            for det in group:
                det["is_ots_occluder"] = True


def score_tracks(shot, frames, maps, masks=None):
    groups = defaultdict(list)
    for kind in ("faces", "objects"):
        for det in shot[kind]:
            groups[kind, det["id"]].append(det)
    stats = defaultdict(list)
    for (sample,image),depth,instances in zip(frames,maps,masks or [[] for _ in frames]):
        h, w = depth.shape
        dynamic = max(float(np.percentile(depth, 90)-np.percentile(depth, 10)), 1e-4)
        median_depth = float(np.median(depth))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        for key, track in groups.items():
            det = min(track, key=lambda d: abs(d["sample"]-sample))
            if abs(det["sample"]-sample) > 4:
                continue
            x0, y0, x1, y1 = box_bounds(det, w, h)
            if x1-x0 < 4 or y1-y0 < 4:
                continue
            x2,y2,x3,y3 = box_bounds(det, w, h, 1.8)
            ring = depth[y2:y3, x2:x3].copy()
            ring[y0-y2:y1-y2, x0-x2:x1-x2] = np.nan
            foreground = float(np.median(depth[y0:y1,x0:x1]))
            ring = ring[np.isfinite(ring)]
            background = float(np.median(ring)) if len(ring) else median_depth
            if key[0]=="objects":
                match = min((row for row in instances if row[1]==det.get("class_id")),
                            key=lambda row: abs(row[0][0]-det["x"])+abs(row[0][1]-det["y"]),
                            default=None)
                if match and abs(match[0][0]-det["x"])+abs(match[0][1]-det["y"])<.12:
                    mask = match[2].astype(bool)
                    foreground = float(np.median(depth[mask]))
                    radius = min(45,max(3,round(min(x1-x0,y1-y0)*.3)))
                    distance = cv2.distanceTransform(1-match[2],cv2.DIST_L2,3)
                    outer = ~mask & (distance<=radius)
                    if outer.any():
                        background = float(np.median(depth[outer]))
                    det["mask_touches_border"] = bool(mask[-3:].any() or mask[:,:3].any() or mask[:,-3:].any())
                    det["mask_depth"] = (foreground-median_depth)/dynamic
                    det["mask_area"] = float(mask.mean())
                    if det.get("class_id")==0:
                        ys,xs = np.nonzero(mask)
                        top_mask = ys<=ys.min()+.62*(ys.max()-ys.min())
                        if top_mask.any():
                            base = det.get("body_safe_box",[1.,1.,0.,0.])
                            safe = [min(base[0],float(xs[top_mask].min()/w)),
                                    min(base[1],float(ys[top_mask].min()/h)),
                                    max(base[2],float((xs[top_mask].max()+1)/w)),
                                    max(base[3],float((ys[top_mask].max()+1)/h))]
                            det["body_safe_box"] = safe
                            for face in shot["faces"]:
                                if (abs(face["sample"]-sample)<=2 and safe[0]<face["x"]<safe[2]
                                        and safe[1]<face["y"]<safe[3]):
                                    face.setdefault("body_safe_box",safe)
            det["relative_depth"] = (foreground-median_depth)/dynamic
            separation = float(np.clip(.42+(foreground-background)/dynamic, 0., 1.))
            stop = y1 if key[0] == "faces" else max(y0+3, (y0+y1)//2)
            sharp = float(cv2.Laplacian(gray[y0:stop, x0:x1], cv2.CV_32F).var())
            stats[key].append((separation, sharp))
    reference = max(18., max((np.median([r[1] for r in records]) for records in stats.values()),
                             default=0.))
    for key, track in groups.items():
        measurements = stats[key]
        if measurements:
            depth, sharp = np.median(measurements, axis=0)
            sharp = float(np.clip(np.log1p(sharp)/np.log1p(max(80., reference)), 0., 1.))
            depth = float(depth)
            focus = sharp**1.65*(.30+.70*depth)
        else:
            depth, sharp, focus = .35, .35, .18
        for det in track:
            det.update(depth_foreground_score=round(depth,4), sharpness_score=round(sharp,4),
                       focus_weight=round(focus,4))
    tag_occluders(shot,groups)
