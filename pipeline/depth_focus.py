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
            tensors = self.processor(images=batch, return_tensors="pt")
            with torch.autocast("cuda",dtype=torch.float16):
                depth = self.model(pixel_values=tensors.pixel_values.cuda().half()).predicted_depth
            maps = torch.nn.functional.interpolate(depth.float()[:, None],
                                                    size=batch[0].shape[:2], mode="bilinear",
                                                    align_corners=False)[:, 0].cpu().numpy()
            predictions.extend(maps)
        return predictions


def score_tracks(shot, frames, maps):
    groups = defaultdict(list)
    for kind in ("faces", "objects"):
        for det in shot[kind]:
            groups[kind, det["id"]].append(det)
    stats = defaultdict(list)
    for (sample, image), depth in zip(frames, maps):
        h, w = depth.shape
        dynamic = max(float(np.percentile(depth, 90)-np.percentile(depth, 10)), 1e-4)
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
            background = float(np.median(ring)) if len(ring) else float(np.median(depth))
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
