"""TransNetV2 on the ingest tap and per-shot matte analysis."""
from collections import Counter

import cv2
import numpy as np
import torch
from transnetv2_pytorch import TransNetV2

from .ingest import TAP_W, TAP_H
from .scenes import assign_scenes


def scan_mattes(images, width, height):
    # Inspect only nearly uniform dark border lines; a black frame is inconclusive.
    candidates = []
    for image in images:
        gray = cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
        if np.percentile(gray,80)<28:
            continue
        dark = gray<=22
        rows,cols = dark.mean(axis=1)>=.98,dark.mean(axis=0)>=.98
        top,bottom = int(np.argmin(rows)),int(np.argmin(rows[::-1]))
        left,right = int(np.argmin(cols)),int(np.argmin(cols[::-1]))
        if top+bottom>len(rows)*.46 or left+right>len(cols)*.48:
            continue
        if max(top,bottom)<=1:
            top=bottom=0
        if max(left,right)<=1:
            left=right=0
        candidates.append((left,top,right,bottom))
    if not candidates:
        return 0,0,width,height
    left,top,right,bottom = np.quantile(candidates,.35,axis=0)
    l,r,t,b = (2*round(k*n/d/2) for k,n,d in ((left,width,TAP_W),(right,width,TAP_W),
                                               (top,height,TAP_H),(bottom,height,TAP_H)))
    return l,t,width-l-r,height-t-b


def detect(meta,folder):
    count,width,height,first = (meta[k] for k in ("frames","width","height","first"))
    rgb = np.memmap(folder/"frames.rgb",dtype=np.uint8,mode="r",shape=(count,TAP_H,TAP_W,3))
    sample = np.linspace(0,count-1,min(80,count),dtype=int)
    x,y,w,h = scan_mattes(rgb[sample],width,height)
    l,t = round(x*TAP_W/width),round(y*TAP_H/height)
    r,b = round((x+w)*TAP_W/width),round((y+h)*TAP_H/height)
    thumb = np.stack([cv2.resize(frame[t:b,l:r],(48,27),interpolation=cv2.INTER_AREA) for frame in rgb])
    flags = (torch.are_deterministic_algorithms_enabled(),torch.is_deterministic_algorithms_warn_only_enabled(),
             torch.backends.cudnn.deterministic,torch.backends.cudnn.benchmark)
    signals,gradual = [],[]
    try:
        model = TransNetV2(device="cuda").eval()
        with torch.inference_mode():
            for start in range(0,count,24_000):
                end = min(count,start+24_000)
                a,b = max(0,start-64),min(count,end+64)
                scores,all_scores = model.predict_frames(torch.from_numpy(thumb[a:b]).cuda(),quiet=True)
                signals.append(scores.numpy()[start-a:end-a])
                gradual.append(all_scores.numpy()[start-a:end-a])
        del model
    finally:
        torch.use_deterministic_algorithms(flags[0],warn_only=flags[1])
        torch.backends.cudnn.deterministic,torch.backends.cudnn.benchmark = flags[2:]
    sharp = np.concatenate(signals)
    edges = np.flatnonzero(np.diff(np.r_[False,sharp>.5,False]))
    cuts = {0,count}
    transitions = {}
    for start,stop in edges.reshape(-1,2):
        a,b = max(1,start),min(count,stop+1)
        if a<b and not (start==0 and stop==count):
            difference = np.abs(thumb[a:b].astype(np.int16)-thumb[a-1:b-1]).mean(axis=(1,2,3))
            cuts.add(int(a+np.argmax(difference)))
    all_frames = np.concatenate(gradual)
    edges = np.flatnonzero(np.diff(np.r_[False,all_frames>.35,False]))
    for start,stop in edges.reshape(-1,2):
        if stop-start<4 or sharp[start:stop].max()>.5 or start==0 or stop==count:
            continue
        # Keep the outgoing composition through the gradual transition.
        boundary = int(stop)
        if any(abs(boundary-cut)<3 for cut in cuts):
            continue
        cuts.add(boundary)
        is_fade = float(np.min(thumb[start:stop].mean(axis=(1,2,3))))<24.
        transitions[boundary] = ("fade" if is_fade else "dissolve",[first+int(start),first+int(stop)-1])
    spans = list(zip(sorted(cuts)[:-1],sorted(cuts)[1:]))
    mattes = [scan_mattes(rgb[np.linspace(a,b-1,min(24,b-a),dtype=int)],width,height) for a,b in spans]
    frequency = Counter()
    for (a,b),rect in zip(spans,mattes):
        frequency[rect] += b-a
    default = frequency.most_common(1)[0][0]
    shots = []
    for i,((a,b),rect) in enumerate(zip(spans,mattes)):
        row = dict(shot_id=i,scene_id=0,start=first+a,end=first+b-1,
                   transition_in="none" if not i else "hard")
        if a in transitions:
            row["transition_in"],row["transition_span"] = transitions[a]
        if any(abs(p-q)>.03*size for p,q,size in zip(rect,default,(width,height,width,height))):
            row["active_rect"] = list(rect)
        shots.append(row)
    assign_scenes(shots,thumb,meta,folder)
    x,y,w,h = default
    return {**meta,"active_x":x,"active_y":y,"active_w":w,"active_h":h,
            "crop_w":int(h*9/16),"shots":shots}
