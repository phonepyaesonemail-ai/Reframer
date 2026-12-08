"""Independent measurements on encoded program frames and native camera samples."""
from fractions import Fraction
import gc
from pathlib import Path

import cv2
import numpy as np

from .geometry import active_rect, crop_active, framing_boxes, pose
from .video_io import FrameReader

MODELS = Path("third_party/models")


def average(values):
    return round(float(np.mean(values)),5) if len(values) else None


def temporal_metrics(plan, speech=()):
    fps = float(Fraction(plan["fps"]))
    jerk, distances = [], []
    short = cuts = 0
    for entry in plan["entries"]:
        if entry.get("real_cut") is False:
            cuts += 1
            short += entry["end"]-entry["start"]+1 < .85*fps
            if speech:
                cut = entry["start"]
                distances.append(min(max(a-cut,cut-b,0) for a,b in speech)*1000/fps)
        if entry["mode"]!="crop":
            continue
        path = np.array([pose(entry,i) for i in range(entry["start"],entry["end"]+1)])
        _,_,w,h = active_rect(plan,entry)
        size = np.column_stack([h*9/16/w/path[:,2],1/path[:,2]])
        path[:,:2] = np.clip(path[:,:2],size/2,1-size/2)
        if len(path)>3:
            jerk.extend(np.sum((np.diff(path,n=3,axis=0)*fps**3)**2,axis=1))
    return dict(camera_jerk_rms=round(float(np.sqrt(np.mean(jerk))),5) if jerk else None,
                virtual_cuts=cuts,micro_cut_rate=short/max(cuts,1),
                cut_pause_alignment_ms=round(float(np.median(distances)),3) if distances else None)


def speech_pauses(tracks):
    spans = tracks.get("vocal_intervals",[])
    gaps = [(a[1],b[0]) for a,b in zip(spans,spans[1:]) if b[0]>a[1]]
    return gaps+[(i,i) for i in tracks.get("clause_boundaries",[])]


def program_samples(plan, output):
    offset = 0
    with FrameReader(output) as capture:
        for entry in plan["entries"]:
            count = entry["end"]-entry["start"]+1
            if entry["mode"]=="crop":
                for i in sorted({round((count-1)*value) for value in (.20,.5,.80)}):
                    image = capture.read(offset+i)
                    yield entry["start"]+i,entry,cv2.resize(image,(432,768),interpolation=cv2.INTER_AREA)
            offset += count


def model_weights(name):
    path = MODELS/name
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python -m pipeline.fetch_models.")
    return str(path)


def person_index(result):
    boxes = result.boxes.xywhn.cpu().numpy()
    if len(boxes)==0:
        return None
    centered = boxes[:,2]*boxes[:,3]*(1-.7*abs(boxes[:,0]-.5))
    return int(centered.argmax())


def program_verification(plan,output,tracks=None):
    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    eye_band,eye_positions,head_margin,clipping,fill = [],[],[],[],[]
    observations = list(program_samples(plan,output))
    frames = [image for _,_,image in observations]
    failures = []
    detector = YOLO(model_weights("yolo11m-pose.pt"))
    for start in range(0,len(frames),12):
        results = detector.predict(frames[start:start+12],imgsz=768,device=device,half=device==0,verbose=False,conf=.32)
        for index,result in enumerate(results,start):
            frame,entry,_ = observations[index]
            i = person_index(result)
            if i is None or result.keypoints is None or result.keypoints.conf is None:
                continue
            pts = result.keypoints.xyn[i].cpu().numpy()
            confident = result.keypoints.conf[i].cpu().numpy()>=.45
            visible = pts[:7][confident[:7]]
            if not len(visible):
                continue
            y_top = float(result.boxes.xyxyn[i,1].item())
            head_margin.append(y_top)
            eyes = pts[1:3][confident[1:3]]
            head = pts[:5][confident[:5]]
            head_clip = len(head)>0 and (np.any(head<.04) or np.any(head>.96))
            side_edge = np.any((visible[:,0]<.02)|(visible[:,0]>.98))
            shoulders_present = confident[5:7].sum()
            l,t,r,b = result.boxes.xyxyn[i].cpu().numpy()
            shoulder_clip = side_edge or shoulders_present==1 and (l<.02 or r>.98)
            if tracks and entry.get("selected_track") and entry.get("shot_scale") in {"CU","ECU"}:
                kind,ident = entry["selected_track"]
                nearby = [d for d in tracks["shots"][entry["shot_id"]].get(kind,[])
                          if d.get("id")==ident and d.get("shoulders") and abs(d["frame"]-frame)<=6]
                if nearby:
                    det = min(nearby,key=lambda d:abs(d["frame"]-frame))
                    s0,s1 = sorted(p[0] for p in det["shoulders"])
                    _,_,aw,ah = active_rect(plan,entry)
                    x,_,cw,_ = framing_boxes(plan,entry,frame)[0]
                    if (s1-s0)*aw>ah*9/16:
                        # Only the physically impossible outer shoulder span is exempt.
                        losses = (max(0,x-s0*aw),max(0,s1*aw-x-cw))
                        shoulder_clip = abs(losses[0]-losses[1])>.04*cw
            clipped = bool(head_clip or y_top<.012 and len(eyes)>0 or shoulder_clip)
            clipping.append(clipped)
            if clipped:
                failures.append(dict(frame=frame,shot_id=entry["shot_id"],head=bool(head_clip),
                                     shoulders=bool(shoulder_clip)))
            if len(eyes):
                y = float(eyes[:,1].mean())
                eye_positions.append(y)
                # Classify scale from measured anatomy in the output, independent of planner tags.
                span = abs(pts[1,0]-pts[2,0]) if len(eyes)==2 else 0.
                if .025<=span<=.38 and b-t>=.26:
                    eye_band.append(.25<=y<=.40)
    del detector
    gc.collect()
    torch.cuda.empty_cache()
    mask_model = YOLO(model_weights("yolo11n-seg.pt"))
    for start in range(0,len(frames),12):
        for result in mask_model.predict(frames[start:start+12],imgsz=512,classes=[0],
                                          device=device,half=device==0,verbose=False,conf=.30):
            i = person_index(result)
            if i is not None and result.masks is not None:
                polygon = result.masks.xyn[i].astype(np.float32)
                fill.append(float(np.clip(cv2.contourArea(polygon),0,1)))
    source_metrics = fidelity(plan,mask_model,device)
    del mask_model
    gc.collect()
    torch.cuda.empty_cache()
    return dict(**source_metrics,crop_samples=len(frames),eye_samples=len(eye_positions),eye_band_samples=len(eye_band),
                eye_line_norm=average(eye_positions),eye_line_in_band_rate=average(eye_band),
                head_margin_top=average(head_margin),scalp_clip_rate=average([v<.03 for v in head_margin]),
                head_clip_rate=sum(row["head"] for row in failures)/len(clipping) if clipping else None,
                chin_torso_clip_rate=average(clipping),pose_samples=len(clipping),clip_observations=failures,
                subject_fill_ratio=average(fill),mask_samples=len(fill))


def fidelity(plan,mask_model,device):
    from rapidocr_onnxruntime import RapidOCR

    ocr = RapidOCR(intra_op_num_threads=3,inter_op_num_threads=1,det_limit_side_len=640)
    saliency,sliced,raw_sliced,low_motion = [],[],[],[]
    action = []
    proxy = plan.get("edit_proxy")
    use_proxy = proxy and Path(proxy).is_file()
    origin = plan.get("proxy_origin",0) if use_proxy else 0
    with FrameReader(proxy if use_proxy else plan["source"],cache=4) as reader:
        for entry in plan["entries"]:
            if entry["mode"]=="split_stack":
                continue
            f = (entry["start"]+entry["end"])//2
            source = crop_active(reader.read(f-origin),plan,entry)
            image = cv2.resize(source,(480,270),interpolation=cv2.INTER_AREA)
            boxes = framing_boxes(plan,entry,f)
            _,_,width,height = active_rect(plan,entry)
            x,y,w,h = boxes[0] if boxes else (0,0,width,height)
            lo,hi,top,bottom = x/width,(x+w)/width,y/height,(y+h)/height
            detected,_ = ocr(image,use_det=True,use_cls=False,use_rec=False)
            lines = [np.asarray(p,dtype=np.float32).reshape(-1,2)/[480,270]
                     for p in detected or []]
            if lines:
                intersects = lambda p: p[:,0].min()<lo<p[:,0].max() or p[:,0].min()<hi<p[:,0].max()
                raw_sliced.append(any(intersects(p) for p in lines))
                # A detector proposal can be an actor or a tree. Read the text
                # in the source before counting the crop as cutting a word.
                recognized,_ = ocr(image,use_det=True,use_cls=False,use_rec=True)
                words = [np.asarray(poly).reshape(-1,2)/[480,270] for poly,word,score in recognized or []
                         if str(word).strip() and score>=.5]
                if words:
                    sliced.append(any(intersects(p) for p in words))
            direction = entry.get("direction") or {}
            if f>entry["start"]:
                previous = crop_active(reader.read(f-1-origin),plan,entry)
                current = cv2.cvtColor(cv2.resize(source,(320,180)),cv2.COLOR_BGR2GRAY)
                previous = cv2.cvtColor(cv2.resize(previous,(320,180)),cv2.COLOR_BGR2GRAY)
                flow = cv2.calcOpticalFlowFarneback(previous,current,None,.5,3,15,3,5,1.1,0)
                flow -= np.median(flow,axis=(0,1))
                weights = np.linalg.norm(flow,axis=-1)
                if entry["mode"]=="crop" and np.percentile(weights,90)<.42:
                    low_motion.append(np.ptp([pose(entry,n)[0] for n in
                                              range(entry["start"],entry["end"]+1)])<1e-4)
                if direction.get("shot_intent")=="action_focus":
                    weights += .05*np.abs(cv2.Laplacian(current,cv2.CV_32F))
                    action.append((image,weights,(lo,hi,top,bottom)))
    for start in range(0,len(action),12):
        batch = action[start:start+12]
        results = mask_model.predict([photo for photo,_,_ in batch],imgsz=480,
                                     device=device,half=device==0,verbose=False,conf=.35)
        for result,(_,weights,(lo,hi,top,bottom)) in zip(results,batch):
            if result.masks is not None:
                mask = np.zeros_like(weights,dtype=np.uint8)
                for polygon in result.masks.xyn:
                    cv2.fillPoly(mask,[np.round(polygon*[320,180]).astype(np.int32)],1)
                weights *= 1+mask
            if weights.sum()>1e-5:
                kept = weights[round(top*180):round(bottom*180),round(lo*320):round(hi*320)]
                saliency.append(float(kept.sum()/weights.sum()))
    return dict(saliency_recall=average(saliency),saliency_samples=len(saliency),
                raw_text_proposal_clip_rate=average(raw_sliced),text_clip_rate=average(sliced),text_samples=len(sliced),
                static_lock_ratio=average(low_motion),low_motion_samples=len(low_motion))


def evaluate(plan,output,tracks):
    return {**program_verification(plan,output,tracks),**temporal_metrics(plan,speech_pauses(tracks))}
