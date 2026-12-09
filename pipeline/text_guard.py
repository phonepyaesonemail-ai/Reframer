import cv2
import numpy as np


def confirmed_wide_text(shot):
    return bool(shot.get("has_wide_text") and any(
        r.get("role") == "title_card" and r.get("text", "").strip()
        and (r.get("recognition_confidence") or 0) >= .80
        for r in shot.get("text_regions", [])))


def text_role(x,y,right,bottom,crop_ratio):
    if y>=.78 or bottom<=.12:
        return "subtitle"
    if y>=.67:
        return "lower_third"
    if right-x>crop_ratio and y<.8 and bottom>.2:
        return "title_card"
    return "other"


class TextGuard:
    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR

        self.detector = RapidOCR(intra_op_num_threads=4, inter_op_num_threads=1,
                                 det_limit_type="max", det_limit_side_len=640)

    def scan(self, shot, sampled, crop_ratio):
        regions = []
        seen = set()
        for sample,image in sampled:
            if sample in seen:
                continue
            seen.add(sample)
            h,w = image.shape[:2]
            if w>640:
                image=cv2.resize(image,(640,max(1,round(h*640/w))),interpolation=cv2.INTER_AREA)
                h,w=image.shape[:2]
            result, _ = self.detector(image, use_det=True, use_cls=False, use_rec=True)
            lines = []
            for polygon, text, confidence in result or []:
                if confidence < .80 or sum(char.isalnum() for char in text) < 2:
                    continue
                points = np.asarray(polygon,dtype=float).reshape(-1,2)/[w,h]
                x,y = points.min(axis=0)
                r,b = points.max(axis=0)
                if b-y >= .022 and r-x >= .09:
                    lines.append((float(x),float(y),float(r),float(b),text,float(confidence)))
            dedup = set()
            for x,y,r,b,_,_ in lines:
                row = [line for line in lines if min(b,line[3])-max(y,line[1])>0
                       and max(x-line[2],line[0]-r) < .10]
                left, right = min(line[0] for line in row), max(line[2] for line in row)
                top,bottom = min(line[1] for line in row),max(line[3] for line in row)
                coords = tuple(round(float(np.clip(v,0,1)),4) for v in (left,top,right,bottom))
                if coords in dedup:
                    continue
                dedup.add(coords)
                x,y,r,b = coords
                role = text_role(x,y,r,b,crop_ratio)
                frame = min(shot["end"],shot["start"]+round(
                    sample*(shot["end"]-shot["start"])/max(1,shot["proxy_samples"][1]-shot["proxy_samples"][0]-1)))
                row.sort()
                regions.append(dict(frame=frame,x=x,y=y,w=round(r-x,4),h=round(b-y,4),role=role,
                                    text=" ".join(line[4] for line in row),
                                    recognition_confidence=min(line[5] for line in row)))
        shot["text_regions"] = regions
        shot["has_wide_text"] = any(region["role"]=="title_card" for region in regions)
        shot["force_blur_fit"] = shot["has_wide_text"]


def confirm_cached_text(tracks, folder):
    from .geometry import active_rect
    from .intelligence import sampled_frames
    from .video_io import FrameReader

    # Revisit detection-only OCR artifacts without rerunning depth, saliency or tracking.
    suspects = [s for s in tracks["shots"] if s.get("has_wide_text")]
    if suspects:
        guard = TextGuard()
        with FrameReader(folder/"proxy.mp4") as reader:
            for shot in suspects:
                _, _, w, h = active_rect(tracks, shot)
                guard.scan(shot, sampled_frames(reader, shot, tracks), h*9/16/w)
    return tracks
