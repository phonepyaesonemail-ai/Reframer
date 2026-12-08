import cv2
import numpy as np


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
            result, _ = self.detector(image, use_det=True, use_cls=False, use_rec=False)
            lines = []
            for polygon in result or []:
                points = np.asarray(polygon,dtype=float).reshape(-1,2)/[w,h]
                x,y = points.min(axis=0)
                r,b = points.max(axis=0)
                if b-y >= .022 and r-x >= .09:
                    lines.append((float(x),float(y),float(r),float(b)))
            dedup = set()
            for x,y,r,b in lines:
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
                regions.append(dict(frame=frame,x=x,y=y,w=round(r-x,4),h=round(b-y,4),role=role))
        shot["text_regions"] = regions
        shot["has_wide_text"] = any(region["role"]=="title_card" for region in regions)
        shot["force_blur_fit"] = shot["has_wide_text"]
