import cv2
import numpy as np


class TextGuard:
    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR

        self.detector = RapidOCR(intra_op_num_threads=4, inter_op_num_threads=1,
                                 det_limit_type="max", det_limit_side_len=640)

    def scan(self, shot, sampled, crop_ratio):
        regions = []
        faces = shot.get("faces", [])
        if faces:
            from .subjects import choose

            primary, group = choose(shot)
            if (primary and primary[0]=="faces" and
                    np.median([d["w"]*d["h"] for d in group])>.15 and
                    np.median([d.get("sharpness_score",0) for d in group])>=.65):
                shot.update(text_regions=[],has_wide_text=False,text_guard_skipped="sharp_close_up")
                return
        for index in (1,3):
            _, image = sampled[index]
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
            for x,y,r,b in lines:
                row = [line for line in lines if min(b,line[3])-max(y,line[1])>0
                       and max(x-line[2],line[0]-r) < .10]
                left, right = min(line[0] for line in row), max(line[2] for line in row)
                if right-left > crop_ratio and (b-y >= .032 or len(row)>1):
                    regions.append([round(a,4) for a in (left,y,right,b)])
        shot["text_regions"] = regions
        shot["has_wide_text"] = bool(regions)
