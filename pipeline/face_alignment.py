"""Five-point face alignment shared by ASD and ArcFace."""
import cv2
import numpy as np

TEMPLATE = np.float32([
    (38.295,51.696),(73.532,51.501),(56.025,71.737),(41.549,92.366),(70.730,92.204)
])


def detect_landmarks(detector,image,box):
    x,y,w,h = box
    ih,iw = image.shape[:2]
    left,top = max(0,round(x-.24*w)),max(0,round(y-.24*h))
    right,bottom = min(iw,round(x+1.24*w)),min(ih,round(y+1.24*h))
    crop = image[top:bottom,left:right]
    if not crop.size:
        return None
    pixels = cv2.resize(crop,(128,128))
    _,found = detector.detect(pixels)
    if found is None:
        return None
    face = max(found,key=lambda row:row[-1])
    pts = face[4:14].reshape(5,2)
    pts = np.vstack([pts[:2][pts[:2,0].argsort()],pts[2],pts[3:][pts[3:,0].argsort()]])
    return pts*[(right-left)/128,(bottom-top)/128]+[left,top]


def aligned_chip(image, landmarks):
    if landmarks is None:
        return None
    transform,_ = cv2.estimateAffinePartial2D(np.asarray(landmarks,dtype=np.float32),
                                             TEMPLATE,method=cv2.LMEDS)
    return None if transform is None else cv2.warpAffine(
        image,transform,(112,112),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
