import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def foreground(previous, current):
    points = cv2.goodFeaturesToTrack(previous, 160, .012, 6)
    if points is None or len(points) < 8:
        return np.zeros(current.shape, np.float32), 0.
    moved, good, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    if moved is None or good is None:
        return np.zeros(current.shape, np.float32), 0.
    good = good.ravel().astype(bool)
    if good.sum() < 8:
        return np.zeros(current.shape, np.float32), 0.
    affine, inliers = cv2.estimateAffinePartial2D(points[good], moved[good], method=cv2.RANSAC,
                                                 ransacReprojThreshold=2.)
    if affine is None or inliers is None or float(inliers.mean()) < .34:
        return np.zeros(current.shape, np.float32), 0.
    size = current.shape[::-1]
    aligned = cv2.warpAffine(previous, affine, size, borderMode=cv2.BORDER_REPLICATE)
    valid = cv2.warpAffine(np.ones(previous.shape,np.uint8), affine, size)
    residual = cv2.GaussianBlur(cv2.absdiff(aligned, current).astype(np.float32), (5,5), 0)
    residual = np.maximum(residual-np.percentile(residual, 65), 0)*valid
    return residual, float(inliers.mean())


def saliency(shot, frames):
    profiles, scores = [], []
    previous = None
    for sample, image in frames:
        gray = cv2.cvtColor(cv2.resize(image, (320,180), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        gradients = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0),
                                  cv2.Sobel(gray, cv2.CV_32F, 0, 1))
        smooth = cv2.GaussianBlur(gradients, (13,13), 0)
        residual, inliers = foreground(previous, gray) if previous is not None else (
            np.zeros(gray.shape,np.float32), 0.)
        previous = gray
        motion = np.maximum(residual-2., 0)
        visual = .57*smooth/(max(10.,float(np.percentile(smooth,95)))) + (
            .75*motion/max(8.,float(np.percentile(motion,95))))
        visual[:7] *= .25
        visual[-7:] *= .25
        h = gaussian_filter1d(visual.mean(axis=0).reshape(80,4).mean(axis=1), 1.35)
        h /= max(1e-6,float(h.sum()))
        peaks, _ = find_peaks(np.r_[0., h, 0.], distance=7, prominence=.002)
        peaks = sorted((p-1 for p in peaks if 1<=p<=80), key=lambda p:h[p], reverse=True)[:5]
        profiles.append(dict(sample=sample, energy=np.round(h,6).tolist(),
                             peaks=[round((p+.5)/80,4) for p in peaks],
                             camera_inliers=round(inliers,3)))
        scores.append((sample,motion))
    shot["saliency"] = profiles
    for det in shot["faces"]+shot["objects"]:
        _, motion = min(scores,key=lambda row:abs(row[0]-det["sample"]))
        x0 = max(0, int((det["x"]-det["w"]/2)*320))
        x1 = min(320, int((det["x"]+det["w"]/2)*320)+1)
        y0 = max(0, int((det["y"]-det["h"]/2)*180))
        y1 = min(180, int((det["y"]+det["h"]/2)*180)+1)
        box = motion[y0:y1,x0:x1]
        det["motion_score"] = round(float(np.clip(box.mean()/20,0,1)),4) if box.size else 0.
