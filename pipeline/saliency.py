import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def foreground(previous,current,detector=None):
    detector = detector or cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = detector.calc(current,previous,None)
    y,x = np.mgrid[:current.shape[0],:current.shape[1]].astype(np.float32)
    grid = np.stack([x,y],axis=-1)
    step = max(3,current.shape[1]//32)
    points = grid[step//2::step,step//2::step].reshape(-1,2)
    vectors = flow[step//2::step,step//2::step].reshape(-1,2)
    affine,inliers = cv2.estimateAffinePartial2D(points,points+vectors,method=cv2.RANSAC,
                                                ransacReprojThreshold=1.5)
    quality = float(inliers.mean()) if inliers is not None else 0.
    if affine is None or quality<.35:
        camera = grid+np.median(vectors,axis=0)
    else:
        camera = grid@affine[:,:2].T+affine[:,2]
    residual = np.linalg.norm(flow-(camera-grid),axis=2).astype(np.float32)
    warped = cv2.remap(previous,camera.astype(np.float32),None,cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
    color = cv2.absdiff(current,warped).astype(np.float32)
    residual = np.maximum(residual-np.percentile(residual,45),0)*2 + np.maximum(color-4,0)*.23
    return cv2.GaussianBlur(residual,(5,5),0),quality


def saliency(shot, frames):
    profiles, scores = [], []
    previous = None
    detector = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    for sample, image in frames:
        gray = cv2.cvtColor(cv2.resize(image, (320,180), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        gradients = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0),
                                  cv2.Sobel(gray, cv2.CV_32F, 0, 1))
        smooth = cv2.GaussianBlur(gradients, (13,13), 0)
        residual, inliers = foreground(previous,gray,detector) if previous is not None else (
            np.zeros(gray.shape,np.float32), 0.)
        previous = gray
        motion = np.maximum(residual-2., 0)
        visual = .57*smooth/(max(10.,float(np.percentile(smooth,95)))) + (
            .75*motion/max(8.,float(np.percentile(motion,95))))
        visual[:7] *= .25
        visual[-7:] *= .25
        for d in shot["objects"]:
            if abs(d["sample"]-sample)>2:
                continue
            x,y = round(d["x"]*320),round(d["y"]*180)
            w,h = max(2,round(d["w"]*160)),max(2,round(d["h"]*90))
            box = np.s_[max(0,y-h):min(180,y+h),max(0,x-w):min(320,x+w)]
            if motion[box].size:
                if d.get("is_ots_occluder"):
                    visual[box] *= .3
                    continue
                foreground_rank = d.get("depth_foreground_score",.25)
                visual[box] += d["confidence"]*(.15+foreground_rank)*(
                    .25+min(2.,float(motion[box].mean())/12))*(1+d.get("mask_area",0.))
        h = gaussian_filter1d(visual.mean(axis=0).reshape(80,4).mean(axis=1), 1.35)
        h /= max(1e-6,float(h.sum()))
        peaks, _ = find_peaks(np.r_[0., h, 0.], distance=7, prominence=.002)
        peaks = sorted((p-1 for p in peaks if 1<=p<=80), key=lambda p:h[p], reverse=True)[:5]
        motion_window = cv2.GaussianBlur(motion,(41,41),0)
        _,strength,_,(x,y) = cv2.minMaxLoc(motion_window)
        profiles.append(dict(sample=sample, energy=np.round(h,6).tolist(),
                             foreground=dict(x=x/320,y=y/180,strength=round(strength,3)),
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
