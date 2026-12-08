"""Sequential scene clustering over shot appearance and acoustic profiles."""
from fractions import Fraction

import cv2
import numpy as np
from scipy.io import wavfile


def unit(vector):
    return vector/max(1e-7,np.linalg.norm(vector))


def signature(image,audio):
    hsv = cv2.cvtColor(image,cv2.COLOR_RGB2HSV)
    color = cv2.calcHist([hsv],[0,1],None,[12,4],[0,180,0,256]).flatten()
    structure = cv2.resize(hsv[:,:,2],(8,6),interpolation=cv2.INTER_AREA).flatten().astype(float)
    if len(audio):
        samples = np.asarray(audio,dtype=np.float32)
        if samples.ndim>1:
            samples = samples.mean(axis=1)
        samples = samples[:32000]
        spectrum = np.log1p(np.abs(np.fft.rfft(samples*np.hanning(len(samples)))))
        sound = np.array([part.mean() if len(part) else 0. for part in np.array_split(spectrum,12)])
    else:
        sound = np.zeros(12)
    return np.r_[.75*unit(np.sqrt(color)),.55*unit(structure),.25*unit(sound)]


def assign_scenes(shots,thumb,meta,folder):
    first,fps = meta["first"],Fraction(meta["fps"])
    rate,audio = wavfile.read(folder/"mix.wav",mmap=True) if meta["audio"] else (0,[])
    rows = []
    for shot in shots:
        a,b = shot["start"]-first,shot["end"]+1-first
        center = (a+b)//2
        sample = round(center*rate/fps)
        rows.append(signature(thumb[center],audio[max(0,sample-rate//2):sample+rate//2]))
    features = np.stack(rows)
    adjacent = np.clip(np.sum(features[1:]*features[:-1],axis=1) /
                       np.maximum(1e-6,np.linalg.norm(features[1:],axis=1)*
                                  np.linalg.norm(features[:-1],axis=1)),0,1)
    for shot, similarity in zip(shots[1:], adjacent):
        shot["scene_similarity"] = float(similarity)
    prefix = np.vstack([np.zeros(features.shape[1]),features.cumsum(axis=0)])
    squares = np.r_[0,np.sum(features**2,axis=1).cumsum()]
    cost = np.full(len(shots)+1,np.inf)
    cost[0] = 0.
    previous = np.zeros(len(cost),dtype=int)
    for end in range(1,len(cost)):
        for start in range(max(0,end-80),end):
            if start and adjacent[start-1]>=.55 and (
                    end-start<2 or shots[end-1]["end"]+1-shots[start]["start"]<4*fps):
                continue
            total = prefix[end]-prefix[start]
            variance = squares[end]-squares[start]-total@total/(end-start)
            penalty = .03 if start and adjacent[start-1]<.55 else .33
            candidate = cost[start]+variance+penalty
            if candidate<cost[end]:
                cost[end],previous[end] = candidate,start
    end = len(shots)
    groups = []
    while end:
        start = int(previous[end])
        groups.append((start,end))
        end = start
    for scene,(start,end) in enumerate(groups[::-1]):
        for shot in shots[start:end]:
            shot["scene_id"] = scene
        shots[start]["scene_start"] = True
