"""Solve same-angle compositions from the visible subjects' pixel bounds."""
from dataclasses import dataclass
from statistics import median

import numpy as np
from scipy.ndimage import uniform_filter1d

from .schemas import MAX_AUTO_PANEL_ZOOM


CONTEXT_CLASSES = {
    "bicycle":1,"motorcycle":3,"backpack":24,"umbrella":25,"handbag":26,"suitcase":28,
    "sports ball":32,"skateboard":36,"bottle":39,"horse":17,"dog":16,
}


@dataclass(frozen=True)
class Divergence:
    start: int
    end: int
    shared: np.ndarray
    top: np.ndarray
    bottom: np.ndarray
    tracks: tuple
    context: tuple | None
    context_panel: int | None
    context_name: str


def tracked_bounds(group, frames, fps):
    rows = sorted(group,key=lambda d:d['frame'])
    if not rows:
        return np.zeros((len(frames),4)),np.zeros(len(frames),dtype=bool)
    time = np.array([d['frame'] for d in rows])
    values = np.array([[d['x']-d['w']/2,d['y']-d['h']/2,d['x']+d['w']/2,d['y']+d['h']/2] for d in rows])
    bounds = np.clip(np.column_stack([np.interp(frames,time,col) for col in values.T]),0,1)
    left = np.clip(np.searchsorted(time,frames,side='right')-1,0,len(time)-1)
    right = np.clip(np.searchsorted(time,frames,side='left'),0,len(time)-1)
    valid = (frames>=time[0]) & (frames<=time[-1]) & (time[right]-time[left]<=round(.30*fps))
    return bounds,valid


def union(a,b):
    return np.column_stack([np.minimum(a[:,:2],b[:,:2]),np.maximum(a[:,2:],b[:,2:])])


def isolate_paths(left,right,width,height,fps):
    """Fit each subject plus margins on its own side of a shared partition.

    The partition may move with the action. A constant zoom is preferred over
    per-frame zoom variation. Empty or impossible intervals are marked invalid.
    """
    base = np.array([min(1.,height*(9/8)/width),min(1.,width/(height*(9/8)))])
    pixels = np.array([2/width,2/height])
    targets = []
    for subject in (left,right):
        margin = np.maximum(pixels,(subject[:,2:]-subject[:,:2])*[.04,.06])
        targets.append(np.column_stack([np.maximum(0,subject[:,:2]-margin),
                                        np.minimum(1,subject[:,2:]+margin)]))
    a,b = targets
    min_w = base[0]/MAX_AUTO_PANEL_ZOOM
    cut_low = np.maximum(a[:,2],min_w)+pixels[0]
    cut_high = np.minimum(b[:,0],1-min_w)-pixels[0]
    cut = np.clip(.5,cut_low,cut_high)
    apertures = (np.column_stack([np.zeros(len(a)),cut-pixels[0]]),
                 np.column_stack([cut+pixels[0],np.ones(len(b))]))
    limits = []
    valid = cut_low<=cut_high
    for target,aperture in zip(targets,apertures):
        size = np.maximum(1e-8,target[:,2:]-target[:,:2])
        low = np.maximum(1,base[0]/np.maximum(1e-8,aperture[:,1]-aperture[:,0]))
        high = np.minimum(MAX_AUTO_PANEL_ZOOM,np.min(base/size,axis=1))
        valid &= low<=high+1e-8
        limits.append((low,high))
    return targets,apertures,limits,valid


def panel_poses(target,aperture,limits,width,height,fps):
    base = np.array([min(1.,height*(9/8)/width),min(1.,width/(height*(9/8)))])
    low,high = limits
    window = max(1,round(.18*fps)|1)
    desired = base[0]/max(.36,1.30*np.median(target[:,2]-target[:,0]))
    minimum,maximum = float(low.max()),float(high.min())
    if minimum<=maximum:
        zoom = np.full(len(target),np.clip(desired,minimum,maximum))
    else:
        zoom = np.clip(uniform_filter1d(np.clip(desired,low,high),window),low,high)
    half = base/(2*zoom[:,None])
    lower = np.maximum(np.column_stack((aperture[:,0],np.zeros(len(target))))+half,target[:,2:]-half)
    upper = np.minimum(np.column_stack((aperture[:,1],np.ones(len(target))))-half,target[:,:2]+half)
    center = uniform_filter1d((target[:,:2]+target[:,2:])/2,window,axis=0)
    return np.column_stack((np.clip(center,lower,upper),zoom))


def isolate_tracks(groups,tracks,frames,width,height,fps):
    """Use a split only when both tracked subjects can be isolated for the entire cut."""
    (left,shown_left),(right,shown_right) = [tracked_bounds(groups.get(tuple(track),[]),frames,fps) for track in tracks]
    targets,apertures,limits,valid = isolate_paths(left,right,width,height,fps)
    if (shown_left & shown_right & valid).all():
        return [panel_poses(target,aperture,bounds,width,height,fps)
                for target,aperture,bounds in zip(targets,apertures,limits)]
    return None


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return zip(edges[::2],edges[1::2])


def divergence(shot,groups,width,height,fps):
    if (shot.get('grammar') not in {'WIDE_ACTION','TWO_SHOT_FACING','ESTABLISHING_WIDE'} or
            shot.get('transition_in') in {'dissolve','fade','gradual'} or
            (shot.get('direction') or {}).get('shot_intent')=='title_or_text'):
        return None
    first,last = shot['start'],shot['end']
    frames = np.arange(first,last+1)
    hold = max(1,int(np.ceil(fps)))
    lead = max(2,round(.55*fps))
    if len(frames)<lead+hold:
        return None
    candidates = []
    for key,group in groups.items():
        is_person = (key[0]=='objects' and sum(d.get('class_id')==0 for d in group)>=.55*len(group))
        is_face = key[0]=='faces' and median(d['h'] for d in group)<=.20
        if (is_person or is_face) and median(d['confidence'] for d in group)>=.48 and median(d['h'] for d in group)<=.55:
            sample,visible = tracked_bounds(group,frames,fps)
            if not visible[:lead].all():
                continue
            candidates.append((key,sample,visible))
    people = [c for c in candidates if c[0][0]=='objects']
    pair = people if len(people)>=2 else [c for c in candidates if c[0][0]=='faces']
    if len(pair)!=2:
        return None
    pair.sort(key=lambda item:float(np.median(item[1][:lead,0])))
    (left_key,a,seen_a),(right_key,b,seen_b) = pair
    primary = union(a,b)
    visible = seen_a & seen_b & (a[:,2]<b[:,0])
    span = primary[:,2]-primary[:,0]
    portrait = min(1.,height*(9/16)/width)
    if not np.all(visible[:lead] & (span[:lead]<=min(.50,portrait))):
        return None

    # A named, nearby context track can widen the two editorial groups even while the
    # runners' centers alone are less than half a frame apart.
    wide = span>.54
    options = [(a,b,visible & wide,None,None,"")]
    context_name = (shot.get("direction") or {}).get("narrative_object","").strip().casefold()
    context_name = context_name.removeprefix("the ").removeprefix("a ")
    object_class = CONTEXT_CLASSES.get(context_name)
    objects = [(key,group) for key,group in groups.items() if key[0]=='objects' and key not in (left_key,right_key)
               and object_class is not None and sum(d.get('class_id')==object_class for d in group)>=.5*len(group)]
    if objects:
        key,group = max(objects,key=lambda item:len(item[1]))
        prop,seen = tracked_bounds(group,frames,fps)
        if seen[:lead].all():
            middle = (prop[:lead,:2]+prop[:lead,2:])/2
            distances = [float(np.median(np.abs(middle-(p[:lead,:2]+p[:lead,2:])/2)[:,0])) for p in (a,b)]
            nearest = int(np.argmin(distances))
            companion = (a,b)[nearest]
            gap = np.maximum(prop[:,0]-companion[:,2],companion[:,0]-prop[:,2])
            gap_limit = .17 if context_name in {"horse","dog","bicycle","motorcycle"} else .07
            near = seen & (gap<=gap_limit) & (np.abs((prop[:,1]+prop[:,3]-companion[:,1]-companion[:,3])/2)<.20)
            if near[:lead].all() and distances[1-nearest]-distances[nearest]>=.05:
                contextual_span = union(primary,prop)
                context_wide = (contextual_span[:,2]-contextual_span[:,0]>.54) & (span>.85*portrait)
                left,right = (union(a,prop),b) if nearest==0 else (a,union(b,prop))
                options.insert(0,(left,right,visible & near & (wide | context_wide),key,nearest,context_name))

    beats = []
    for left,right,separated,context,context_panel,name in options:
        targets,apertures,limits,possible = isolate_paths(left,right,width,height,fps)
        separated[:lead] = False
        eligible = next(((lo,hi) for lo,hi in runs(separated & possible) if hi-lo>=hold),None)
        if eligible is None:
            continue
        begin,end = eligible
        ix = slice(begin,end)
        poses = [panel_poses(target[ix],aperture[ix],(low[ix],high[ix]),width,height,fps)
                 for target,aperture,(low,high) in zip(targets,apertures,limits)]
        shared_x = uniform_filter1d((primary[:begin,0]+primary[:begin,2])/2,max(1,round(.15*fps)|1))
        minimum = np.maximum(portrait/2,primary[:begin,2]-portrait/2)
        maximum = np.minimum(1-portrait/2,primary[:begin,0]+portrait/2)
        shared_x = np.where(minimum<=maximum,np.clip(shared_x,minimum,maximum),
                            np.clip(shared_x,portrait/2,1-portrait/2))
        shared = np.column_stack((shared_x,np.full(begin,.5),np.ones(begin)))
        beats.append(Divergence(first+int(begin),first+int(end)-1,shared,*poses,(left_key,right_key),
                                context,context_panel,name))
    return min(beats,key=lambda beat:beat.start,default=None)
