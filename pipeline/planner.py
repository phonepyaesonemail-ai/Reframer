from fractions import Fraction
from itertools import pairwise
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from .subjects import candidate_groups, choose, rank
from .geometry import active_rect


@dataclass(frozen=True)
class Style:
    smooth: tuple
    pan: float
    zoom: float
    lead: float
    hold: float


STYLES = {
    "cinema_balanced": Style((1.,2.4,9.,21.),.40,1.30,.22,1.05),
    "dynamic_action": Style((1.,.8,4.,9.),.70,1.38,.34,.85),
    "dialogue_tight": Style((1.,2.2,10.,24.),.36,1.36,.15,1.35),
    "documentary_steady": Style((1.,4.,15.,36.),.30,1.15,.10,1.5),
}


def camera_path(target, bounds, fps, velocity=.38, weights=(1.,4.,28.,85.)):
    n = len(target)
    if n == 1:
        return np.clip(target, bounds[:,0], bounds[:,1])
    if np.ptp(target)<1e-8:
        low,high = np.max(bounds[:,0]),np.min(bounds[:,1])
        if low<=target[0]<=high:
            return target.copy()
    matrices = [sparse.eye(n, format="csr")]
    for _ in range(min(3,n-1)):
        prior = matrices[-1]
        matrices.append(prior[1:]-prior[:-1])
    sizes = [d.shape[0] for d in matrices]
    op = sparse.vstack(matrices, format="csr")
    slack = sparse.eye(sum(sizes),format="csr")
    offset = np.r_[target, np.zeros(sum(sizes)-n)]
    constraints = sparse.vstack([sparse.hstack([op,-slack]),
                                 sparse.hstack([-op,-slack])],format="csr")
    rhs = np.r_[offset,-offset]
    if velocity is not None:
        derivative = matrices[1]
        cap = sparse.vstack([derivative,-derivative])
        constraints = sparse.vstack([constraints,sparse.hstack([
            cap,sparse.csr_matrix((cap.shape[0],sum(sizes)))])],format="csr")
        rhs = np.r_[rhs,np.full(cap.shape[0],velocity/fps)]
    weights = np.concatenate([np.full(size,weight) for size,weight in zip(sizes,weights)])
    result = linprog(np.r_[np.zeros(n),weights],A_ub=constraints,b_ub=rhs,
                     bounds=[*map(tuple,bounds),*([(0,None)]*sum(sizes))],method="highs")
    return result.x[:n] if result.success else None


def energy_profiles(shot,frames):
    visual = shot.get("saliency", [])
    if not visual:
        return np.zeros((len(frames),80))
    first,stop = shot["proxy_samples"]
    span = max(1,stop-first-1)
    anchor = np.array([shot["start"]+(shot["end"]-shot["start"])*d["sample"]/span
                       for d in visual])
    values = np.array([d["energy"] for d in visual])
    return np.column_stack([np.interp(frames,anchor,values[:,i]) for i in range(values.shape[1])])


def virtual_boundaries(shot, first_key, groups, fps, vocal_intervals, style):
    if not first_key or first_key[0]!="faces":
        return []
    leaders = {}
    for key,group in groups.items():
        if key[0]!="faces" or rank(shot,key,group)<.28:
            continue
        for d in group:
            if d["score"] >= .57 and (d["sample"] not in leaders or
                                       leaders[d["sample"]][0]["score"]<d["score"]):
                leaders[d["sample"]] = (d,key)
    gaps = [(a[1],b[0]) for a,b in pairwise(vocal_intervals) if b[0]-a[1]>=.16*fps]
    current, challenger, since, last = first_key, None, 0, -2
    cuts = []
    for sample,(d,key) in sorted(leaders.items()):
        if key==current:
            challenger = None
        elif key!=challenger or sample!=last+1:
            challenger,since = key,sample
        elif sample-since>=20:
            eligible = [(a+b)//2 for a,b in gaps if abs((a+b)//2-d["frame"])<=.38*fps
                        and a>=shot["start"]+style.hold*fps and b<=shot["end"]+1-style.hold*fps
                        and (not cuts or (a+b)//2-cuts[-1][0]>=style.hold*fps)]
            if eligible:
                cuts.append((min(eligible,key=lambda x:abs(x-d["frame"])),key))
                current,challenger = key,None
        last=sample
    return cuts


def dense_frames(start,end,fps):
    count = max(2,round((end-start)*5.5/fps)+1)
    return np.unique(np.rint(np.linspace(start,end,count)).astype(int))


def subject_path(shot, key, group, frames):
    indexed = {d["frame"]:d for d in group}
    original = sorted(indexed)
    if not original:
        return None
    dense = shot.get("point_track") or {}
    if dense.get("subject")==list(key or ()):
        # Prefer detector boxes near observations, and use the tracked grid to
        # bridge detector dropouts and provide sub-sample motion.
        for point in dense["samples"]:
            frame = point["frame"]
            if frame in indexed:
                continue
            prior = min(original,key=lambda t:abs(t-frame))
            ref = indexed[prior]
            if point["visibility"]>=.22 or abs(prior-frame)<=max(12,len(frames)//2):
                indexed[frame] = {**ref,**point,"eye_x":point["x"]+
                    ref.get("eye_x",ref["x"])-ref["x"],"eye_y":point["y"]+
                    ref.get("eye_y",ref["y"])-ref["y"]}
    time = sorted(indexed)
    def values(field, fallback):
        return np.interp(frames,time,[indexed[t].get(field,indexed[t][fallback]) for t in time])
    xy = np.column_stack([values("x","x"),values("y","y")])
    eyes = np.column_stack([values("eye_x","x"),values("eye_y","y")])
    width,height = values("w","w"),values("h","h")
    return xy,eyes,width,height


def occupancy(xy,width,height,path,ratio):
    zoom = path[:,2]
    crop = np.column_stack([ratio/zoom,1/zoom])
    center = np.clip(path[:,:2],crop/2,1-crop/2)
    size = np.column_stack([width,height])
    lo,hi = np.maximum(0,xy-size/2),np.minimum(1,xy+size/2)
    overlap = np.maximum(0,np.minimum(hi,center+crop/2)-np.maximum(lo,center-crop/2))
    area = np.prod(overlap,axis=1)
    return (area/np.maximum(np.prod(hi-lo,axis=1),1e-8),
            1-area/np.prod(crop,axis=1))


def solve_path(frames, target, width, height, zoom_target, ratio, fps, style,
               *, anchor=None, gaze=0., click=False, follow=True, x_hint=None):
    profile = STYLES[style]
    rate = ((len(frames)-1)*fps/max(1,frames[-1]-frames[0])) if len(frames)>1 else fps
    # Solve scale first so actual crop half-extents constrain both translation axes.
    z_bounds = np.tile([1.,profile.zoom],(len(frames),1))
    zoom = camera_path(zoom_target,z_bounds,rate,.16,profile.smooth)
    half = np.column_stack([ratio/zoom,1/zoom])/2
    aim = target.copy()
    if follow and len(frames)>2:
        velocity = np.gradient(target[:,0],frames/fps)
        lead = profile.lead*np.clip(np.convolve(np.pad(velocity,(1,1),mode="edge"),
                                               [.25,.5,.25],mode="valid"),-.27,.27)
        aim[:,0] += lead + np.asarray(gaze)*ratio*.09
    if x_hint is not None:
        aim[:,0] = .72*aim[:,0]+.28*x_hint if follow else x_hint
    if anchor is not None:
        aim[:,1] = anchor[:,1]+.13/zoom
    size = np.column_stack([width,height])
    path = np.column_stack([aim,zoom])
    for margin in (.08,.35):
        for axis in range(2):
            h = half[:,axis]
            extent = np.minimum(size[:,axis]/2,h*(1-margin))
            center = target[:,axis]
            desired = np.clip(aim[:,axis],h,1-h)
            # Permit a static hold inside the deadzone, while retaining a hard
            # interval around the detected foreground throughout the shot.
            slack = np.maximum(h*(1-margin)-extent,h*.12)
            lo = np.clip(center-slack,h,1-h)
            hi = np.clip(center+slack,h,1-h)
            bounds = np.column_stack([lo,hi])
            if not click and x_hint is None and np.max(lo)<=np.min(hi):
                neutral = np.clip(np.median(desired),np.max(lo),np.min(hi))
                if np.all(abs(center-neutral)<=h*.30):
                    desired[:] = neutral
            cap = profile.pan if axis==0 else .25
            solved = camera_path(desired,bounds,rate,cap,profile.smooth)
            if solved is None:
                solved = camera_path(desired,bounds,rate,None,profile.smooth)
            path[:,axis] = solved if solved is not None else np.clip(desired,lo,hi)
        coverage, empty = occupancy(target,width,height,path,ratio)
        if np.all(coverage>=.58):
            break
    return path, (coverage,empty)


def write_path(entry, frames, path, *, force_keys=False):
    entry.update(zip(("x","y","zoom"),map(float,path[0])))
    if not force_keys and np.max(np.ptp(path,axis=0))<1e-6:
        entry.update(interpolation="static")
        entry.pop("keyframes",None)
        return
    entry.update(interpolation="linear",keyframes=[
        dict(t_norm=float((frame-entry["start"])/max(1,entry["end"]-entry["start"])),
             x=float(x),y=float(y),zoom=float(zoom)) for frame,(x,y,zoom) in zip(frames,path)])


def solve_entry(entry, shot, group, ratio, fps, style, correction=None, *, frames=None):
    start,end = entry["start"],entry["end"]
    if frames is None:
        frames = dense_frames(start,end,fps)
    key = entry.get("selected_track")
    geometry = subject_path(shot,key,group,frames)
    correction = correction or {}
    if geometry is None:
        signals = energy_profiles(shot,frames)
        positions = np.linspace(ratio/2,1-ratio/2,65)
        bins = (np.arange(signals.shape[1])+.5)/signals.shape[1]
        mass = signals @ (abs(bins[:,None]-positions[None,:])<=ratio/2)
        locations = np.where(mass.max(axis=1)>.30,positions[np.argmax(mass,axis=1)],.5)
        target = np.column_stack([locations,np.full(len(frames),.5)])
        first,stop = shot["proxy_samples"]
        motion = [d for d in shot.get("saliency",[]) if d.get("foreground",{}).get("strength",0)>9
                  and d["camera_inliers"]>.55]
        if len(motion)>=2:
            time = [shot["start"]+(shot["end"]-shot["start"])*d["sample"]/max(1,stop-first-1)
                    for d in motion]
            for axis,field in enumerate(("x","y")):
                feature = np.interp(frames,time,[d["foreground"][field] for d in motion])
                target[:,axis] = np.where((frames>=time[0])&(frames<=time[-1]),feature,target[:,axis])
        eye = None
        width = height = np.full(len(frames),.035)
    else:
        target,eye,width,height = geometry
        if not any("eye_y" in d for d in group):
            eye = target if key and key[0]=="faces" else None
    sharp = float(np.median([d.get("focus_weight",.35) for d in group])) if group else 0.
    zoom = np.where((height<.30)&(height>=.045)&(sharp>=.29),
                    np.clip(1.10+(.30-height)*1.25,1.10,STYLES[style].zoom),1.)
    if correction.get("zoom") is not None:
        zoom[:] = np.clip(correction["zoom"],1.,STYLES[style].zoom)
    gaze = {"left":-1.,"center":0.,"right":1.}
    facing = [d for d in group if d.get("facing") in gaze and d.get("face_visible")]
    if facing:
        gaze_value = np.interp(frames,[d["frame"] for d in facing],[gaze[d["facing"]] for d in facing])
    else:
        gaze_value = gaze.get(entry.get("gaze_direction"),0.)
    path,_ = solve_path(frames,target,width,height,zoom,ratio,fps,style,
                        anchor=eye,gaze=gaze_value,follow=correction.get("follow_mode")!="static",
                        x_hint=correction.get("target_x"))
    write_path(entry,frames,path)


def plan(tracks, style="cinema_balanced"):
    entries = []
    fps = float(Fraction(tracks["fps"]))
    for sid,shot in enumerate(tracks["shots"]):
        _,_,width,height = active_rect(tracks,shot)
        ratio = height*9/16/width
        first,last = shot["start"],shot["end"]
        decision = shot.get("direction") or {}
        selected,group = choose(shot)
        mode = "blur_fit" if (shot.get("has_wide_text") or
                decision.get("confidence",0.)>=.58 and (decision.get("layout")=="blur_fit" or
                decision.get("shot_intent")=="title_or_text")) else "crop"
        groups = candidate_groups(shot)
        points = [(first,selected)]
        if mode=="crop" and decision.get("shot_intent","dialogue_speaker")=="dialogue_speaker":
            points.extend(virtual_boundaries(shot,selected,groups,fps,tracks.get("vocal_intervals",[]),
                                             STYLES[style]))
        points.append((last+1,None))
        for (start,key),(stop,_) in pairwise(points):
            chosen = [d for d in groups.get(key,[]) if start<=d["frame"]<stop]
            gaze = decision.get("gaze_direction","center") if key==selected else "center"
            layout = mode
            if mode=="crop" and not chosen and not shot.get("saliency"):
                layout = "blur_fit"
            entry = dict(id=len(entries),shot_id=sid,start=start,end=stop-1,
                         source="ai",mode=layout,x=.5,y=.5,zoom=1.,interpolation="static",
                         real_cut=start==first,approved=False,needs_review=False,flag_reason=None,
                         direction=decision,selected_track=list(key) if key else None,
                         gaze_direction=gaze,has_wide_text=bool(shot.get("has_wide_text")))
            if "active_rect" in shot:
                entry["active_rect"] = shot["active_rect"]
            for field in ("scene_id","transcript","audio_speakers"):
                if shot.get(field):
                    entry[field] = shot[field]
            if layout=="crop":
                solve_entry(entry,shot,chosen,ratio,fps,style)
            entries.append(entry)
    return {**{key:value for key,value in tracks.items() if key!="shots"},
            "version":tracks.get("version",6),"style":style,
            "hard_cuts":[shot["start"] for shot in tracks["shots"]],"entries":entries}
