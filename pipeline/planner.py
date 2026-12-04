from fractions import Fraction
from itertools import pairwise

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from .subjects import candidate_groups, choose, rank


def camera_path(target, bounds, fps, velocity=.38):
    n = len(target)
    if n == 1:
        return np.clip(target, bounds[:,0], bounds[:,1])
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
    weights = np.concatenate([np.full(size,weight) for size,weight in zip(sizes,(1.,4.,28.,85.))])
    result = linprog(np.r_[np.zeros(n),weights],A_ub=constraints,b_ub=rhs,
                     bounds=[*map(tuple,bounds),*([(0,None)]*sum(sizes))],method="highs")
    return result.x[:n] if result.success else None


def track_geometry(group, frames, ratio):
    indexed = {d["frame"]:d for d in group}
    t = sorted(indexed)
    x = np.interp(frames,t,[indexed[i]["x"] for i in t])
    w = np.interp(frames,t,[indexed[i]["w"] for i in t])
    observed = np.full(len(frames), False)
    for index in t:
        observed |= abs(frames-index)<=max(3, len(frames)//50)
    left = np.maximum(0.,x-w/2)
    right = np.minimum(1.,x+w/2)
    return x,left,right,observed


def geometry_bounds(left,right,observed,ratio):
    n = len(left)
    half = ratio/2
    limit_min,limit_max = max(half,0.),min(1-half,1.)
    strict = np.column_stack([np.maximum(limit_min,right+ratio*.08-half),
                              np.minimum(limit_max,left-ratio*.08+half)])
    containment = np.column_stack([np.maximum(limit_min,right-half),
                                   np.minimum(limit_max,left+half)])
    feasible = strict[:,0]<=strict[:,1]
    bounds = np.where(feasible[:,None],strict,containment)
    impossible = (bounds[:,0]>bounds[:,1]) & observed
    bounds[~observed | impossible] = [limit_min,limit_max]
    return bounds,impossible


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


def visual_coverage(energy,center,ratio):
    bins = (np.arange(energy.shape[1])+.5)/energy.shape[1]
    return (energy*(abs(bins[None,:]-np.asarray(center)[:,None])<=ratio/2)).sum(axis=1)


def framing_inputs(shot, group, start,end,ratio,gaze):
    frames = np.arange(start,end+1)
    profiles = energy_profiles(shot,frames)
    n = len(frames)
    physical = np.tile([ratio/2,1-ratio/2],(n,1))
    options = np.linspace(ratio/2,1-ratio/2,65)
    bins = (np.arange(profiles.shape[1])+.5)/profiles.shape[1]
    windows = (abs(bins[:,None]-options[None,:])<=ratio/2).astype(float)
    weighted = profiles @ windows
    best_visual = weighted.max(axis=1)
    if group:
        target,left,right,observed = track_geometry(group,frames,ratio)
        bounds,impossible = geometry_bounds(left,right,observed,ratio)
        offset = {"left":-.075,"right":.075,"center":0.}[gaze]*ratio
        if not offset and n>=8 and abs(target[-1]-target[0])>.045:
            offset = .07*ratio*float(np.sign(target[-1]-target[0]))
        neutral = np.clip(target,bounds[:,0],bounds[:,1])
        biased = np.clip(target+offset,bounds[:,0],bounds[:,1])
        target = np.where(visual_coverage(profiles,biased,ratio)+.045>=
                          visual_coverage(profiles,neutral,ratio),biased,neutral)
    else:
        bounds,impossible,observed = physical,np.zeros(n,bool),np.zeros(n,bool)
        target = np.full(n,.5)
    allowed = (options[None,:]>=bounds[:,:1]) & (options[None,:]<=bounds[:,1:])
    score = weighted - .09*abs(options[None,:]-target[:,None])
    candidate = np.argmax(np.where(allowed,score,-10),axis=1)
    mass = visual_coverage(profiles,target,ratio)
    redirect = (allowed.any(axis=1) & (best_visual>.23)
                & ((mass<.48*best_visual) | (not group)))
    target = np.where(redirect,options[candidate],target)
    target = np.clip(target,bounds[:,0],bounds[:,1])
    return frames,profiles,target,bounds,impossible,observed,best_visual


def keyframe_path(entry, path):
    if len(path)<=1 or float(np.ptp(path))<1e-6:
        entry["x"] = float(path[0])
        entry["interpolation"] = "static"
        entry.pop("keyframes",None)
        return
    delta = np.diff(path)
    points = sorted({0,len(path)-1,*((np.flatnonzero(abs(np.diff(delta))>1e-8)+1).tolist())})
    entry["interpolation"] = "linear"
    entry["x"] = float(path[0])
    entry["keyframes"] = [dict(t_norm=i/(len(path)-1),x=float(path[i]),y=.5,zoom=1.)
                         for i in points]


def virtual_boundaries(shot, first_key, groups, fps, vocal_intervals):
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
                        and a>=shot["start"]+fps and b<=shot["end"]+1-fps
                        and (not cuts or (a+b)//2-cuts[-1][0]>=fps)]
            if eligible:
                cuts.append((min(eligible,key=lambda x:abs(x-d["frame"])),key))
                current,challenger = key,None
        last=sample
    return cuts


def plan(tracks):
    entries = []
    fps = float(Fraction(tracks["fps"]))
    ratio = tracks["crop_w"]/tracks["width"]
    for sid,shot in enumerate(tracks["shots"]):
        first,last = shot["start"],shot["end"]
        decision = shot.get("direction") or {}
        selected,group = choose(shot)
        mode = "blur_fit" if (shot.get("has_wide_text") or
                decision.get("confidence",0.)>=.58 and (decision.get("layout")=="blur_fit" or
                decision.get("shot_intent")=="title_or_text")) else "crop"
        groups = candidate_groups(shot)
        points = [(first,selected)]
        if mode=="crop" and decision.get("shot_intent","dialogue_speaker")=="dialogue_speaker":
            points.extend(virtual_boundaries(shot,selected,groups,fps,tracks.get("vocal_intervals",[])))
        points.append((last+1,None))
        for (start,key),(stop,_) in pairwise(points):
            chosen = [d for d in groups.get(key,[]) if start<=d["frame"]<stop]
            gaze = decision.get("gaze_direction","center") if key==selected else "center"
            frame,energy,target,bounds,impossible,observed,best=framing_inputs(
                shot,chosen,start,stop-1,ratio,gaze)
            layout = mode
            if mode=="crop" and not chosen and float(np.median(best))<.40:
                layout = "blur_fit"
            entry = dict(id=len(entries),shot_id=sid,start=start,end=stop-1,
                         source="ai",mode=layout,x=.5,y=.5,zoom=1.,interpolation="static",
                         real_cut=start==first,approved=False,needs_review=False,flag_reason=None,
                         direction=decision,selected_track=list(key) if key else None,
                         gaze_direction=gaze,has_wide_text=bool(shot.get("has_wide_text")))
            if layout=="crop":
                path = camera_path(target,bounds,fps)
                if path is None:
                    path = camera_path(target,bounds,fps,velocity=None)
                keyframe_path(entry,path if path is not None else target)
            entries.append(entry)
    return {**{key:value for key,value in tracks.items() if key!="shots"},
            "hard_cuts":[shot["start"] for shot in tracks["shots"]],"entries":entries}
