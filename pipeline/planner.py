from fractions import Fraction
from itertools import pairwise
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linprog, minimize
from scipy.signal import savgol_filter
from scipy.sparse.linalg import spsolve

from .subjects import candidate_groups, choose, rank
from .geometry import active_rect
from .split_framing import divergence, isolate_tracks
from .text_guard import confirmed_wide_text


@dataclass(frozen=True)
class Style:
    smooth: tuple
    pan: float
    zoom: float
    lead: float
    hold: float
    accel: float = .45


STYLES = {
    "cinema_balanced": Style((1.,2.4,9.,21.),.40,1.30,.22,1.05),
    "dynamic_action": Style((1.,.8,4.,9.),.70,1.38,.34,.85),
    "dialogue_tight": Style((1.,2.2,10.,24.),.36,1.36,.15,1.35),
    "documentary_steady": Style((1.,4.,15.,36.),.30,1.15,.10,1.5),
}


def camera_path(target, bounds, fps, velocity=.38, weights=(1.,4.,28.,85.),
                *, deadzone=0., acceleration=None, soft_bounds=None):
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
    allowance = np.r_[np.broadcast_to(deadzone,(n,)),np.zeros(sum(sizes)-n)]
    rhs = np.r_[offset+allowance,-offset+allowance]
    caps = [(matrices[1],velocity/fps)] if velocity is not None else []
    if acceleration is not None and n>2:
        caps.append((matrices[2],acceleration/fps**2))
    for derivative, limit in caps:
        cap = sparse.vstack([derivative,-derivative])
        constraints = sparse.vstack([constraints,sparse.hstack([
            cap,sparse.csr_matrix((cap.shape[0],sum(sizes)))])],format="csr")
        rhs = np.r_[rhs,np.full(cap.shape[0],limit)]
    weights = np.concatenate([np.full(size,weight) for size,weight in zip(sizes,weights)])
    if soft_bounds is not None:
        identity = sparse.eye(n)
        body = sparse.vstack([sparse.hstack([identity,-identity]),
                              sparse.hstack([-identity,-identity])],format="csr")
        constraints = sparse.vstack([
            sparse.hstack([constraints,sparse.csr_matrix((constraints.shape[0],n))]),
            sparse.hstack([body[:,:n],sparse.csr_matrix((2*n,sum(sizes))),body[:,n:]])])
        rhs = np.r_[rhs,soft_bounds[:,1],-soft_bounds[:,0]]
        weights = np.r_[weights,np.full(n,2.5)]
    result = linprog(np.r_[np.zeros(n),weights],A_ub=constraints,b_ub=rhs,
                     bounds=[*map(tuple,bounds),*([(0,None)]*len(weights))],method="highs")
    return np.clip(result.x[:n],bounds[:,0],bounds[:,1]) if result.success else None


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


def viterbi(utility, hold, costs):
    """Best piecewise-constant state sequence with a minimum duration for every segment."""
    count, states = utility.shape
    if count<2*hold:
        return [(0,int(np.argmax(utility.sum(axis=0))))]
    total = np.vstack([np.zeros(states),utility.cumsum(axis=0)])
    value = np.full_like(total,-np.inf)
    splits = np.zeros(total.shape,dtype=int)
    parent = np.full(total.shape,-1,dtype=int)
    best = np.zeros(states)
    origin = np.zeros(states,dtype=int)
    predecessor = np.full(states,-1,dtype=int)
    penalty = np.diag(np.full(states,np.inf))
    for end in range(hold,count+1):
        cut = end-hold
        if cut>=hold and np.isfinite(costs[cut]):
            options = value[cut,:,None]-penalty
            prior = options.argmax(axis=0)
            score = options.max(axis=0)-total[cut]-costs[cut]
            improves = score>best
            best[improves],origin[improves],predecessor[improves] = score[improves],cut,prior[improves]
        value[end] = total[end]+best
        splits[end],parent[end] = origin,predecessor
    state = int(value[count].argmax())
    segments = []
    while count:
        start = int(splits[count,state])
        segments.append((start,state))
        count,state = start,int(parent[count,state])
    return segments[::-1]


def speaker_segments(shot, first_key, groups, fps, ratio, voiced, style):
    from itertools import combinations

    faces = sorted((key for key in groups if key[0]=="faces"),
                   key=lambda key:rank(shot,key,groups[key]),reverse=True)[:4]
    first,last = shot["start"],shot["end"]
    if len(faces)<2 or shot.get("has_voiceover"):
        return [(first,first_key)]
    frames = np.arange(first,last+1)
    utility, geometry = [], []
    for key in faces:
        group = sorted(groups[key],key=lambda d:d["frame"])
        times = [d["frame"] for d in group]
        scores = np.interp(frames,times,[d["score"] for d in group],left=0,right=0)
        focus = np.interp(frames,times,[d.get("focus_weight",.35) for d in group],left=0,right=0)
        cast = group[0].get("cast_id")
        bound = np.zeros(len(frames))
        for span in shot.get("audio_speakers",[]):
            if cast and cast==span.get("cast_id"):
                bound[(frames>=span["start"])&(frames<span["end"])] = span.get("confidence",1.)
        score = 1.65*np.clip(scores-.45,-.30,.55)+.38*bound+.24*focus
        score += .08*bool(cast and cast==shot.get("scene_lead"))+.06*(key==first_key)
        utility.append(score)
        geometry.append(subject_path(shot,key,group,frames))
    states = list(faces)
    for a,b in combinations(range(len(faces)),2):
        xy,_,wa,_ = geometry[a]
        other,_,wb,_ = geometry[b]
        fits = abs(xy[:,0]-other[:,0])+(wa+wb)/2<=.85*ratio
        if fits.mean()>=.65:
            pair = (utility[a]+utility[b])*.5+np.where(np.maximum(utility[a],utility[b])>.30,.61,.20)
            utility.append(np.where(fits,pair,-1.))
            states.append(("two_shot",faces[a][1],faces[b][1]))
    hold = max(1,int(np.ceil(max(.85,style.hold*.8)*fps)))
    costs = np.full(len(frames),.46*fps)
    eligible = np.zeros(len(frames),dtype=bool)
    for a,b in voiced:
        eligible |= (frames>=a-.45*fps)&(frames<=b+.45*fps)
    # A visible face entering or leaving a quiet shot is not a speaker turn.
    # The optimizer may still choose a whole-shot two-shot composition.
    costs[~eligible] = np.inf
    for a,b in pairwise(voiced):
        if b[0]>a[1]:
            costs[(frames>=a[1])&(frames<b[0])] *= .46
    for cut in shot.get("clause_boundaries",[]):
        near = abs(frames-cut)<=.13*fps
        costs[near] = np.minimum(costs[near],.25*fps)
    if (transition:=shot.get("transition_span")):
        costs[(frames>=transition[0])&(frames<=transition[1])] = np.inf
    return [(first+offset,states[state]) for offset,state in
            viterbi(np.column_stack(utility),hold,costs)]


def dense_frames(start,end,fps,*,interactive=False):
    return np.arange(start,end+1)


def smooth_samples(values, rate, seconds=.24):
    window = min(len(values)//2*2-1, max(5,(round(rate*seconds)//2)*2+1))
    return savgol_filter(values,window,2,axis=0) if window>=5 else values.copy()


def smooth_pan(target,bounds,rate,velocity,*,reference=None,strength=1.):
    """Fit position, acceleration and jerk together with a soft speed ceiling."""
    n = len(target)
    lower,upper = bounds.T
    if n<3 or np.max(upper-lower)<1e-8:
        return np.clip(target,lower,upper)
    diff = sparse.diags((-np.ones(n-1),np.ones(n-1)),(0,1),shape=(n-1,n),format="csr")
    accel = diff[1:]-diff[:-1]
    jerk = accel[1:]-accel[:-1]
    fidelity = sparse.eye(n,format="csr")
    hessian = fidelity + strength*((.14*rate)**4*(accel.T@accel)+(.085*rate)**6*(jerk.T@jerk))
    # A fast or close subject gets headroom based on its measured motion.
    ref = target if reference is None else reference
    motion = np.diff(smooth_samples(ref,rate))*rate
    speed = np.abs(motion)
    cap = np.minimum(2.,np.maximum(velocity,1.35*smooth_samples(speed,rate)+.10))/rate
    direction = np.zeros(n-1)
    sustained = np.where(speed>.045,np.sign(motion),0)
    changes = np.r_[0,np.flatnonzero(np.diff(sustained))+1,n-1]
    for start,stop in pairwise(changes):
        if stop-start>=round(.24*rate) and abs(ref[stop]-ref[start])>=.025:
            direction[start:stop] = sustained[start]
    min_step = .026/rate
    unconstrained = spsolve(hessian.tocsc(),target)
    slope = diff@unconstrained
    if (np.all(unconstrained>=lower) and np.all(unconstrained<=upper)
            and np.all(np.abs(slope)<=cap)
            and np.all((direction==0)|(slope*direction>=min_step))):
        return unconstrained

    penalty = (.20*rate)**2
    glide_penalty = (2.0*rate)**2
    def objective(x):
        slope = diff@x
        excess = np.maximum(0,np.abs(slope)-cap)*np.sign(slope)
        braking = np.maximum(0,min_step-slope*direction)*np.abs(direction)
        gradient = hessian@x-target
        return (.5*x@(gradient-target)+.5*penalty*(excess@excess)+.5*glide_penalty*(braking@braking),
                gradient+diff.T@(penalty*excess-glide_penalty*braking*direction))

    result = minimize(objective,np.clip(unconstrained,lower,upper),jac=True,method="L-BFGS-B",
                      bounds=list(zip(lower,upper)),options={"maxiter":120,"ftol":1e-11})
    return np.clip(result.x,lower,upper)


def subject_path(shot, key, group, frames, fps=30.):
    observations = sorted({d["frame"]:d for d in group}.values(),key=lambda d:d["frame"])
    if not observations:
        return None
    time = [d["frame"] for d in observations]
    def sample(field):
        return np.interp(frames,time,[d[field] for d in observations])

    xy = np.column_stack([sample("x"),sample("y")])
    width,height = sample("w"),sample("h")
    offsets = []
    for axis,field in enumerate(("x","y")):
        values = []
        for d in observations:
            points = d.get("landmarks")
            eye = (points[0][axis]+points[1][axis])/2 if points else d.get("eye_"+field,d[field])
            values.append(eye-d[field])
        offsets.append(np.interp(frames,time,values))
    dense = shot.get("point_track") or {}
    support = [p for p in dense.get("samples",[]) if p["visibility"]>=.22]
    if dense.get("subject")==list(key or ()) and len(support)>=3:
        support = sorted(support,key=lambda p:p["frame"])
        times = [p["frame"] for p in support]
        covered = [d for d in observations if times[0]<=d["frame"]<=times[-1]]
        if covered:
            anchors = [d["frame"] for d in covered]
            confidence = np.interp(frames,times,[p["visibility"] for p in support],left=0,right=0)
            for axis,field in enumerate(("x","y")):
                values = [p[field] for p in support]
                bias = np.array([d[field] for d in covered])-np.interp(anchors,times,values)
                bias = smooth_samples(bias,min(fps,len(anchors)*fps/max(1,anchors[-1]-anchors[0])),.50)
                track = np.interp(frames,times,values)+np.interp(frames,anchors,bias)
                xy[:,axis] += .75*confidence*np.clip(track-xy[:,axis],-.12,.12)
    rate = (len(frames)-1)*fps/max(1,frames[-1]-frames[0]) if len(frames)>1 else fps
    xy = np.clip(smooth_samples(xy,rate),0,1)
    return xy,xy+smooth_samples(np.column_stack(offsets),rate),width,height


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
               *, anchor=None, gaze=0., click=False, follow=True, x_hint=None, body=None,max_zoom=None):
    profile = STYLES[style]
    rate = ((len(frames)-1)*fps/max(1,frames[-1]-frames[0])) if len(frames)>1 else fps
    # Solve scale first so actual crop half-extents constrain both translation axes.
    z_bounds = np.tile([1.,max_zoom or profile.zoom],(len(frames),1))
    zoom = camera_path(zoom_target,z_bounds,rate,.16,profile.smooth,acceleration=1.)
    half = np.column_stack([ratio/zoom,1/zoom])/2
    aim = target.copy()
    if follow and len(frames)>2:
        velocity = np.gradient(target[:,0],frames/fps)
        lead = profile.lead*np.clip(np.convolve(np.pad(velocity,(1,1),mode="edge"),
                                               [.25,.5,.25],mode="valid"),-.27,.27)
        aim[:,0] += lead + np.asarray(gaze)*ratio*np.where(height>=.28,.045,.12)
    if x_hint is not None:
        aim[:,0] = .72*aim[:,0]+.28*x_hint if follow else x_hint
    if anchor is not None:
        eye_band = np.select([height>=.28,height>=.11],[.36,.28],default=.26)
        eyeline = anchor[:,1]+(.5-eye_band)/zoom
        aim[:,1] = np.where(height>=.11,eyeline,
                            np.minimum(eyeline,np.maximum(target[:,1]+height*.9,anchor[:,1])))
    size = np.column_stack([width,height])
    path = np.column_stack([aim,zoom])
    for axis in range(2):
        h = half[:,axis]
        desired = np.clip(aim[:,axis],h,1-h)
        margin = .10 if axis==0 else .06
        extent = np.minimum(size[:,axis]/2,h*(1-margin*2))
        allowance = h*(1-margin*2)-extent
        lo = np.clip(target[:,axis]-allowance,h,1-h)
        hi = np.clip(target[:,axis]+allowance,h,1-h)
        bounds = np.column_stack([lo,hi])
        soft = np.column_stack([body[:,axis+2]-h,body[:,axis]+h]) if body is not None else None
        deadzone = .44*h if axis==0 and not click and x_hint is None else 0.
        cap = (profile.pan if axis==0 else .25)
        accel = profile.accel*ratio if axis==0 else profile.accel
        # Center the zero-cost region on the preferred position through a
        # small secondary L1 term via the initial static intersection.
        lower = max(lo.max(),float(np.max(desired-deadzone)))
        upper = min(hi.min(),float(np.min(desired+deadzone)))
        stationary = np.ptp(target[:,axis])<=.055 if axis==0 else np.ptp(target[:,axis])<=.035
        if lower<=upper and stationary:
            solved = np.full(len(frames),np.clip(np.median(desired),lower,upper))
        elif axis==0:
            solved = smooth_pan(desired,bounds,rate,cap,reference=target[:,axis])
        else:
            solved = camera_path(desired,bounds,rate,cap,profile.smooth,deadzone=deadzone,
                                 acceleration=accel,soft_bounds=soft)
        if solved is None:
            # Impossible detector jumps remain visible to QC while camera
            # acceleration and velocity stay bounded.
            solved = camera_path(desired,np.column_stack([h,1-h]),rate,cap,profile.smooth,
                                 deadzone=deadzone,acceleration=accel,soft_bounds=bounds)
        path[:,axis] = solved if solved is not None else np.clip(.5,h,1-h)
    return path,occupancy(target,width,height,path,ratio)


def write_path(entry, frames, path, *, force_keys=False, preserve_motion=False):
    entry.update(zip(("x","y","zoom"),map(float,path[0])))
    if not force_keys and np.max(np.ptp(path,axis=0))<.003:
        entry.update(interpolation="static")
        entry["keyframes"] = []
        return
    if not force_keys and not preserve_motion and len(frames)>2:
        ends = {0,len(frames)-1}
        intervals = [(0,len(frames)-1)]
        while intervals:
            left,right = intervals.pop()
            t = (frames[left+1:right]-frames[left])/(frames[right]-frames[left])
            if not len(t):
                continue
            line = path[left]+t[:,None]*(path[right]-path[left])
            error = np.max(abs(path[left+1:right]-line)/[.0025,.0025,.008],axis=1)
            if error.max()>1.:
                pivot = left+1+int(error.argmax())
                ends.add(pivot)
                intervals.extend([(left,pivot),(pivot,right)])
        keys = sorted(ends)
        frames,path = frames[keys],path[keys]
    start,end = entry.get("start",frames[0]),entry.get("end",frames[-1])
    entry.update(interpolation="linear",keyframes=[
        dict(t_norm=float((frame-start)/max(1,end-start)),
             x=float(x),y=float(y),zoom=float(zoom)) for frame,(x,y,zoom) in zip(frames,path)])


def solve_entry(entry, shot, group, ratio, fps, style, correction=None, *, frames=None):
    start,end = entry["start"],entry["end"]
    if frames is None:
        frames = dense_frames(start,end,fps)
    key = entry.get("selected_track")
    geometry = subject_path(shot,key,group,frames,fps)
    pair = entry.get("two_shot_tracks")
    body = None
    if pair:
        groups = candidate_groups(shot)
        pair_paths = [subject_path(shot,("faces",ident),groups[("faces",ident)],frames,fps) for ident in pair]
        minimum = np.min([xy-np.column_stack([w,h])/2 for xy,_,w,h in pair_paths],axis=0)
        maximum = np.max([xy+np.column_stack([w,h])/2 for xy,_,w,h in pair_paths],axis=0)
        width,height = (maximum-minimum).T
        geometry = (minimum+maximum)/2,np.mean([p[1] for p in pair_paths],axis=0),width,height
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
        if not any("eye_y" in d or d.get("landmarks") for d in group):
            eye = target if key and key[0]=="faces" else None
        safe = [d for d in group if d.get("body_safe_box")]
        if safe and not pair:
            body = np.column_stack([np.interp(frames,[d["frame"] for d in safe],
                                             [d["body_safe_box"][i] for d in safe]) for i in range(4)])
        if pair:
            entry["shot_scale"] = "MS"
        elif key and key[0]=="faces":
            h = np.median(height)
            entry["shot_scale"] = "ECU" if h>=.44 else "CU" if h>=.28 else "MS" if h>=.11 else "WS"
    sharp = float(np.median([d.get("focus_weight",.35) for d in group])) if group else 0.
    zoom = np.where((height<.30)&(height>=.045)&(sharp>=.29),
                    np.clip(1.10+(.30-height)*1.25,1.10,STYLES[style].zoom),1.)
    if pair or entry.get("shot_scale") in {"ECU","CU","MS"}:
        zoom[:] = 1.
    if shot.get("transition_in") in {"dissolve","fade"}:
        zoom[:] = 1.
    gaze = {"left":-1.,"center":0.,"right":1.}
    facing = [d for d in group if d.get("facing") in gaze and d.get("face_visible")]
    if facing:
        gaze_value = np.interp(frames,[d["frame"] for d in facing],[gaze[d["facing"]] for d in facing])
    else:
        gaze_value = gaze.get(entry.get("gaze_direction"),0.)
    if "gaze_direction" in correction:
        gaze_value = gaze[correction["gaze_direction"]]
        if correction.get("center"):
            eye = None
    travel = np.ptp(target[:,0])
    action = shot.get("grammar")=="WIDE_ACTION" or travel>=.08
    shoulders = sorted((d for d in group if d.get("shoulders")),key=lambda d:d["frame"])
    if shoulders:
        left,right = np.array([sorted(p[0] for p in d["shoulders"]) for d in shoulders]).T
        times = [d["frame"] for d in shoulders]
        left,right = (np.interp(frames,times,v) for v in (left,right))
        span = right-left
        if np.any(span*zoom>.88*ratio):
            zoom[:] = 1.
        body = np.column_stack([left,target[:,1]-height/2,right,target[:,1]+height/2])
    if action:
        zoom[:] = 1.
    elif geometry is not None and travel<.08 and not correction:
        zoom[:] = np.median(zoom)
    if correction.get("zoom") is not None:
        zoom[:] = np.clip(correction["zoom"],1.,correction.get("max_zoom") or STYLES[style].zoom)
    path,_ = solve_path(frames,target,width,height,zoom,ratio,fps,style,
                        anchor=eye,gaze=gaze_value,follow=correction.get("follow_mode")!="static",
                        x_hint=correction.get("target_x"),body=body,max_zoom=correction.get("max_zoom"))
    if geometry is not None and key and key[0]=="faces":
        half = ratio/(2*path[:,2])
        margin = np.minimum(width/2+.003,half)
        low = np.clip(target[:,0]+margin-half,half,1-half)
        high = np.clip(target[:,0]-margin+half,half,1-half)
        if shoulders and not pair and not correction:
            midpoint = (left+right)/2
            loss = np.maximum(0,(right-left)/2-half)
            # Balance any unavoidable shoulder loss within the face-safe window.
            aim = np.clip(midpoint,low,high)
            if travel<.055:
                low = np.maximum(low,np.minimum(aim,np.clip(right-half-loss,half,1-half)))
                high = np.minimum(high,np.maximum(aim,np.clip(left+half+loss,half,1-half)))
            path[:,0] = np.clip(.65*path[:,0]+.35*smooth_samples(aim,fps),low,high)
        if low.max()<=high.min() and travel<=.065 and not correction:
            path[:,0] = np.clip(np.median(path[:,0]),low.max(),high.min())
        elif (low<=high).all():
            path[:,0] = smooth_pan(path[:,0],np.column_stack([low,high]),fps,
                                   STYLES[style].pan,reference=target[:,0])
    if correction.get("follow_mode")=="static":
        path[:] = path[len(path)//2]
    write_path(entry,frames,path,preserve_motion=True)


def full_width_reason(shot, ratio):
    if confirmed_wide_text(shot):
        return "Preserve the full width of the recognized title text."
    direction = shot.get("direction") or {}
    if (direction.get("shot_intent") not in {"group_wide", "establishing_wide"}
            or direction.get("confidence", 0) < .65 or shot.get("grammar", "").startswith("OTS_")):
        return None
    # Require simultaneous, sustained evidence of individually small subjects
    # spread beyond the portrait aperture. A lone traveler cannot qualify.
    faces = [group for key, group in candidate_groups(shot).items() if key[0] == "faces"]
    first, last = shot["start"], shot["end"]
    frames = np.linspace(first, last, 9)
    wide = 0
    for frame in frames:
        visible = [min(group,key=lambda d:abs(d["frame"]-frame)) for group in faces]
        visible = [d for d in visible if abs(d["frame"]-frame)<=max(3,(last-first)*.10)
                   and .035<=d["h"]<.17]
        if len(visible)>=2 and np.ptp([d["x"] for d in visible])>max(.46,1.4*ratio):
            wide += 1
    if wide >= 6:
        return "Preserve the widely separated subjects in the establishing composition."
    return None


def blocking_beats(shot,groups,selected,ratio,fps):
    """Allow a new composition when staging changes without a speaker turn."""
    direction = shot.get("direction") or {}
    if (shot.get("grammar")!="TWO_SHOT_FACING" or direction.get("shot_intent")!="silent_reaction"
            or shot.get("transcript")):
        return None
    first,last = shot["start"],shot["end"]
    hold = round(.8*fps)
    if last-first+1<hold*2:
        return None
    faces = sorted((k for k in groups if k[0]=="faces"),key=lambda k:len(groups[k]),reverse=True)[:2]
    if len(faces)!=2:
        return None
    a,b = (groups[k] for k in faces)
    frames = np.arange(first,last+1)
    if max(a[0]["frame"],b[0]["frame"])<=first+round(.2*fps):
        left,_,lw,_ = subject_path(shot,faces[0],a,frames,fps)
        right,_,rw,_ = subject_path(shot,faces[1],b,frames,fps)
        span = abs(left[:,0]-right[:,0])+(lw+rw)/2
        # Leave room outside the faces for shoulders. Only consolidate after
        # both actors fit for a complete beat and stay together to the cut.
        if np.median(span[:hold])>ratio*.90 and (span[-hold:]<=ratio*.79).all():
            wide = np.flatnonzero(span>ratio*.79)
            start = max(hold,1+int(wide[-1])) if len(wide) else hold
            if start<=len(frames)-hold:
                return [(first,selected),(first+start,("two_shot",faces[0][1],faces[1][1]))]
        return None
    people = [g for k,g in groups.items() if k[0]=="objects" and g[0].get("class_id")==0
              and g[0]["frame"]<=first+4 and len(g)>=8]
    animals = [g for k,g in groups.items() if k[0]=="objects" and g[0].get("class_id") in {17,18,19}
               and g[0]["frame"]<=first+4 and len(g)>=8]
    if direction.get("narrative_object","").casefold()!="horse" or len(people)<2 or not animals:
        return None
    people.sort(key=len,reverse=True)
    group = [*people[:2],max(animals,key=len)]
    probes = np.linspace(first,first+hold-1,7)
    wide = 0
    for f in probes:
        samples = [min(g,key=lambda d:abs(d["frame"]-f)) for g in group]
        if (max(abs(d["frame"]-f) for d in samples)<=4 and max(d["h"] for d in samples[:2])<.40 and
                max(d["x"]+d["w"]/2 for d in samples)-min(d["x"]-d["w"]/2 for d in samples)>1.20*ratio):
            wide += 1
    if wide>=6:
        cut = min(max(first+hold,min(g[0]["frame"] for g in (a,b))),first+round(1.2*fps))
        return [(first,("context_wide",)),(cut,selected)]
    return None


def write_isolated_panels(entry,tracks,frames,paths,*,context=None,context_panel=None):
    def subject_ref(key):
        return dict(kind=key[0],track_id=key[1])

    evidence = dict(zip(("top_track","bottom_track"),map(subject_ref,tracks)))
    if context:
        evidence.update(context=subject_ref(context),context_panel=context_panel)
    entry.update(mode="split_stack",split_kind="same_shot",panel_isolation=evidence)
    for field,path in zip(("top_box","bottom_box"),paths):
        entry[field] = {}
        write_path(entry[field],frames,path,force_keys=bool(np.any(np.ptp(path,axis=0)>1e-8)))


def preserve_facing_pair(shot,pair,voiced):
    intent = (shot.get("direction") or {}).get("shot_intent")
    if intent in {"silent_reaction","group_wide","establishing_wide"} or shot.get("has_voiceover"):
        return True
    speaking_cast = any(span.get("cast_id") in pair["cast_ids"] for span in shot.get("audio_speakers",[]))
    sound_in_shot = any(start<=shot["end"] and stop>shot["start"] for start,stop in voiced)
    return not (speaking_cast or pair["visible_speech"] and (sound_in_shot or shot.get("transcript")))


def plan(tracks, style="cinema_balanced"):
    from .scene_graph import build_scene_graph, facing_pair
    from .editorial import assemble, ledger
    from .qc import apply_tags

    if "scene_graph" not in tracks:
        build_scene_graph(tracks)
    entries = []
    fps = float(Fraction(tracks["fps"]))
    voiced = tracks.get("vocal_intervals",[])
    for sid,shot in enumerate(tracks["shots"]):
        node = tracks["scene_graph"]["nodes"][sid]
        _,_,width,height = active_rect(tracks,shot)
        ratio = height*9/16/width
        first,last = shot["start"],shot["end"]
        decision = shot.get("direction") or {}
        selected,_ = choose(shot)
        has_wide_text = confirmed_wide_text(shot)
        fit_reason = full_width_reason(shot, ratio)
        mode = "blur_fit" if fit_reason else "crop"
        groups = candidate_groups(shot)
        points = [(first,selected)]
        blocking = None
        beat = divergence(shot,groups,width,height,fps) if not has_wide_text else None
        standoff = None if beat or has_wide_text else (
            node.get("facing_pair") or facing_pair(shot,node,min(1.,ratio),fps))
        if standoff and not preserve_facing_pair(shot,standoff,voiced):
            standoff = None
        if beat:
            points = [(first,beat.tracks[0]),(beat.start,beat.tracks[0])]
            if beat.end<last:
                remaining = {k:[d for d in g if d["frame"]>beat.end] for k,g in groups.items()}
                tail = max((k for k,g in remaining.items() if len(g)>=2),
                           key=lambda k:rank(shot,k,remaining[k]),default=None)
                points.append((beat.end+1,beat.context if remaining.get(beat.context) else tail))
        elif standoff:
            points = [(first,None)]
        elif mode=="crop" and not shot.get("grammar","").startswith("OTS_") and decision.get("shot_intent") not in {"title_or_text","action_focus"}:
            blocking = blocking_beats(shot,groups,selected,ratio,fps)
            points = blocking or speaker_segments(shot,selected,groups,fps,ratio,voiced,STYLES[style])
        points.append((last+1,None))
        for (start,key),(stop,_) in pairwise(points):
            state = key[0] if key else None
            pair = list(key[1:]) if state=="two_shot" else None
            context = state=="context_wide"
            if context:
                key=None
            if pair:
                key = ("faces",pair[0])
            chosen = [d for d in groups.get(key,[]) if start<=d["frame"]<stop]
            gaze = decision.get("gaze_direction","center") if key==selected else "center"
            layout = "blur_fit" if context else mode
            entry = dict(id=len(entries),shot_id=sid,start=start,end=stop-1,
                         source="ai",mode=layout,x=.5,y=.5,zoom=1.,interpolation="static",
                         real_cut=start==first,approved=False,needs_review=False,flag_reason=None,
                         direction=decision,selected_track=list(key) if key else None,
                         gaze_direction=gaze,has_wide_text=has_wide_text)
            if pair:
                entry.update(two_shot_tracks=pair,framing_state="TWO_SHOT_MID")
            entry["narrative_beat"] = decision.get("narrative_beat") or (
                "An off-screen voice continues over this shot." if shot.get("has_voiceover") else
                "The shot shows a speaking turn." if chosen and shot.get("transcript") else
                "The shot holds on the visible subject." if chosen else "The shot establishes the scene.")
            entry["framing_rationale"] = (
                "Hold the brief establishing view so both people and the horse share the frame." if context else
                fit_reason if layout=="blur_fit" else
                "Keep both subjects in one frame through the exchange." if pair else
                decision.get("framing_rationale") or "Follow the selected subject with room for head and shoulders.")
            entry["risk_note"] = None
            if blocking and start!=first and not pair:
                entry["framing_rationale"] = "Cut from the establishing view to the readable reaction."
                entry["editorial_cut_reason"] = "The establishing view gives way to the nearer reaction."
                entry["framing_state"] = "CONTEXT_TO_REACTION"
            elif blocking and start!=first:
                entry["editorial_cut_reason"] = "Both actors now fit in one portrait as their blocking converges."
            elif start!=first and layout=="crop" and not pair:
                entry["framing_rationale"] = (
                    "Cut to the active speaker near the turn and hold the new framing through the line.")
            if (shot.get("grammar")=="WIDE_ACTION" and decision.get("narrative_object","").casefold()=="horse"
                    and chosen and chosen[0].get("class_id")==0):
                entry["framing_rationale"] = "Follow the moving people while the horse holds its position."
            if "active_rect" in shot:
                entry["active_rect"] = shot["active_rect"]
            for field in ("scene_id","transcript","audio_speakers","transition_in","transition_span"):
                if shot.get(field):
                    entry[field] = shot[field]
            if standoff:
                frames = np.arange(start,stop)
                paths = (isolate_tracks(groups,standoff["tracks"],frames,width,height,fps)
                         if standoff["expression_scale"] else None)
                span = standoff["center_span"]
                aperture = standoff["portrait_width"]
                rationale = (f"Preserve both facing actors with their centers {span:.2f} of the frame width apart. "
                             f"A single 9:16 crop spans {aperture:.4f} of the frame and would exclude one actor.")
                entry.update(mode="blur_fit",framing_state="FACING_STANDOFF",
                             facing_pair=standoff,narrative_beat="Both actors hold the face-off together.")
                if paths is not None:
                    write_isolated_panels(entry,standoff["tracks"],frames,paths)
                    rationale += " Isolate the left actor in Top A and the right actor in Bottom B to keep both expressions visible."
                elif standoff["expression_scale"]:
                    rationale += " Retain the full width because tracked isolation is unreliable over the complete shot."
                else:
                    rationale += " Retain their body language, eyelines, and the distance between them in one frame."
                entry["framing_rationale"] = rationale
            elif beat and start==first:
                entry.update(mode="crop",framing_state="DIVERGENCE_SHARED",
                             narrative_beat="Both subjects share a portrait frame before separating.",
                             framing_rationale="Hold both tracked subjects in a full-bleed 1.00x portrait while their paths share the frame, then lead into the separation.")
                write_path(entry,np.arange(start,stop),beat.shared,preserve_motion=True)
            elif beat and start==beat.start:
                side = ("top","bottom")[beat.context_panel] if beat.context else None
                write_isolated_panels(entry,beat.tracks,np.arange(start,stop),(beat.top,beat.bottom),
                                      context=beat.context,context_panel=side)
                entry.update(framing_state="DIVERGENCE_SPLIT",
                             narrative_beat="The two subjects separate, with each path visible.",
                             framing_rationale="Keep each diverging subject in its own panel with room for the full body.",
                             editorial_cut_reason=f"Sustained divergence permits two isolated panels at source frame {start}.")
                if beat.context:
                    entry["framing_rationale"] += f" Keep the {beat.context_name} with the {side} subject."
            elif beat:
                entry.update(mode="crop",framing_state="DIVERGENCE_RELEASE",
                             narrative_beat=f"The {beat.context_name} remains after the subjects separate." if key==beat.context and key else
                             "The separated two-subject beat ends.",
                             framing_rationale="Return to a single full-bleed crop when both subjects are no longer supported as a separated pair.",
                             editorial_cut_reason=f"End the split at source frame {start} as the two-subject beat ends.")
                solve_entry(entry,shot,chosen,ratio,fps,style,{"zoom":1.})
            elif layout=="crop":
                solve_entry(entry,shot,chosen,ratio,fps,style)
            ledger(entry,shot,node)
            apply_tags(entry,[])
            entries.append(entry)
    return {**{key:value for key,value in tracks.items() if key!="shots"},
            "version":tracks.get("version",6),"style":style,
            "hard_cuts":[shot["start"] for shot in tracks["shots"]],"entries":assemble(entries,tracks,fps)}
