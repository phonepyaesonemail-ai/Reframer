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
    maximum = np.max(utility[:len(faces)],axis=0)
    utility.append(np.where(maximum<.10,.13,-.22))
    states.append(("blur_fit",))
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
    if interactive:
        count = max(2,round((end-start)*5.5/fps)+1)
        return np.unique(np.rint(np.linspace(start,end,count)).astype(int))
    step = 2 if end-start>10*fps and fps>15 else 1
    return np.unique(np.r_[np.arange(start,end+1,step),end])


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
        values = []
        for t in time:
            row = indexed[t]
            points = row.get("landmarks")
            if field in {"eye_x","eye_y"} and points:
                axis = 0 if field=="eye_x" else 1
                offset = row.get(field,row[fallback])
                values.append((points[0][axis]+points[1][axis])/2 if "visibility" not in row else offset)
            else:
                values.append(row.get(field,row[fallback]))
        return np.interp(frames,time,values)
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
               *, anchor=None, gaze=0., click=False, follow=True, x_hint=None, body=None):
    profile = STYLES[style]
    rate = ((len(frames)-1)*fps/max(1,frames[-1]-frames[0])) if len(frames)>1 else fps
    # Solve scale first so actual crop half-extents constrain both translation axes.
    z_bounds = np.tile([1.,profile.zoom],(len(frames),1))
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
        if lower<=upper and not click and soft is None:
            solved = np.full(len(frames),np.clip(np.median(desired),lower,upper))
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


def write_path(entry, frames, path, *, force_keys=False):
    entry.update(zip(("x","y","zoom"),map(float,path[0])))
    if not force_keys and np.max(np.ptp(path,axis=0))<.003:
        entry.update(interpolation="static")
        entry["keyframes"] = []
        return
    if not force_keys and len(frames)>2:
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
    entry.update(interpolation="linear",keyframes=[
        dict(t_norm=float((frame-entry["start"])/max(1,entry["end"]-entry["start"])),
             x=float(x),y=float(y),zoom=float(zoom)) for frame,(x,y,zoom) in zip(frames,path)])


def solve_entry(entry, shot, group, ratio, fps, style, correction=None, *, frames=None):
    start,end = entry["start"],entry["end"]
    if frames is None:
        frames = dense_frames(start,end,fps)
    key = entry.get("selected_track")
    geometry = subject_path(shot,key,group,frames)
    pair = entry.get("two_shot_tracks")
    body = None
    if pair:
        groups = candidate_groups(shot)
        pair_paths = [subject_path(shot,("faces",ident),groups[("faces",ident)],frames) for ident in pair]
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
    if eye is not None and key and key[0]=="faces" and not pair:
        # A downward pan can only lower the crop top as far as the source
        # bottom allows. Increase scale slightly when it restores eyeline
        # while the face still fits inside a safe horizontal window.
        fit = np.maximum(1.,ratio/np.maximum(.01,1.20*width))
        headroom_zoom = .60/np.maximum(.12,1-eye[:,1])
        extra = np.minimum.reduce([headroom_zoom,fit,np.full(len(frames),STYLES[style].zoom)])
        zoom = np.where((height>=.11)&(height<=.42),np.maximum(zoom,extra),zoom)
    if pair:
        # Use the smallest scale needed to place both eyelines. Their joint
        # face extent sets the upper bound for this shared crop.
        eye_level = float(np.median(eye[:,1]))
        needed = max(1.,.32/max(.01,eye_level),.68/max(.01,1-eye_level))
        zoom[:] = max(1.,min(needed,STYLES[style].zoom,.88*ratio/max(.01,width.max())))
    if shot.get("transition_in") in {"dissolve","fade"}:
        zoom[:] = 1.
    if correction.get("zoom") is not None:
        zoom[:] = np.clip(correction["zoom"],1.,STYLES[style].zoom)
    gaze = {"left":-1.,"center":0.,"right":1.}
    facing = [d for d in group if d.get("facing") in gaze and d.get("face_visible")]
    if facing:
        gaze_value = np.interp(frames,[d["frame"] for d in facing],[gaze[d["facing"]] for d in facing])
    else:
        gaze_value = gaze.get(entry.get("gaze_direction"),0.)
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
    path,_ = solve_path(frames,target,width,height,zoom,ratio,fps,style,
                        anchor=eye,gaze=gaze_value,follow=correction.get("follow_mode")!="static",
                        x_hint=correction.get("target_x"),body=body)
    if geometry is not None and key and key[0]=="faces":
        half = ratio/(2*path[:,2])
        low = np.maximum(half,target[:,0]+width/2-.92*half)
        high = np.minimum(1-half,target[:,0]-width/2+.92*half)
        if shoulders:
            span = right-left
            fits = span<=2*half
            low = np.where(fits,np.maximum(low,right-half),low)
            high = np.where(fits,np.minimum(high,left+half),high)
            # When a close-up is wider than the aperture, balance shoulder loss.
            if entry.get("shot_scale") in {"CU","ECU"}:
                mid = (left+right)/2
                low = np.where(fits,low,np.maximum(low,mid-.018*ratio))
                high = np.where(fits,high,np.minimum(high,mid+.018*ratio))
            else:
                low = np.where(fits,low,1.)
        if low.max()<=high.min() and not correction:
            path[:,0] = np.clip(np.median(path[:,0]),low.max(),high.min())
        elif (low<=high).all():
            bounded = camera_path(path[:,0],np.column_stack([low,high]),fps,STYLES[style].pan,
                                  STYLES[style].smooth,acceleration=STYLES[style].accel)
            if bounded is not None:
                path[:,0] = bounded
        # Check the physical face margin after velocity and acceleration limits.
        head = abs(target[:,0]-path[:,0])+width/2>.46*ratio/path[:,2]+.002
        if travel<.08 and eye is not None and not correction:
            path[:,1] = np.clip(np.median(eye[:,1]+.17/path[:,2]),.5/path[:,2],1-.5/path[:,2])
        vertical = abs(target[:,1]-path[:,1])+height/2>.46/path[:,2]+.002
        shoulder_clip = (path[:,0]<low-.003)|(path[:,0]>high+.003)
        if not correction and not pair and ((head|vertical).any() or np.mean(shoulder_clip)>.02):
            entry.update(mode="blur_fit",keyframes=[],interpolation="static",x=.5,y=.5,zoom=1.,
                framing_rationale="Keeping the face and shoulders within the portrait would require an abrupt camera move. Preserve the full frame.")
            return
    elif shoulders and key and key[0]=="objects" and group[0].get("class_id")==0:
        # Person detections also carry anatomical landmarks during face-detector gaps.
        half = ratio/(2*path[:,2])
        bad = (left<path[:,0]-half)|(right>path[:,0]+half)
        if np.mean(bad)>.02 and not correction:
            entry.update(mode="blur_fit",keyframes=[],interpolation="static",x=.5,y=.5,zoom=1.,
                         framing_rationale="The tracked person's shoulders extend beyond the available portrait crop.")
            return
    if key and key[0]=="objects" and group and group[0].get("class_id")!=0 and not correction:
        # Protect a person entering a prop or animal shot at the aperture edge.
        people = [(p["frame"],p["eye_x"],p["w"]*.18) for p in shot.get("pose",[])]
        # A distant runner may lack usable face landmarks yet have a reliable person track.
        people.extend((d["frame"],d["x"],d["w"]/2) for d in shot.get("objects",[])
                      if d.get("class_id")==0 and d["confidence"]>=.55)
        for f,center,radius in people:
            if not start<=f<=end:
                continue
            j = min(len(frames)-1,np.searchsorted(frames,f))
            half = ratio/(2*path[j,2])
            margin = max(.04*half,radius)
            if abs(abs(center-path[j,0])-half)<margin:
                entry.update(mode="blur_fit",keyframes=[],interpolation="static",x=.5,y=.5,zoom=1.,
                             framing_rationale="The portrait edge crosses a person beside the action. Keep both in the full composition.")
                return
    write_path(entry,frames,path)


def plan(tracks, style="cinema_balanced"):
    from .scene_graph import build_scene_graph
    from .editorial import assemble, ledger

    if "scene_graph" not in tracks:
        build_scene_graph(tracks)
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
        if mode=="crop" and not shot.get("grammar","").startswith("OTS_") and decision.get("shot_intent") not in {"title_or_text","action_focus"}:
            points = speaker_segments(shot,selected,groups,fps,ratio,tracks.get("vocal_intervals",[]),
                                      STYLES[style])
        points.append((last+1,None))
        for (start,key),(stop,_) in pairwise(points):
            state = key[0] if key else None
            pair = list(key[1:]) if state=="two_shot" else None
            if pair:
                key = ("faces",pair[0])
            elif state=="blur_fit":
                key = None
            chosen = [d for d in groups.get(key,[]) if start<=d["frame"]<stop]
            gaze = decision.get("gaze_direction","center") if key==selected else "center"
            layout = mode
            if state=="blur_fit" or (mode=="crop" and not chosen and not shot.get("saliency")):
                layout = "blur_fit"
            entry = dict(id=len(entries),shot_id=sid,start=start,end=stop-1,
                         source="ai",mode=layout,x=.5,y=.5,zoom=1.,interpolation="static",
                         real_cut=start==first,approved=False,needs_review=False,flag_reason=None,
                         direction=decision,selected_track=list(key) if key else None,
                         gaze_direction=gaze,has_wide_text=bool(shot.get("has_wide_text")))
            if pair:
                entry.update(two_shot_tracks=pair,framing_state="TWO_SHOT_MID")
            entry["narrative_beat"] = decision.get("narrative_beat") or (
                "An off-screen voice continues over this shot." if shot.get("has_voiceover") else
                "The shot shows a speaking turn." if chosen and shot.get("transcript") else
                "The shot holds on the visible subject." if chosen else "The shot establishes the scene.")
            entry["framing_rationale"] = (
                "Preserve the full composition and readable text." if layout=="blur_fit" and shot.get("has_wide_text") else
                "Preserve the full composition." if layout=="blur_fit" else
                "Keep both subjects in one frame through the exchange." if pair else
                decision.get("framing_rationale") or "Follow the selected subject with room for head and shoulders.")
            entry["risk_note"] = None
            if start!=first and layout=="crop" and not pair:
                entry["framing_rationale"] = (
                    "Cut to the active speaker near the turn and hold the new framing through the line.")
            if "active_rect" in shot:
                entry["active_rect"] = shot["active_rect"]
            for field in ("scene_id","transcript","audio_speakers","transition_in","transition_span"):
                if shot.get(field):
                    entry[field] = shot[field]
            if layout=="crop":
                solve_entry(entry,shot,chosen,ratio,fps,style)
            ledger(entry,shot,tracks["scene_graph"]["nodes"][sid])
            from .qc import apply_tags
            apply_tags(entry,[])
            entries.append(entry)
    return {**{key:value for key,value in tracks.items() if key!="shots"},
            "version":tracks.get("version",6),"style":style,
            "hard_cuts":[shot["start"] for shot in tracks["shots"]],"entries":assemble(entries,tracks,fps)}
