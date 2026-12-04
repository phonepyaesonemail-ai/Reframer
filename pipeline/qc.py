from collections import Counter
from fractions import Fraction

import numpy as np

from .geometry import pose
from .planner import camera_path, framing_inputs, keyframe_path, track_geometry, visual_coverage
from .subjects import candidate_groups

PENALTIES = {"EDGE_CLIP":25,"EMPTY_RISK":22,"WIDE_SMALL_SUBJECT":16,"FAST_PAN":18,
             "MICRO_CUT":20,"LOW_CONF":15,"UNAUTHORIZED_SPLIT":30}


def repair_empty(path,energy,best,bounds,ratio,fps):
    tightened = bounds.copy()
    target = path.copy()
    for i in np.flatnonzero(best>.25):
        candidates = np.r_[np.linspace(*bounds[i],81),path[i]]
        candidates = np.unique(np.clip(candidates,*bounds[i]))
        bins = (np.arange(energy.shape[1])+.5)/energy.shape[1]
        masses = energy[i] @ (abs(bins[:,None]-candidates[None,:])<=ratio/2)
        good = masses>=.45*best[i]
        if not good.any():
            return None
        choices = np.flatnonzero(good)
        pick = choices[np.argmin(abs(candidates[choices]-path[i]))]
        start = end = pick
        while start and good[start-1]:
            start -= 1
        while end+1<len(good) and good[end+1]:
            end += 1
        tightened[i] = candidates[[start,end]]
        target[i] = candidates[pick]
    solved = camera_path(target,tightened,fps,velocity=.38)
    if solved is None or np.any((visual_coverage(energy,solved,ratio)<.42*best)&(best>.25)):
        return None
    return solved


def audit(plan,tracks):
    fps = float(Fraction(plan["fps"]))
    ratio = plan["crop_w"]/plan["width"]
    corrections = Counter()
    entries = plan["entries"]
    index = 0
    while index<len(entries):
        entry = entries[index]
        size = entry["end"]-entry["start"]+1
        if size<fps and entry.get("source")!="manual_ui":
            previous = entries[index-1] if index else None
            after = entries[index+1] if index+1<len(entries) else None
            if not entry.get("real_cut") and previous and previous["shot_id"]==entry["shot_id"]:
                previous["end"] = entry["end"]
            elif after and not after.get("real_cut") and after["shot_id"]==entry["shot_id"]:
                after["start"],after["real_cut"] = entry["start"],entry.get("real_cut")
            else:
                index+=1
                continue
            corrections["MICRO_CUT"]+=1
            entries.pop(index)
            continue
        index+=1
    breakdown = Counter()
    for entry in entries:
        shot = tracks["shots"][entry["shot_id"]]
        flags = []
        if entry["mode"]=="split_stack" and entry.get("source")!="manual_ui":
            entry["mode"] = "crop"
            entry.pop("top_box",None)
            entry.pop("bottom_box",None)
            flags.append("UNAUTHORIZED_SPLIT")
            corrections["UNAUTHORIZED_SPLIT"]+=1
        if entry.get("source")=="manual_ui":
            continue
        key = tuple(entry.get("selected_track") or ())
        group = [d for d in candidate_groups(shot).get(key,[]) if entry["start"]<=d["frame"]<=entry["end"]]
        frames,energy,target,bounds,impossible,observed,best = framing_inputs(
            shot,group,entry["start"],entry["end"],ratio,entry.get("gaze_direction","center"))
        if entry["mode"]=="crop":
            path = np.array([pose(entry,int(f))[0] for f in frames])
            path = np.clip(path,ratio/2,1-ratio/2)
            face = key[:1]==("faces",) and bool(group)
            edge_bounds = bounds.copy()
            if face:
                _,left,right,present = track_geometry(group,frames,ratio)
                edge_bounds[:] = [ratio/2,1-ratio/2]
                edge_bounds[present,0] = np.maximum(ratio/2,right[present]-.47*ratio)
                edge_bounds[present,1] = np.minimum(1-ratio/2,left[present]+.47*ratio)

            def face_clipped(center):
                if not face:
                    return False
                return bool(np.any(present & ((center-ratio*.47>=left+1e-5) |
                                              (center+ratio*.47<=right-1e-5))))

            outside = face_clipped(path)
            too_fast = bool(np.any(abs(np.diff(path))*fps>.48))
            if outside or too_fast:
                limits = edge_bounds if face else bounds
                solved = camera_path(target,limits,fps,velocity=.29) if np.all(limits[:,0]<=limits[:,1]) else None
                if solved is not None:
                    keyframe_path(entry,solved)
                    path = solved
                    if outside and not face_clipped(path):
                        corrections["EDGE_CLIP"]+=1
                    if too_fast:
                        corrections["FAST_PAN"]+=1
                    too_fast = False
            if too_fast:
                flags.append("FAST_PAN")
            mass = visual_coverage(energy,path,ratio)
            coverage = np.divide(mass,best,out=np.ones_like(best),where=best>.1)
            if np.any((coverage<.42)&(best>.25)):
                limits = edge_bounds if face else bounds
                repaired = (repair_empty(path,energy,best,limits,ratio,fps)
                            if np.all(limits[:,0]<=limits[:,1]) else None)
                if repaired is None:
                    flags.append("EMPTY_RISK")
                    entry["mode"] = "blur_fit"
                    entry.pop("keyframes",None)
                else:
                    keyframe_path(entry,repaired)
                    path = repaired
                    coverage = np.divide(visual_coverage(energy,repaired,ratio),best,
                                         out=np.ones_like(best),where=best>.1)
                    corrections["EMPTY_RISK"]+=1
            if entry["mode"]=="crop" and face_clipped(path):
                flags.append("EDGE_CLIP")
            entry["coverage_score"] = round(float(np.median(coverage)),3)
        else:
            entry["coverage_score"] = 1.0
        direction = entry.get("direction") or {}
        protected = bool(entry.get("has_wide_text") or direction.get("shot_intent")=="title_or_text")
        small = not group or float(np.median([d["h"] for d in group]))<.04
        if not protected and small and np.median(best)<.49:
            flags.append("WIDE_SMALL_SUBJECT")
        weak = not group or (len(group)<2 or float(np.median([d["confidence"] for d in group]))<.4)
        if not protected and weak and (direction.get("confidence",0)<.65 or
                direction.get("selected_track_id") is None and entry["mode"]=="crop"):
            flags.append("LOW_CONF")
        entry.update(qc_score=max(0,100-sum(PENALTIES[flag] for flag in flags)),
                     qc_flags=flags,needs_review=bool(flags),flag_reason=flags[0] if flags else None)
        breakdown.update(flags)
    for i,entry in enumerate(entries):
        entry["id"] = i
    return dict(breakdown={key:breakdown[key] for key in PENALTIES},corrections=dict(corrections),
                flagged_shots=len({e["shot_id"] for e in entries if e.get("needs_review")}),
                flagged_entries=sum(bool(e.get("needs_review")) for e in entries),
                entries=[{k:e.get(k) for k in ("id","shot_id","start","end","mode","qc_score",
                                               "qc_flags","needs_review","flag_reason","coverage_score")}
                         for e in entries])
