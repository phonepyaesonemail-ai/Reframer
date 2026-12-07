from collections import Counter
from fractions import Fraction

import numpy as np

from .geometry import active_rect, pose
from .planner import energy_profiles, occupancy, solve_entry, subject_path
from .subjects import candidate_groups

PENALTIES = {"EDGE_CLIP":25,"EMPTY_RISK":22,"WIDE_SMALL_SUBJECT":16,"FAST_PAN":18,
             "MICRO_CUT":20,"LOW_CONF":15,"BLUR_FIT":0,"SPLIT_STACK":0,"MANUAL_FLAG":0}
CRITIQUE_FLAGS = {"EDGE_CLIP","EMPTY_RISK","WIDE_SMALL_SUBJECT","LOW_CONF"}


def apply_tags(entry, flags):
    flags = [flag for flag in flags if flag not in {"BLUR_FIT","SPLIT_STACK","MANUAL_FLAG"}]
    if entry["mode"]=="blur_fit":
        flags.append("BLUR_FIT")
    if entry["mode"]=="split_stack":
        if entry.get("source")!="manual_ui":
            raise ValueError("Split-stack must be created in Studio")
        flags.append("SPLIT_STACK")
    if entry.get("manual_flag"):
        flags.append("MANUAL_FLAG")
    review = bool(entry.get("manual_flag") or (flags and not entry.get("approved")))
    entry.update(qc_flags=flags, needs_review=review, flag_reason=flags[0] if review else None,
                 qc_score=max(0,100-sum(PENALTIES.get(flag,0) for flag in flags)))


def timeline_report(plan):
    flags = Counter(flag for e in plan["entries"] for flag in e.get("qc_flags",[]))
    reviewed = [e for e in plan["entries"] if e.get("needs_review")]
    crop = [e for e in plan["entries"] if e["mode"]=="crop" and "empty_space_ratio" in e]
    duration = sum(e["end"]-e["start"]+1 for e in crop)
    def weighted(key):
        return round(sum(e[key]*(e["end"]-e["start"]+1) for e in crop)/duration,4) if duration else None
    return dict(breakdown={flag:flags[flag] for flag in PENALTIES},
                flagged_shots=len({e["shot_id"] for e in reviewed}),flagged_entries=len(reviewed),
                crop_subject_coverage=weighted("subject_coverage_ratio"),
                crop_empty_space=weighted("empty_space_ratio"),
                entries=[{k:e.get(k) for k in ("id","shot_id","start","end","mode","qc_score",
                          "qc_flags","needs_review","flag_reason","subject_coverage_ratio",
                          "empty_space_ratio")} for e in plan["entries"]])


def measure(entry, shot, plan, *, repair=False):
    fps = float(Fraction(plan["fps"]))
    _,_,width,height = active_rect(plan,entry)
    ratio = height*9/16/width
    frames = np.arange(entry["start"],entry["end"]+1)
    key = tuple(entry.get("selected_track") or ())
    group = [d for d in candidate_groups(shot).get(key,[]) if frames[0]<=d["frame"]<=frames[-1]]
    subject = subject_path(shot,key,group,frames)
    flags = []
    direction = entry.get("direction") or {}
    protected = entry.get("has_wide_text") or direction.get("shot_intent")=="title_or_text"
    for name in ("subject_coverage_ratio","empty_space_ratio","coverage_score"):
        entry.pop(name,None)
    if entry["mode"]=="crop":
        path = np.array([pose(entry,int(f)) for f in frames])
        energy = energy_profiles(shot,frames)
        bins = (np.arange(energy.shape[1])+.5)/energy.shape[1]
        if subject is not None:
            xy, eye, width,height = subject
            coverage, empty = occupancy(xy,width,height,path,ratio)
            # Tighten the bounds on native frames when a rapid trajectory left
            # insufficient foreground between two dense planning samples.
            if repair and np.any(coverage<.45):
                solve_entry(entry,shot,group,ratio,fps,plan["style"],frames=frames)
                path = np.array([pose(entry,int(f)) for f in frames])
                coverage,empty = occupancy(xy,width,height,path,ratio)
            entry.update(subject_coverage_ratio=round(float(coverage.mean()),4),
                         empty_space_ratio=round(float(empty.mean()),4))
            if np.any(coverage<.45):
                flags.append("EMPTY_RISK")
            if key[0]=="faces":
                crop_width = ratio/path[:,2]
                center = np.clip(path[:,0],crop_width/2,1-crop_width/2)
                if np.any((abs(xy[:,0]-center)+np.minimum(width*.36,crop_width*.45))>
                          crop_width*.50+.003):
                    flags.append("EDGE_CLIP")
        else:
            options = np.linspace(ratio/2,1-ratio/2,41)
            best = (energy @ (abs(bins[:,None]-options[None,:])<=ratio/2)).max(axis=1)
            crop_width = ratio/path[:,2]
            x = np.clip(path[:,0],crop_width/2,1-crop_width/2)
            mass = (energy*(abs(bins[None,:]-x[:,None])<=crop_width[:,None]/2)).sum(axis=1)
            if np.any((best>.40)&(mass<.5*best)):
                flags.append("EMPTY_RISK")
        if np.any(np.abs(np.diff(path[:,0]))*fps>.76):
            flags.append("FAST_PAN")
    if not protected and (not group or np.median([d["h"] for d in group])<.055):
        flags.append("WIDE_SMALL_SUBJECT")
    if not protected and (not group or np.median([d["confidence"] for d in group])<.40):
        flags.append("LOW_CONF")
    if not entry.get("real_cut") and len(frames)<.80*fps:
        flags.append("MICRO_CUT")
    apply_tags(entry,flags)


def audit(plan, tracks, *, repair=True):
    for entry in plan["entries"]:
        if entry.get("source")=="manual_ui" or entry.get("approved"):
            apply_tags(entry,entry.get("qc_flags",[]))
        else:
            measure(entry,tracks["shots"][entry["shot_id"]],plan,repair=repair)
    return timeline_report(plan)
