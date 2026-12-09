from collections import Counter
from fractions import Fraction

import numpy as np

from .geometry import active_rect, pose
from .planner import energy_profiles, occupancy, subject_path
from .subjects import candidate_groups
from .text_guard import confirmed_wide_text

PENALTIES = {"OTS_TARGET_REPAIRED":0,"EDGE_CLIP":25,"EMPTY_RISK":22,"WIDE_SMALL_SUBJECT":16,"FAST_PAN":18,
             "MICRO_CUT":20,"LOW_CONF":15,"HEADROOM_BAD":20,"TEXT_CLIP":20,"WIDE_TWO_SHOT":18,
             "REVERSE_SHOT_MERGE":0,"BLUR_FIT":0,"SPLIT_STACK":0,"MANUAL_FLAG":0}
CRITIQUE_FLAGS = {"EDGE_CLIP","EMPTY_RISK","HEADROOM_BAD","TEXT_CLIP","WIDE_TWO_SHOT"}
RISK_NOTES = {
    "OTS_TARGET_REPAIRED":"The saved track followed the foreground back. Check the corrected front-facing portrait or compare the paired angles.",
    "REVERSE_SHOT_MERGE":"Review both moving panels. Approve the dual-panel edit or unmerge to restore the sequential cuts.",
    "SPLIT_STACK":"Check that the two panels show distinct subjects and approve the split.",
    "BLUR_FIT":"Check the full-width composition and approve the blurred background.",
    "WIDE_TWO_SHOT":"The speakers are too far apart for a single crop. Review the split-stack suggestion.",
    "EDGE_CLIP":"The crop may cut into the subject’s face or shoulders.",
    "HEADROOM_BAD":"The subject’s eyes sit unusually high or low in the crop.",
    "TEXT_CLIP":"The crop cuts through on-screen text.",
    "EMPTY_RISK":"The crop may leave the important subject or action out of frame.",
    "WIDE_SMALL_SUBJECT":"The detected subject is small in the source image.",
    "LOW_CONF":"There is limited evidence for the chosen subject.",
    "FAST_PAN":"The camera moves quickly enough to distract from the subject.",
    "MICRO_CUT":"The virtual shot is shorter than the minimum hold.",
    "MANUAL_FLAG":"An editor marked this shot for review.",
}


def validate_split_stack(entry,plan):
    """Validate the displayed source rectangles and the subjects each panel targets."""
    if entry["mode"]!="split_stack":
        return
    from .geometry import box_rect, panel_camera

    nodes = plan.get("scene_graph",{}).get("nodes",[])
    cross = entry.get("split_kind")=="cross_shot"
    if cross:
        panels = [entry["top_panel"],entry["bottom_panel"]]
        if not any(edge["shots"]==sorted(p["shot_id"] for p in panels)
                   for edge in plan.get("scene_graph",{}).get("edges",[])):
            raise ValueError("The two source shots are not a reverse-angle pair")
    else:
        panels = [{**entry,"box":entry[k],"keyframes":[]} for k in ("top_box","bottom_box")]
    boxes = []
    targets = []
    for panel in panels:
        sid = panel["shot_id"]
        node = nodes[sid] if 0<=sid<len(nodes) else {}
        subjects = node.get("subjects",[])
        fronts = [s for s in subjects if s["front"] and not s["is_ots_occluder"]]
        backs = [s for s in subjects if s["back"] or s["is_ots_occluder"]]
        guarded = cross or not entry.get("ots_override")
        if guarded and node and not cross and node["front_count"]<2 and backs:
            raise ValueError("This angle has fewer than two front-facing subjects. Use a reverse-angle pair.")
        if node and cross and not fronts:
            raise ValueError("A reverse-angle panel must show a front-facing subject")
        _,_,w,h = active_rect(plan,panel)
        camera = panel_camera(panel)
        for f in range(panel["start"],panel["end"]+1) if panel.get("keyframes") else [panel["start"]]:
            x,y,zoom = pose(camera,f)
            if guarded and backs and min(abs(s["x"]-x) for s in backs)<min((abs(s["x"]-x) for s in fronts),default=.12):
                raise ValueError("This panel targets a foreground back. Choose the front-facing subject.")
        boxes.append(box_rect(w,h,9/8,*pose(camera,panel["start"])))
        if fronts:
            nearest = min(fronts,key=lambda s:abs(s["x"]-panel["box"]["x"]))
            targets.append((nearest["kind"],nearest["id"]))
    if not cross:
        (x,y,w,h),(u,v,a,b) = boxes
        common = max(0,min(x+w,u+a)-max(x,u))*max(0,min(y+h,v+b)-max(y,v))
        if common/(w*h+a*b-common)>=.15 or (len(targets)==2 and targets[0]==targets[1]):
            raise ValueError("The panels overlap or target the same person. Choose two distinct subjects.")


def apply_tags(entry, flags):
    flags = [flag for flag in flags if flag not in {"BLUR_FIT","SPLIT_STACK","REVERSE_SHOT_MERGE","MANUAL_FLAG"}]
    if entry["mode"]=="blur_fit":
        flags.append("BLUR_FIT")
    if entry["mode"]=="split_stack":
        if entry.get("source")!="manual_ui" and entry.get("split_kind")!="cross_shot":
            raise ValueError("Split-stack must be created in Studio")
        flags.append("SPLIT_STACK")
        if entry.get("split_kind")=="cross_shot":
            flags.append("REVERSE_SHOT_MERGE")
    if entry.get("manual_flag"):
        flags.append("MANUAL_FLAG")
    concern = ("REVERSE_SHOT_MERGE" if "REVERSE_SHOT_MERGE" in flags else None) or next((flag for flag in flags if flag in RISK_NOTES),None)
    review = bool(entry.get("manual_flag") or (concern and not entry.get("approved")))
    if ledger := entry.get("editorial_decision"):
        entry["editorial_decision"] = {**ledger,"review_prompt":RISK_NOTES.get(concern) if review else None}
        if entry.get("source")=="manual_ui" and entry.get("framing_rationale"):
            entry["editorial_decision"]["framing_rationale"] = entry["framing_rationale"]
    entry.update(qc_flags=flags, needs_review=review, flag_reason=concern if review else None,
                 risk_note=RISK_NOTES.get(concern),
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
                          "empty_space_ratio","risk_note")} for e in plan["entries"]])


def wide_suggestion(shot,entry):
    from .subjects import rank

    if entry.get("two_shot_tracks") or entry["start"]!=shot["start"] or entry["end"]!=shot["end"]:
        return None
    groups = candidate_groups(shot)
    faces = sorted((key for key in groups if key[0]=="faces"),key=lambda k:rank(shot,k,groups[k]),
                   reverse=True)
    if len(faces)<2:
        return None
    a,b = (groups[k] for k in faces[:2])
    def box(group):
        return {k:float(np.clip(np.median([d[k] for d in group]),0,1)) for k in ("x","y")}|{"zoom":1.}
    left,right = box(a),box(b)
    if abs(left["x"]-right["x"])<=.45:
        return None
    rates = [np.percentile([d["score"] for d in group],80) for group in (a,b)]
    if min(rates)<.52 and min(rank(shot,key,groups[key]) for key in faces[:2])<.65:
        return None
    return dict(top_box=left,bottom_box=right)


def measure(entry, shot, plan, *, repair=False):
    fps = float(Fraction(plan["fps"]))
    _,_,width,height = active_rect(plan,entry)
    ratio = height*9/16/width
    frames = np.arange(entry["start"],entry["end"]+1)
    key = tuple(entry.get("selected_track") or ())
    group = [d for d in candidate_groups(shot).get(key,[]) if frames[0]<=d["frame"]<=frames[-1]]
    subject = subject_path(shot,key,group,frames)
    flags = []
    suggestion = wide_suggestion(shot,entry)
    entry.pop("suggested_split_stack",None)
    if suggestion:
        flags.append("WIDE_TWO_SHOT")
        entry["suggested_split_stack"] = suggestion
    protected = confirmed_wide_text(shot)
    for name in ("subject_coverage_ratio","empty_space_ratio","coverage_score","clip_rate",
                 "shoulder_clip_rate","eyeline_in_band"):
        entry.pop(name,None)
    if entry["mode"]=="crop":
        path = np.array([pose(entry,int(f)) for f in frames])
        energy = energy_profiles(shot,frames)
        bins = (np.arange(energy.shape[1])+.5)/energy.shape[1]
        if subject is not None:
            xy, eye, width,height = subject
            coverage, empty = occupancy(xy,width,height,path,ratio)
            entry.update(subject_coverage_ratio=round(float(coverage.mean()),4),
                         empty_space_ratio=round(float(empty.mean()),4))
            if np.any(coverage<.45):
                flags.append("EMPTY_RISK")
            if key[0]=="faces":
                crop_width = ratio/path[:,2]
                center = np.clip(path[:,0],crop_width/2,1-crop_width/2)
                half_h = .5/path[:,2]
                top = np.clip(path[:,1],half_h,1-half_h)-half_h
                eye_line = (eye[:,1]-top)*path[:,2]
                if entry.get("shot_scale") in {"ECU","CU","MS"} and (
                        np.mean((eye_line<.14)|(eye_line>.58))>.25):
                    flags.append("HEADROOM_BAD")
                entry["eyeline_in_band"] = float(np.mean((eye_line>=.25)&(eye_line<=.40)))
                body = [d for d in group if d.get("shoulders") and d.get("face_visible")]
                body_clip = []
                for d in body:
                    i = d["frame"]-frames[0]
                    l,r = sorted(p[0] for p in d["shoulders"])
                    boundary = center[i]-crop_width[i]/2
                    left_loss,right_loss = max(0,boundary-l),max(0,r-boundary-crop_width[i])
                    oversized = entry.get("shot_scale") in {"ECU","CU","MS"} and r-l>ratio
                    body_clip.append(abs(left_loss-right_loss)>.04*crop_width[i] if oversized else
                                     max(left_loss,right_loss)>.005)
                face_clip = ((abs(xy[:,0]-center)+width/2>crop_width/2+.002) |
                             (xy[:,1]-height/2<top-.002) | (xy[:,1]+height/2>top+2*half_h+.002))
                entry["clip_rate"] = float(np.mean(face_clip))
                entry["shoulder_clip_rate"] = float(np.mean(body_clip)) if body_clip else 0.
                if (np.mean((abs(xy[:,0]-center)+width*.43)>crop_width*.50+.003)>.08 or
                        (body_clip and entry.get("shot_scale") in {"MS","WS"} and np.mean(body_clip)>.35)):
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
        for region in shot.get("text_regions",[]):
            if (region.get("frame") is None or region.get("role")=="other"
                    or not region.get("text") or (region.get("recognition_confidence") or 0)<.80):
                continue
            index = region["frame"]-frames[0]
            if not 0<=index<len(frames):
                continue
            x,y,zoom = path[index]
            half = ratio/(2*zoom)
            low = float(np.clip(x,half,1-half))-half
            high = low+2*half
            a,b = region["x"],region["x"]+region["w"]
            if (max(low,a)<min(high,b) and (low>a+.017 or high<b-.017)):
                flags.append("TEXT_CLIP")
                break
    clean = (group and np.median([d["confidence"] for d in group])>=.55 and
             entry.get("subject_coverage_ratio",0)>=.88 and not flags)
    if entry["mode"]=="crop" and not clean and not protected and (not group or np.median([d["h"] for d in group])<.05):
        flags.append("WIDE_SMALL_SUBJECT")
    if entry["mode"]=="crop" and not protected and (not group or np.median([d["confidence"] for d in group])<.40):
        flags.append("LOW_CONF")
    if not entry.get("real_cut") and len(frames)<.85*fps:
        flags.append("MICRO_CUT")
    apply_tags(entry,flags)


def audit(plan, tracks, *, repair=True):
    for entry in plan["entries"]:
        shot = tracks["shots"][entry["shot_id"]]
        if entry["mode"]=="split_stack":
            validate_split_stack(entry,plan)
        if entry.get("source")=="manual_ui" or entry.get("approved") or entry.get("split_kind")=="cross_shot":
            entry.setdefault("narrative_beat",(shot.get("direction") or {}).get("narrative_beat") or
                             "The shot continues the scene.")
            entry.setdefault("framing_rationale","Preserve the framing selected in Studio.")
            apply_tags(entry,entry.get("qc_flags",[]))
        else:
            measure(entry,shot,plan)
    return timeline_report(plan)
