"""Shot-local foreground evidence and scene-local reverse-angle relationships."""
from collections import defaultdict
from fractions import Fraction
from itertools import pairwise
from statistics import median

import numpy as np

from .text_guard import confirmed_wide_text


def is_ots_occluder(track, subjects):
    others = [s for s in subjects if s is not track and s["front"]]
    sharp = max((s["sharp"] for s in others), default=0.)
    cues = {
        "foreground": track["depth_rank"] == 1,
        "defocus": track["sharp"] < .28 or track["sharp"] < .68 * sharp,
        "back": track["back"],
        "edge": track["edge"],
    }
    blocked = not track["front"] and (sum(cues.values()) >= 3 or
              (cues["back"] and cues["foreground"] and sharp >= .5))
    return blocked, cues


def summarize(shot):
    groups = defaultdict(list)
    for kind in ("faces", "objects"):
        for d in shot.get(kind, []):
            groups[kind, d["id"]].append(d)
    subjects = []
    for (kind, ident), rows in groups.items():
        def mid(key, default=0.):
            return float(median([d[key] for d in rows if key in d] or [default]))
        x, y, w, h = (mid(k) for k in ("x", "y", "w", "h"))
        pose = [d for d in rows if "face_visible" in d]
        back = bool(pose and sum(not d["face_visible"] or d.get("face_confidence",1)<.25
                                 for d in pose) > .7*len(pose))
        front = (not back and mid("confidence") >= .45 and (kind=="faces" or
                 (pose and sum(d["face_visible"] for d in pose) >= .5*len(pose))))
        subjects.append(dict(kind=kind, id=ident, x=x, y=y, h=h, w=w, samples=len(rows),
            sharp=mid("sharpness_score",.35), depth=mid("depth_foreground_score"),
            back=back, front=bool(front), cast_id=rows[0].get("cast_id"),
            edge=w*h>.08 and (x-w/2<=.06 or x+w/2>=.94 or y+h/2>=.94),
            travel=max(d["x"] for d in rows)-min(d["x"] for d in rows),
            speech=kind=="faces" and np.percentile([d["score"] for d in rows],75)>=.62))
    depths = sorted({s["depth"] for s in subjects}, reverse=True)
    for s in subjects:
        s["depth_rank"] = depths.index(s["depth"])+1
        s["speech"] = bool(s["speech"])
        s["is_ots_occluder"], s["cues"] = is_ots_occluder(s, subjects)
        for d in groups[s["kind"],s["id"]]:
            d.update(is_ots_occluder=s["is_ots_occluder"],depth_rank=s["depth_rank"])
    # A face detector and the enclosing person box describe the same actor.
    fronts = sorted((s for s in subjects if s["front"] and s["samples"]>=2),
                    key=lambda s:(s["kind"]=="faces",s["samples"]*s["sharp"]),reverse=True)
    distinct = []
    for s in fronts:
        if not any(abs(s["x"]-f["x"]) < max(.045, .5*max(f["w"],s["w"])) for f in distinct):
            distinct.append(s)
    primary = distinct[0] if distinct else None
    backs = [s for s in subjects if s["is_ots_occluder"]]
    if confirmed_wide_text(shot):
        grammar = "TITLE_OR_TEXT"
    elif primary and backs:
        back = max(backs,key=lambda s:s["samples"]*s["w"]*s["h"])
        grammar = "OTS_LEFT_TO_RIGHT" if back["x"]<primary["x"] else "OTS_RIGHT_TO_LEFT"
    elif len(distinct)>=2:
        grammar = "TWO_SHOT_FACING"
    elif primary and primary["travel"]<.08 and primary["h"]>=.10:
        grammar = "SINGLE_PORTRAIT"
    elif any(s["travel"]>=.08 and s["samples"]>=2 for s in subjects):
        grammar = "WIDE_ACTION"
    else:
        grammar = "ESTABLISHING_WIDE"
    return dict(shot_id=shot["shot_id"],start=shot["start"],end=shot["end"],grammar=grammar,subjects=subjects,primary=primary,
                front_count=len(distinct))


def build_scene_graph(tracks):
    shots = tracks["shots"]
    nodes, edges = [], []
    for i,shot in enumerate(shots):
        shot.setdefault("shot_id",i)
        node = summarize(shot)
        shot["grammar"] = node["grammar"]
        shot["front_count"] = node["front_count"]
        p = node["primary"]
        shot["front_track"] = [p["kind"],p["id"]] if p else None
        shot["reverse_pairs"] = []
        nodes.append(node)
    fps = float(Fraction(tracks["fps"]))
    for i,(a,b) in enumerate(pairwise(shots)):
        left,right = nodes[i:i+2]
        p,q = left["primary"],right["primary"]
        if (a["end"]+1!=b["start"] or a.get("scene_id")!=b.get("scene_id") or
            b.get("scene_start") or b.get("scene_similarity",1)<.55 or not p or not q or
            any(s["grammar"]=="TITLE_OR_TEXT" or not .8<=(s["end"]-s["start"]+1)/fps<=7 for s in (a,b))):
            continue
        opposite = {a["grammar"],b["grammar"]}=={"OTS_LEFT_TO_RIGHT","OTS_RIGHT_TO_LEFT"}
        distinct = p["cast_id"] and q["cast_id"] and p["cast_id"]!=q["cast_id"]
        sides = min(p["x"],q["x"])<.45 and max(p["x"],q["x"])>.55
        colors = [s.get("clothing_hist") for s in (a,b)]
        different_color = all(c is not None for c in colors) and np.linalg.norm(np.subtract(*colors))>.28
        if not (opposite or distinct or sides and different_color):
            continue
        def speaking(s,subject):
            return subject["speech"] or (not s.get("has_voiceover") and
                any(lo<=s["end"] and hi>s["start"] for lo,hi in tracks.get("vocal_intervals",[])))
        turns = int(speaking(a,p))+int(speaking(b,q))
        edge = dict(type="REVERSE_SHOT_PAIR", shots=[i,i+1],
            pair_type="ots_reverse_angle" if opposite else "shot_reverse_shot",
            confidence=.98 if opposite and distinct else .94 if opposite else .83,
            speech_pattern=("silent_standoff","reaction_beat","dialogue_exchange")[turns])
        edges.append(edge)
        a["reverse_pairs"].append(edge)
        b["reverse_pairs"].append(edge)
    tracks["scene_graph"] = dict(nodes=nodes,edges=edges)
    return tracks

