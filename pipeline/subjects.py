from collections import defaultdict
from statistics import median


def candidate_groups(shot):
    groups = defaultdict(list)
    for kind in ("faces","objects"):
        for detection in shot.get(kind,[]):
            if detection.get("is_ots_occluder"):
                continue
            groups[kind,detection["id"]].append(detection)
    if shot.get("foreground_subject"):
        groups["foreground",0] = shot["foreground_subject"]
    return {key:group for key,group in groups.items()
            if len(group)>=2 and median(d["confidence"] for d in group)>=.33
            and median(d["h"] for d in group)>=.028}


def rank(shot, key, group):
    face = key[0]=="faces"
    sample_span = max(1, shot["proxy_samples"][1]-shot["proxy_samples"][0])
    persistence = min(1.,len(group)*(1 if face else 3)/sample_span)
    focus = median(d.get("focus_weight",.18) for d in group)
    sharp = median(d.get("sharpness_score",.35) for d in group)
    spoken = sum(max(0.,d["score"]-.5) for d in group)/max(2, len(group)) if face else 0.
    lead = face and group[0].get("cast_id") is not None and group[0].get("cast_id")==shot.get("scene_lead")
    motion = median(d.get("motion_score",0.) for d in group)
    area = median(d["h"]*d["w"] for d in group)
    multiplier = .04 if any(d.get("is_ots_occluder") for d in group) else 1.
    return multiplier*((.15+.85*focus)*(.70 if face else .35) + .14*sharp+.23*persistence
            + 1.9*spoken + .20*lead + .23*motion + .19*min(1.,area/.15))


def choose(shot):
    groups = candidate_groups(shot)
    front = tuple(shot.get("front_track") or ())
    if shot.get("grammar","").startswith("OTS_") and front in groups:
        return front,groups[front]
    decision = shot.get("direction") or {}
    selected = decision.get("selected_track_id")
    labels = shot.get("direction_subjects",{})
    ref = labels.get(selected) or labels.get(str(selected))
    key = (ref["kind"],ref["track_id"]) if ref else None
    group = groups.get(key,[])
    if (group and key[0]=="objects" and group[0].get("class_id") in {17,18,19}
            and shot.get("grammar")=="WIDE_ACTION"):
        def travel(track):
            x = sorted(d["x"] for d in track)
            edge = len(x)//10
            return x[-1-edge]-x[edge]

        people = [(k,g) for k,g in groups.items() if k[0]=="objects" and g[0].get("class_id")==0
                  and g[0]["frame"]-shot["start"]<=5 and len(g)>=.44*len(group)
                  and median(d["confidence"] for d in g)>=.55 and travel(g)>.09]
        if len(people)>=2 and travel(group)<.055:
            return max(people,key=lambda item:len(item[1])*median(d["h"] for d in item[1]))
    if (decision.get("confidence",0)>=.58 and key in groups
            and (rank(shot,key,groups[key])>=.25 or not any(k[0]=="faces" for k in groups))):
        return key,groups[key]
    if not groups:
        return None,[]
    key = max(groups,key=lambda k:rank(shot,k,groups[k]))
    return key,groups[key]
