"""Build reversible reverse-angle edits from measured front-facing tracks."""
from copy import deepcopy


def set_sync(entry, mode):
    a,b = sorted((entry["top_panel"],entry["bottom_panel"]),key=lambda p:p["start"])
    entry["split_sync_mode"] = mode
    entry["end"] = a["start"]+max(a["end"]-a["start"],b["end"]-b["start"]) if mode=="condense_beat" else b["end"]
    if decision := entry.get("editorial_decision"):
        decision["cut_reason"] = f"Paired source shots {a['shot_id']} and {b['shot_id']} using {mode.replace('_',' ')}."


def swap_panels(entry):
    top,bottom = ("top_panel","bottom_panel") if entry.get("split_kind")=="cross_shot" else ("top_box","bottom_box")
    entry[top],entry[bottom] = entry[bottom],entry[top]


def ledger(entry, shot, node):
    grammar = node["grammar"].replace("_"," ").title()
    rationale = entry["framing_rationale"]
    rejected = []
    if entry["mode"]=="crop":
        rationale += f" Camera center x={entry['x']:.2f} at {entry['zoom']:.2f}x."
        rejected.append("A full-width fit would reduce the subject's screen size.")
    else:
        rejected.append("A portrait crop would lose part of the source composition.")
    back = next((s for s in node["subjects"] if s["is_ots_occluder"]),None)
    if back:
        rationale += f" Excluded the foreground back at x={back['x']:.2f}."
        rejected.insert(0,"A same-angle split would give the foreground back its own panel.")
    reason = entry.get("editorial_cut_reason") or (f"{shot.get('transition_in','hard').title()} source transition" if entry["real_cut"] else
              f"Virtual speaker cut at source frame {entry['start']} to track {entry['selected_track']}")
    story = shot.get("storyboard") or []
    beat = entry["narrative_beat"]
    if story and story[-1].get("speaker"):
        beat = f"After {story[-1]['speaker']}'s turn, {beat[0].lower()}{beat[1:]}"
    entry["editorial_decision"] = dict(shot_grammar=grammar,cut_reason=reason,narrative_beat=beat,
        framing_rationale=rationale,rejected_alternatives=rejected,review_prompt=None)


def merged_entry(a,b,edge,nodes,mode=None):
    if a["end"]+1!=b["start"] or [a["shot_id"],b["shot_id"]]!=edge["shots"]:
        raise ValueError("The reverse angles must be adjacent cuts")
    sync = mode or ("parallel_stretch" if edge["speech_pattern"]=="silent_standoff" else "lip_sync_turn")
    panels = []
    for entry in (a,b):
        p = nodes[entry["shot_id"]]["primary"]
        if not p or p["is_ots_occluder"]:
            raise ValueError("Both angles need a front-facing subject")
        panel = dict(shot_id=entry["shot_id"],start=entry["start"],end=entry["end"],
                     box=dict(x=p["x"],y=.5,zoom=1.),keyframes=[],interpolation="static",
                     label=f"Shot {entry['shot_id']} front",cast_id=p["cast_id"])
        if entry.get("active_rect"):
            panel["active_rect"] = entry["active_rect"]
        panels.append(panel)
    end = a["start"]+max(a["end"]-a["start"],b["end"]-b["start"]) if sync=="condense_beat" else b["end"]
    prompt = "Review both faces in motion. Approve the dual-panel edit or unmerge to restore the sequential cuts."
    reason = f"Paired source shots {a['shot_id']} and {b['shot_id']} using {sync.replace('_',' ')}."
    rationale = f"Top follows the front at x={panels[0]['box']['x']:.2f}. Bottom follows the reverse angle at x={panels[1]['box']['x']:.2f}."
    beat = {"silent_standoff":"Both reactions play together during the quiet exchange.",
            "reaction_beat":"The reverse angle shows the listener through the speaking turn.",
            "dialogue_exchange":"Each speaker stays visible through the exchange."}[edge["speech_pattern"]]
    return dict(id=a["id"],shot_id=a["shot_id"],start=a["start"],end=end,mode="split_stack",
        real_cut=a["real_cut"],source="ai",split_kind="cross_shot",split_sync_mode=sync,
        top_panel=panels[0],bottom_panel=panels[1],merged_from_entries=deepcopy([a,b]),
        needs_review=True,approved=False,flag_reason="REVERSE_SHOT_MERGE",qc_score=100,
        qc_flags=["SPLIT_STACK","REVERSE_SHOT_MERGE"],risk_note=prompt,narrative_beat=beat,
        framing_rationale=rationale,editorial_decision=dict(shot_grammar=edge["pair_type"].replace("_"," ").title(),
        cut_reason=reason,narrative_beat=beat,framing_rationale=rationale,
        rejected_alternatives=["Sequential cuts conceal the other actor's reaction."],review_prompt=prompt))


def assemble(entries,tracks,fps):
    graph = tracks["scene_graph"]
    by_shot = {s["shot_id"]:s for s in tracks["shots"]}
    by_start = {e["start"]:e for e in entries}
    merges = {}
    for edge in graph["edges"]:
        left,right = (by_shot[i] for i in edge["shots"])
        a,b = (by_start[s["start"]] for s in (left,right))
        if a["end"]!=left["end"] or b["end"]!=right["end"]:
            continue
        for e,other in ((a,b),(b,a)):
            e.setdefault("reverse_candidates",[]).append(other["shot_id"])
        if (edge["confidence"]>=.93 and left["front_count"]==right["front_count"]==1 and
            (edge["speech_pattern"]=="silent_standoff" or max(e["end"]+1-e["start"] for e in (a,b))<=4.5*fps)):
            merges[a["id"]] = (a,b,edge)
    result = []
    for entry in entries:
        if result and result[-1]["end"]>=entry["start"]:
            continue
        merge = merges.get(entry["id"])
        result.append(merged_entry(*merge,graph["nodes"]) if merge else entry)
    return result

