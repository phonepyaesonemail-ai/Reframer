from collections import defaultdict
from fractions import Fraction
from itertools import pairwise

import numpy as np
from scipy.signal import savgol_filter

from .analyze import ASD_THRESHOLD


def leaders(detections):
    by_sample = defaultdict(list)
    for det in detections:
        by_sample[det["sample"]].append(det)
    return {sample: max(group, key=lambda det: det["score"])
            for sample, group in sorted(by_sample.items())}


def speaker_cuts(best, end, fps):
    current = next(iter(best.values()))["id"]
    switches = []
    challenger, since, last = None, None, None
    for sample, det in best.items():
        ident = det["id"]
        if ident == current:
            challenger = None
        elif challenger != ident or sample != last + 1:
            challenger, since = ident, sample
        elif sample - since >= 20 and end+1-det["frame"] >= fps:
            current = ident
            switches.append((det["frame"], current))
            challenger = None
        last = sample
    return switches


def rapid_pair(best, groups):
    median = {ident: np.median([d["x"] for d in group]) for ident, group in groups.items()}
    samples = {ident: {d["sample"] for d in group} for ident, group in groups.items()}
    turns = []
    last = None
    for sample, det in best.items():
        ident = det["id"]
        if last is not None and last != ident and abs(median[ident] - median[last]) >= .22:
            pair = tuple(sorted((last, ident)))
            if len(samples[last] & samples[ident]) >= 3:
                turns.append((sample, pair))
        last = ident
    return next((pair for (a, pair), (b, next_pair) in pairwise(turns)
                 if pair == next_pair and b-a <= 30), None)


def make_entry(start, end, chosen, reason, ident, shot_id, participants, mode, gaze, lead):
    chosen = sorted(chosen, key=lambda det: det["frame"])
    offset = {"left": -lead, "center": 0., "right": lead}[gaze]
    if gaze == "center" and len(chosen) >= 4:
        size = max(1, len(chosen)//4)
        movement = np.median([d["x"] for d in chosen[-size:]]) - np.median(
            [d["x"] for d in chosen[:size]])
        if abs(movement) >= .035:
            offset = float(np.sign(movement))*lead
    x = float(np.clip(np.median([d["x"] for d in chosen])+offset, 0, 1)) if chosen else .5
    entry = dict(id=ident, shot_id=shot_id, start=start, end=end, mode=mode,
                 x=x, needs_review=reason is not None, flag_reason=reason)
    if len(participants) >= 2:
        entry["split_x"] = [float(np.median([d["x"] for d in group]))
                            for group in participants[:2]]
    if mode != "crop" or reason or len(chosen) < 2 or all(.375 <= d["x"] <= .625 for d in chosen):
        return entry
    points = {d["frame"]: d["x"] for d in chosen}
    frames = np.arange(start, end+1)
    xs = np.interp(frames, sorted(points), [points[f]+offset for f in sorted(points)])
    window = min(25, len(xs) if len(xs) % 2 else len(xs)-1)
    if window >= 5:
        xs = savgol_filter(xs, window, 2)
    entry["keyframes"] = [[int(frames[i]), float(np.clip(xs[i], 0, 1))]
                          for i in sorted({*range(0, len(xs), 6), len(xs)-1})]
    return entry


def plan(tracks):
    entries = []
    fps = float(Fraction(tracks["fps"]))
    # Ten percent of the crop width gives profiles room on the side they face.
    lead = .1*tracks.get("crop_w", 9)/tracks.get("width", 16)
    for shot_id, shot in enumerate(tracks["shots"]):
        start, end = shot["start"], shot["end"]
        speaking = [d for d in shot["faces"] if d["score"] >= ASD_THRESHOLD]
        best = leaders(speaking)
        faces, objects = defaultdict(list), defaultdict(list)
        for det in shot["faces"]:
            faces[det["id"]].append(det)
        for det in shot["objects"]:
            objects[det["id"]].append(det)
        groups = (faces if best else objects or faces)
        decision = shot.get("direction")
        selected = decision["selected_subject_id"] if decision else None
        labels = shot.get("direction_subjects", {})
        selected = labels.get(selected) or labels.get(str(selected))
        direction_groups = faces if shot["faces"] else objects
        selected_id = selected["track_id"] if selected else None
        trusted = bool(decision and decision["confidence"] >= .60)
        intent = decision["shot_intent"] if decision else None
        mode, gaze = "crop", "center"
        pair = rapid_pair(best, faces)
        if trusted and intent == "title_card":
            mode = "blur_fit"
        elif pair:
            mode, groups = "split_stack", faces
        elif trusted and decision["layout"] == "split_stack" and len(direction_groups) >= 2:
            mode, groups = "split_stack", direction_groups
        elif trusted and decision["layout"] == "blur_fit":
            mode = "blur_fit"
        use_direction = trusted and mode == "crop" and selected_id in direction_groups
        if use_direction:
            groups, gaze = direction_groups, decision["gaze_direction"]
        ranked = sorted(groups, key=lambda ident: sum(d["score"] for d in groups[ident]),
                        reverse=True)
        participants = [groups[i] for i in (pair if pair and mode == "split_stack" else ranked)]
        current = next(iter(best.values()))["id"] if best else (ranked[0] if ranked else None)
        if use_direction:
            current = selected_id
        elif current not in groups:
            current = ranked[0] if ranked else None
        boundaries = [(start, current)]
        if best and mode == "crop" and (not use_direction or intent == "dialogue_speaker"):
            speaker_leads = dict(best)
            # Start hysteresis from the director's choice when it selected the opening speaker.
            if use_direction:
                sample = min(speaker_leads)
                speaker_leads[sample] = {**speaker_leads[sample], "id": current}
            boundaries.extend((frame, ident) for frame, ident in speaker_cuts(speaker_leads, end, fps)
                              if start < frame <= end)
        boundaries.append((end + 1, None))
        for (first, ident), (stop, _) in pairwise(boundaries):
            chosen = [d for d in groups.get(ident, []) if first <= d["frame"] < stop]
            if mode != "crop" or (use_direction and bool(chosen)):
                reason = None
            elif not groups:
                reason = "NO_SUBJECT"
            elif (not chosen or np.median([d["h"] for d in chosen]) < .04
                  or np.median([d["confidence"] for d in chosen]) < .35
                  or len(chosen) < .25 * (stop-first) * 25 / fps):
                reason = "LOW_CONF"
            else:
                reason = None
            entry = make_entry(first, stop-1, chosen, reason, len(entries), shot_id, participants,
                               mode, gaze if ident == current else "center", lead)
            if decision:
                entry["direction"] = decision
                entry["direction_subjects"] = labels
            elif shot.get("direction_error"):
                entry["direction_error"] = shot["direction_error"]
            entries.append(entry)
    return {**{key: value for key, value in tracks.items() if key != "shots"},
            "entries": entries}
