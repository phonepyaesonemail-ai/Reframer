"""Render editorial alternatives from the same source frames and camera geometry as Studio."""
import base64
from fractions import Fraction

import cv2
import numpy as np

from pipeline.geometry import active_rect, composed_frame, framing_boxes, pose, scaled_rect
from pipeline.planner import STYLES
from pipeline.qc import apply_tags, measure
from pipeline.subjects import candidate_groups, rank


def held_portraits(plan, entry, shot):
    """Keep a single composition only when the measured faces fit throughout their shared track."""
    start, end = entry["start"], entry["end"]
    faces = {key: {d["frame"]: d for d in group if start <= d["frame"] <= end and d["confidence"] >= .5}
             for key, group in candidate_groups(shot).items() if key[0] == "faces"}
    primary = tuple(entry.get("selected_track") or ())
    if not faces.get(primary):
        return
    _, _, w, h = active_rect(plan, entry)
    ratio = h * 9 / (16 * w)
    others = sorted((key for key in faces if key != primary and faces[key]),
                    key=lambda key: rank(shot, key, list(faces[key].values())), reverse=True)
    for other in [None, *others]:
        frames = faces[primary].keys()
        if other:
            frames = frames & faces[other].keys()
        if len(frames) < max(2, .75 * (end - start + 1)):
            continue
        groups = [faces[primary]] + ([faces[other]] if other else [])
        rows = [group[f] for f in frames for group in groups]
        left = min(d["x"] - d["w"]/2 for d in rows)
        right = max(d["x"] + d["w"]/2 for d in rows)
        crown = min(d["y"] - d["h"]/2 for d in rows)
        chin = max(d["y"] + d["h"]/2 for d in rows)
        if other and np.median([abs(faces[other][f]["x"]-faces[primary][f]["x"]) for f in frames]) < \
                np.median([d["w"] for d in rows]):
            continue
        eye = np.median([(d["landmarks"][0][1] + d["landmarks"][1][1])/2
                         if d.get("landmarks") else d.get("eye_y", d["y"] - .12*d["h"]) for d in rows])
        shoulders = np.array([d["body_safe_box"] for d in rows
                              if d.get("body_safe_box") and d.get("face_visible")])
        max_zoom = STYLES[plan.get("style", "cinema_balanced")].zoom
        best = None
        for zoom in np.linspace(1., max_zoom, 13):
            half_h = .5 / zoom
            half_w = min(.5, ratio * half_h)
            x_min, x_max = max(half_w, right-.84*half_w), min(1-half_w, left+.84*half_w)
            y_min, y_max = max(half_h, chin-.90*half_h), min(1-half_h, crown+.90*half_h)
            if x_min > x_max or y_min > y_max:
                continue
            x = float(np.clip((left+right)/2, x_min, x_max))
            y = float(np.clip(eye + .17/zoom, y_min, y_max))
            loss = abs((eye-y)*zoom+.17) + .04*(zoom-1)
            if len(shoulders):
                overflow = np.maximum(x-half_w-shoulders[:,0], shoulders[:,2]-x-half_w)
                loss += np.mean(np.maximum(0, overflow))/(2*half_w)
            if best is None or loss < best[0]:
                best = (loss, x, y, float(zoom))
        if best is None:
            continue
        _, x, y, zoom = best
        candidate = {**entry, "mode": "crop", "x": x, "y": y, "zoom": zoom,
                     "interpolation": "static", "keyframes": []}
        candidate.pop("two_shot_tracks", None)
        candidate.pop("framing_state", None)
        if other:
            candidate.update(two_shot_tracks=[primary[1], other[1]], framing_state="TWO_SHOT_MID",
                             shot_scale="MS", framing_rationale="Hold both faces together through the exchange.")
            yield "Hold both faces", candidate
            return
        candidate["framing_rationale"] = "Hold a steady portrait with room around the face as the subject moves."
        yield "Steady portrait", candidate


def framing_choices(plan, entry, shot):
    options = [("Current framing", entry)]
    middle = (entry["start"] + entry["end"]) // 2
    if entry["mode"] == "crop" and entry.get("keyframes") and entry.get("interpolation") != "static":
        x, y, zoom = pose(entry, middle)
        options.append(("Hold the frame", {**entry, "x": x, "y": y, "zoom": zoom,
                        "interpolation": "static", "keyframes": [],
                        "framing_rationale": "Hold the midpoint composition while the subject moves within it."}))

    if shot is not None:
        from pipeline.director import framing_candidates

        options.extend(held_portraits(plan, entry, shot))
        options_by_key = framing_candidates(entry, shot, {**plan, "style": plan.get("style", "cinema_balanced")},
                                            float(Fraction(plan["fps"])))
        alternate = options_by_key["B"]
        alternate_key = alternate.get("selected_track")
        if alternate_key and alternate_key[0] in {"faces", "objects", "foreground"}:
            detections = shot.get("foreground_subject" if alternate_key[0] == "foreground" else alternate_key[0], [])
            if any(entry["start"] <= d["frame"] <= entry["end"] and
                   (alternate_key[0] == "foreground" or d["id"] == alternate_key[1]) for d in detections):
                alternate_subject = alternate_key != entry.get("selected_track")
                alternate["framing_rationale"] = ("Follow the alternate track through this shot."
                    if alternate_subject else "Follow the selected subject at a fixed crop scale.")
                options.append(("Alternate track" if alternate_subject else "Follow the subject", alternate))
        wide = options_by_key["C"]
    else:
        wide = {**entry, "mode": "crop", "y": .5, "zoom": 1.,
                "keyframes": [{**point, "y": .5, "zoom": 1.} for point in entry.get("keyframes", [])
                              if isinstance(point, dict)]}
    wide["framing_rationale"] = "Use the full available crop height to give the action more room."
    options.append(("Widest vertical crop", wide))

    full = {**entry, "mode": "blur_fit", "x": .5, "y": .5, "zoom": 1.,
            "keyframes": [], "interpolation": "static",
            "framing_rationale": "Keep the entire source composition visible through the shot."}
    options.append(("Full composition", full))

    distinct = []
    paths = set()
    for title, candidate in options:
        # Compare rendered rectangles across every frame, including motion between preview samples.
        path = (candidate["mode"], tuple(tuple(framing_boxes(plan, candidate, frame))
                for frame in range(entry["start"], entry["end"] + 1)))
        if path in paths:
            continue
        paths.add(path)
        if candidate is not entry:
            candidate.update(source="manual_ui", approved=False)
            candidate.pop("vlm_critique", None)
            if candidate["mode"] != "split_stack":
                for field in ("top_box", "bottom_box", "split_x"):
                    candidate.pop(field, None)
            if candidate["mode"] == "blur_fit":
                for field in ("two_shot_tracks", "framing_state", "shot_scale"):
                    candidate.pop(field, None)
            if shot is not None:
                measure(candidate, shot, plan)
            else:
                for field in ("empty_space_ratio", "subject_coverage_ratio", "coverage_score"):
                    candidate.pop(field, None)
                # A legacy or merged shot may have no compatible analysis. Carry its review flags
                # until the editor approves the new framing.
                apply_tags(candidate, entry.get("qc_flags", []))
        distinct.append((title, candidate))
    return distinct


def preview_choices(plan, entry, shot, read_frame, extras=()):
    frames = sorted({entry["start"] + round((entry["end"] - entry["start"]) * t) for t in (.15, .5, .85)})
    from functools import lru_cache
    read_frame = lru_cache(maxsize=24)(read_frame)
    choices = []
    options = [("Current split",entry)] if entry.get("split_kind")=="cross_shot" else framing_choices(plan,entry,shot)
    for title,candidate in [*options,*extras]:
        panels = []
        for frame in frames:
            panels.append(composed_frame(read_frame,plan,candidate,frame,(180,320)))
        encoded, jpeg = cv2.imencode(".jpg", np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 86])
        if not encoded:
            raise RuntimeError("Could not encode the framing previews")
        choices.append({"title": title, "entry": candidate,
                        "preview": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")})
    return {"frames": frames, "choices": choices}
