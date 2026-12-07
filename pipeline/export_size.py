"""Estimate encoded bytes from timeline duration and composition complexity."""
import math
from fractions import Fraction

from .geometry import recover_detail
from .media import streams
from .timeline import frame_count


def estimate(plan, quality="mezzanine", normalize_audio=False, sharpen_zoom=False):
    fps = float(Fraction(plan["fps"]))
    frames = frame_count(plan)
    duration = frames/fps
    if not frames:
        return {"bytes":0,"low_bytes":0,"high_bytes":0,"duration":0,"audio_bitrate":0}
    weights = {"blur_fit":0., "split_stack":0., "zoom":0., "pan":0., "detail":0.}
    for e in plan["entries"]:
        share = (e["end"]-e["start"]+1)/frames
        if e["mode"] in ("blur_fit","split_stack"):
            weights[e["mode"]] += share
        points = e.get("keyframes",[])
        if e["mode"]=="crop" and points and isinstance(points[0],dict):
            weights["pan"] += sum(abs(b["x"]-a["x"]) for a,b in zip(points,points[1:]))/duration
        zoom = max([e.get("zoom",1),*[p["zoom"] for p in points if isinstance(p,dict)]])
        if e["mode"]=="crop" and zoom>1.05:
            weights["zoom"] += share
        if sharpen_zoom and recover_detail(plan,e):
            weights["detail"] += share
    complexity = (1+min(.28,weights["pan"]*1.4)-.24*weights["blur_fit"]+
                  .22*weights["split_stack"]-.04*weights["zoom"]+.09*weights["detail"])
    # Typical 1080x1920 rates, calibrated against the local encoder's CQ18 run.
    bit_rate = {"mezzanine":14_200_000,"high":19_500_000,"lossless":104_000_000}[quality]
    bit_rate *= (fps/30)**.75*complexity
    audio = 0
    if plan.get("audio"):
        audio = 192_000 if normalize_audio or frames!=plan["frames"] else plan.get("audio_bitrate",0)
        if not audio:
            audio = next((int(s.get("bit_rate") or 0) for s in streams(plan["source"])
                          if s["codec_type"]=="audio"),0) or 192_000
    size = (bit_rate+audio)*duration/8
    spread = .28 if quality=="lossless" else .20
    return {"bytes":round(size),"low_bytes":round(size*(1-spread)),
            "high_bytes":round(size*(1+spread)),"duration":duration,"audio_bitrate":audio}


def observed_size(prediction, done, total, size):
    progress = done/max(1,total)
    blend = min(.97,math.sqrt(progress)) if size>0 else 0.
    audio_bytes = prediction["audio_bitrate"]*prediction["duration"]/8
    annualized = size/max(.025,progress)+audio_bytes
    return {**prediction,"bytes":round((1-blend)*prediction["bytes"]+blend*annualized),
            "low_bytes":round((1-blend)*prediction["low_bytes"]+blend*annualized),
            "high_bytes":round((1-blend)*prediction["high_bytes"]+blend*annualized),
            "actual_bytes":size}
