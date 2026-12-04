import re
import subprocess
from collections import Counter
from fractions import Fraction

import numpy as np
import torch
from transnetv2_pytorch import TransNetV2
from .media import ff, streams, seconds


def detect(path, start, duration, tmp):
    meta = streams(path)
    video = next(s for s in meta if s["codec_type"] == "video")
    fps = Fraction(video["avg_frame_rate"])
    if fps != Fraction(video["r_frame_rate"]):
        raise ValueError("Variable frame rate requires timestamp-based normalization.")
    first = round(Fraction(str(start)) * fps)
    frames = video.get("nb_frames", "")
    total = int(frames) if frames.isdecimal() else round(Fraction(video["duration"]) * fps)
    count = total - first
    if duration is not None:
        count = min(count, round(Fraction(str(duration)) * fps))
    if first < 0 or count <= 0:
        raise ValueError("Empty or invalid time range")
    w, h = video["width"], video["height"]
    crops = Counter()
    for offset in (.1, .5, .85):
        when = first + int(count * offset)
        result = ff(["-ss", seconds(when, fps), "-i", path, "-an", "-frames:v",
                     min(16, first+count-when), "-vf", "cropdetect=24:2:0",
                     "-f", "null", "-"], stderr=subprocess.PIPE)
        matches = re.findall(rb"crop=(\d+):(\d+):(\d+):(\d+)", result.stderr)
        if matches:
            cw, ch, _, y = map(int, matches[-1])
            if cw >= w*.94 and ch >= h*.5 and abs(h-ch-2*y) < h*.04:
                crops[(ch, y)] += 1
    consensus = crops.most_common(1)
    ah, top = consensus[0][0] if consensus and consensus[0][1] >= 2 else (h, 0)
    proxy = tmp / "shots.rgb"
    ff(["-loglevel", "error", "-ss", seconds(first, fps), "-i", path, "-an", "-frames:v",
        count, "-vf", f"crop={w}:{ah}:0:{top},scale=48:27", "-fps_mode", "passthrough",
        "-f", "rawvideo", "-pix_fmt", "rgb24", proxy])
    rgb = np.fromfile(proxy, dtype=np.uint8).reshape(-1, 27, 48, 3)
    if len(rgb) != count:
        raise RuntimeError(f"Decoded {len(rgb)} source frames, expected {count}")
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    cudnn_deterministic = torch.backends.cudnn.deterministic
    cudnn_benchmark = torch.backends.cudnn.benchmark
    try:
        model = TransNetV2(device="cuda").eval()
        with torch.inference_mode():
            scores, _ = model.predict_frames(torch.from_numpy(rgb).cuda(), quiet=True)
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.backends.cudnn.deterministic = cudnn_deterministic
        torch.backends.cudnn.benchmark = cudnn_benchmark
    edges = np.flatnonzero(np.diff(np.r_[False, scores.numpy() > .5, False]))
    cuts = {0, count}
    for start_edge, stop_edge in edges.reshape(-1, 2):
        if count < 2 or (start_edge == 0 and stop_edge == count):
            continue
        a, b = max(1, start_edge), min(count, stop_edge + 1)
        # Pick the actual image discontinuity inside TransNetV2's transition window.
        difference = np.abs(rgb[a:b].astype(np.int16) - rgb[a-1:b-1]).mean(axis=(1, 2, 3))
        cuts.add(int(a + np.argmax(difference)))
    cuts = sorted(cuts)
    return dict(version=1, source=str(path), fps=str(fps), width=w, height=h,
                active_y=top, active_h=ah, crop_w=int(ah*9/16), first=first,
                frames=count, audio=any(s["codec_type"]=="audio" for s in meta),
                shots=[dict(start=first+a,end=first+b-1) for a,b in zip(cuts,cuts[1:])])
