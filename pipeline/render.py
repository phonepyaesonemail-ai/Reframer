from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

from .media import ff, seconds


def crop_left(x, width, crop_width):
    return max(0., min(width - crop_width, x * width - crop_width / 2))


def centers(entry, width, crop_width):
    points = entry.get("keyframes", [])
    if len(points) < 2:
        return f"{crop_left(entry['x'], width, crop_width):.4f}"

    def expression(segments):
        if len(segments) == 1:
            (a, x), (b, y) = segments[0]
            return f"{width*x-crop_width/2:.5f}+(n-{a-entry['start']})*{width*(y-x)/(b-a):.9f}"
        mid = len(segments) // 2
        pivot = segments[mid][0][0] - entry["start"]
        return f"if(lt(n,{pivot}),{expression(segments[:mid])},{expression(segments[mid:])})"

    return f"clip({expression(list(pairwise(points)))},0,{width-crop_width})"


def filter_graph(plan, entry):
    width, height = plan["width"], plan["active_h"]
    base = f"[0:v]crop={width}:{height}:0:{plan['active_y']},setsar=1"
    if entry["mode"] == "crop":
        cw = plan["crop_w"]
        x = centers(entry, width, cw)
        return f"{base},crop={cw}:{height}:'{x}':0:exact=1,scale=1080:1920:flags=lanczos[v]"
    if entry["mode"] == "split_stack":
        cw, ch = min(width, height * 9 // 8), min(height, width * 8 // 9)
        left, right = entry.get("split_x", [.25, .75])
        return (f"{base},split[a][b];[a]crop={cw}:{ch}:{crop_left(left,width,cw):.3f}:"
                f"(ih-oh)/2:exact=1,scale=1080:960:flags=lanczos[t];"
                f"[b]crop={cw}:{ch}:{crop_left(right,width,cw):.3f}:(ih-oh)/2:exact=1,"
                "scale=1080:960:flags=lanczos[b2];[t][b2]vstack[v]")
    if entry["mode"] == "blur_fit":
        return (f"{base},split[a][b];[a]scale=270:480:force_original_aspect_ratio=increase,"
                "crop=270:480,gblur=sigma=12,scale=1080:1920:flags=lanczos,setsar=1[bg];"
                "[b]scale=1080:1920:force_original_aspect_ratio=decrease:"
                "force_divisible_by=2:flags=lanczos,setsar=1[fg];"
                "[bg][fg]overlay=(W-w)/2:(H-h)/2[v]")
    raise ValueError(f"Unknown framing mode {entry['mode']}")


def render(plan, output):
    entries = plan["entries"]
    fps = Fraction(plan["fps"])
    expected = plan["first"]
    for entry in entries:
        if entry["start"] != expected or entry["end"] < expected:
            raise ValueError(f"Invalid frame range in entry {entry['id']}")
        expected = entry["end"] + 1
    if not entries or expected != plan["first"] + plan["frames"]:
        raise ValueError("Plan does not cover the requested source frames")

    with TemporaryDirectory(dir=output.parent) as directory:
        tmp = Path(directory)
        graph = tmp / "graph.txt"
        manifest = tmp / "segments.txt"
        lines = ["ffconcat version 1.0"]
        for i, entry in enumerate(entries):
            start, end = entry["start"], entry["end"]
            segment = f"{i:06d}.mp4"
            graph.write_text(filter_graph(plan, entry), encoding="ascii")
            ff(["-loglevel", "error", "-filter_complex_threads", 4,
                "-ss", seconds(start, fps), "-i", plan["source"],
                "-/filter_complex", graph, "-map", "[v]", "-frames:v", end-start+1,
                "-fps_mode", "passthrough", "-c:v", "h264_nvenc", "-rc", "vbr",
                "-cq", 18, "-preset", "p6", "-bf", 0, "-pix_fmt", "yuv420p",
                "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                "-bsf:v", "h264_metadata=sample_aspect_ratio=1/1",
                "-aspect", "9:16", "-video_track_timescale", fps.numerator, tmp / segment])
            first_us = round((start-plan["first"]) * 1_000_000 / fps)
            next_us = round((end+1-plan["first"]) * 1_000_000 / fps)
            lines.extend([f"file '{segment}'", f"duration {(next_us-first_us)/1e6:.6f}"])
            if (i+1) % 10 == 0 or i+1 == len(entries):
                print(f"Rendered {i+1}/{len(entries)} entries", flush=True)
        manifest.write_text("\n".join(lines) + "\n", encoding="ascii")
        audio = []
        if plan["audio"]:
            audio = ["-ss", seconds(plan["first"], fps), "-i", plan["source"]]
        ff(["-loglevel", "error", "-f", "concat", "-i", manifest, *audio,
            "-map", "0:v:0", *(["-map", "1:a:0"] if audio else []),
            "-t", seconds(plan["frames"], fps), "-c:v", "copy", "-c:a", "copy",
            "-video_track_timescale", fps.numerator, "-movflags", "+faststart", tmp / "final.mp4"])
        (tmp / "final.mp4").replace(output)
