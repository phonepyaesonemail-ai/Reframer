from fractions import Fraction
from itertools import pairwise
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .media import seconds, tool

PRESETS = {"mezzanine": 18, "high": 15, "lossless": None}


def video_options(preset):
    if preset == "lossless":
        return ["-preset","p1","-tune","lossless","-rc","constqp","-qp","0",
                "-profile:v","high444p","-pix_fmt","gbrp","-color_range","pc","-colorspace","0"]
    return ["-preset","p6","-rc","vbr","-cq",str(PRESETS[preset]),"-pix_fmt","yuv420p",
            "-colorspace","bt709"]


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


def coordinate(points, field, dimension, crop, span, ease):
    def build(items):
        if len(items)==1:
            return str(items[0][field])
        a,b=items[0:2]
        if len(items)==2:
            start=a["t_norm"]*span
            f=f"clip((n-{start})/{max(.000001,(b['t_norm']-a['t_norm'])*span)},0,1)"
            if ease:
                f=f"({f}*{f}*(3-2*{f}))"
            return f"({a[field]}+({b[field]-a[field]})*{f})"
        mid=len(items)//2
        return f"if(lt(n,{items[mid]['t_norm']*span}),{build(items[:mid+1])},{build(items[mid:])})"
    return f"clip(round({dimension}*{build(points)}-{crop}/2),0,{dimension-crop})"


def filter_graph(plan, entry):
    width, height = plan["width"], plan["active_h"]
    base = f"[0:v]crop={width}:{height}:0:{plan['active_y']},setsar=1"
    if plan.get("version",1)>=3 and entry["mode"] in {"crop","split_stack"}:
        from .geometry import framing_boxes

        rects=framing_boxes(plan,entry,entry["start"])
        def crop(rect):
            x,y,w,h=rect
            return f"crop={w}:{h}:'{x}':'{y}':exact=1"
        if entry["mode"]=="split_stack":
            return (f"{base},split[a][b];[a]{crop(rects[0])},scale=1080:960:flags=lanczos,setsar=1[t];"
                    f"[b]{crop(rects[1])},scale=1080:960:flags=lanczos,setsar=1[b2];[t][b2]vstack[v]")
        points=entry.get("keyframes",[])
        rect=rects[0]
        if points and isinstance(points[0],dict) and entry.get("interpolation")!="static":
            _,_,w,h=rect
            span=max(1,entry["end"]-entry["start"])
            ease=entry.get("interpolation")=="ease_in_out"
            rect=(coordinate(points,"x",width,w,span,ease),coordinate(points,"y",height,h,span,ease),w,h)
        return f"{base},{crop(rect)},scale=1080:1920:flags=lanczos,setsar=1[v]"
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


def validate(plan):
    entries = plan["entries"]
    fps = Fraction(plan["fps"])
    expected = plan["first"]
    for entry in entries:
        if entry["start"] != expected or entry["end"] < expected:
            raise ValueError(f"Invalid frame range in entry {entry['id']}")
        expected = entry["end"] + 1
        if plan.get("version",1)>=3 and entry["mode"]=="split_stack" and entry.get("source")!="manual_ui":
            raise ValueError("Split-stack must be created in Studio")
    if not entries or expected != plan["first"] + plan["frames"]:
        raise ValueError("Plan does not cover the requested source frames")
    return entries, fps


def run_ffmpeg(args, tmp, cancel, on_frame=None):
    stats=tmp/"progress.txt"
    log=tmp/"ffmpeg.log"
    with log.open("wb") as errors:
        process=subprocess.Popen([tool("ffmpeg"),"-nostdin","-hide_banner","-y",
                                  "-progress",str(stats),"-stats_period","0.25",*map(str,args)],
                                 stdout=subprocess.DEVNULL,stderr=errors,
                                 creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
        try:
            while process.poll() is None:
                if cancel is not None and cancel.is_set():
                    raise RenderCancelled()
                if on_frame and stats.is_file():
                    with stats.open("rb") as stream:
                        stream.seek(max(0,stats.stat().st_size-4096))
                        rows=stream.read().splitlines()
                    frames=[int(r[6:]) for r in rows if r.startswith(b"frame=") and r[6:].strip().isdigit()]
                    if frames:
                        on_frame(frames[-1])
                try:
                    process.wait(timeout=.12)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    stats.unlink(missing_ok=True)
    if process.returncode:
        raise RuntimeError(log.read_text(errors="replace"))


def _fast_render(plan, output, normalize_audio, preset, progress, cancel):
    entries,fps = validate(plan)

    with TemporaryDirectory(dir=output.parent) as directory:
        tmp = Path(directory)
        graph = tmp / "graph.txt"
        manifest = tmp / "segments.txt"
        lines = ["ffconcat version 1.0"]
        for i, entry in enumerate(entries):
            start, end = entry["start"], entry["end"]
            segment = f"{i:06d}.mp4"
            graph.write_text(filter_graph(plan, entry), encoding="ascii")
            done=start-plan["first"]
            notify=(lambda n: progress(done+min(n,end-start+1),plan["frames"])) if progress else None
            run_ffmpeg(["-loglevel", "error", "-filter_complex_threads", 4,
                "-ss", seconds(start, fps), "-i", plan["source"],
                "-/filter_complex", graph, "-map", "[v]", "-frames:v", end-start+1,
                "-fps_mode", "passthrough", "-c:v", "h264_nvenc", *video_options(preset), "-bf", 0,
                "-color_primaries", "bt709", "-color_trc", "bt709",
                "-bsf:v", "h264_metadata=sample_aspect_ratio=1/1",
                "-aspect", "9:16", "-video_track_timescale", fps.numerator, tmp / segment],tmp,cancel,notify)
            first_us = round((start-plan["first"]) * 1_000_000 / fps)
            next_us = round((end+1-plan["first"]) * 1_000_000 / fps)
            lines.extend([f"file '{segment}'", f"duration {(next_us-first_us)/1e6:.6f}"])
            if (i+1) % 10 == 0 or i+1 == len(entries):
                print(f"Rendered {i+1}/{len(entries)} entries", flush=True)
        manifest.write_text("\n".join(lines) + "\n", encoding="ascii")
        audio = []
        if plan["audio"]:
            audio = ["-ss", seconds(plan["first"], fps), "-i", plan["source"]]
        run_ffmpeg(["-loglevel", "error", "-f", "concat", "-i", manifest, *audio,
            "-map", "0:v:0", *(["-map", "1:a:0"] if audio else []),
            "-t", seconds(plan["frames"], fps), "-c:v", "copy", *audio_options(normalize_audio, audio),
            "-video_track_timescale", fps.numerator, "-movflags", "+faststart", tmp / "final.mp4"],tmp,cancel)
        (tmp / "final.mp4").replace(output)
        if progress:
            progress(plan["frames"],plan["frames"])


class RenderCancelled(Exception):
    pass


def audio_options(normalize, audio):
    if normalize and audio:
        return ["-af","loudnorm=I=-16:TP=-1.5:LRA=11","-ar","48000","-c:a","aac","-b:a","192k"]
    return ["-c:a","copy"]


def render(plan,output,normalize_audio=False,progress=None,cancel=None,quality="mezzanine",
           *, sharpen_zoom=False, observed=None):
    if quality not in PRESETS:
        raise ValueError(f"Unknown quality preset: {quality}")
    moving_zoom=any(e["mode"]=="crop" and e.get("interpolation")!="static" and
                    len({p["zoom"] for p in e.get("keyframes",[]) if isinstance(p,dict)})>1
                    for e in plan["entries"])
    if plan.get("version",1)<5 and quality!="lossless" and not moving_zoom and not sharpen_zoom:
        return _fast_render(plan,output,normalize_audio,quality,progress,cancel)
    if plan.get("version",1)<3:
        raise ValueError("Literal lossless export requires a Studio plan")
    import cv2

    from .geometry import compose, recover_detail

    entries,fps = validate(plan)
    capture = cv2.VideoCapture(str(plan["source"]))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open {plan['source']}")
    cv2.setNumThreads(4)
    capture.set(cv2.CAP_PROP_POS_FRAMES,plan["first"])
    try:
        with TemporaryDirectory(dir=output.parent) as directory:
            tmp = Path(directory)
            cuts = tmp/"cuts.txt"
            cuts.write_text(",".join(seconds(e["start"]-plan["first"],fps) for e in entries),
                            encoding="ascii")
            encoded = tmp/"video.mp4"
            args = [tool("ffmpeg"),"-nostdin","-hide_banner","-loglevel","error","-y",
                    "-f","rawvideo","-pixel_format","bgr24","-video_size","1080x1920",
                    "-framerate",str(fps),"-i","pipe:0","-an","-filter_threads","4",
                    *(["-vf","scale=out_color_matrix=bt709,format=yuv420p"] if quality!="lossless" else []),
                    "-c:v","h264_nvenc",*video_options(quality),
                    "-color_primaries","bt709","-color_trc","bt709","-g","300","-bf","0",
                    "-forced-idr","1","-/force_key_frames",str(cuts),
                    "-video_track_timescale",str(fps.numerator),str(encoded)]
            logfile = tmp/"encode.log"
            with logfile.open("wb") as err:
                encoder = subprocess.Popen(args,stdin=subprocess.PIPE,stderr=err,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
                done = 0
                try:
                    for entry in entries:
                        sharpen = sharpen_zoom and recover_detail(plan,entry)
                        for frame in range(entry["start"],entry["end"]+1):
                            if cancel is not None and cancel.is_set():
                                raise RenderCancelled()
                            ok,image = capture.read()
                            if not ok:
                                raise RuntimeError(f"Cannot decode source frame {frame}")
                            pixels = compose(image,plan,entry,frame,sharpen=sharpen)
                            encoder.stdin.write(memoryview(pixels).cast("B"))
                            done += 1
                            if progress and (done%8==0 or done==plan["frames"]):
                                progress(done,plan["frames"])
                            if observed and (done%8==0 or done==plan["frames"]) and encoded.is_file():
                                observed(done,plan["frames"],encoded.stat().st_size)
                        if not progress:
                            print(f"Rendered {done}/{plan['frames']} frames",flush=True)
                    encoder.stdin.close()
                    if encoder.wait()!=0:
                        raise RuntimeError(logfile.read_text(errors="replace"))
                except BrokenPipeError as exc:
                    encoder.wait(timeout=10)
                    raise RuntimeError(logfile.read_text(errors="replace")) from exc
                finally:
                    if encoder.poll() is None:
                        encoder.terminate()
                        encoder.wait(timeout=10)
            if cancel is not None and cancel.is_set():
                raise RenderCancelled()
            audio = (["-ss",seconds(plan["first"],fps),"-i",plan["source"]]
                     if plan["audio"] else [])
            color_metadata = ("colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1"
                              if quality!="lossless" else
                              "colour_primaries=1:transfer_characteristics=1:matrix_coefficients=0:video_full_range_flag=1")
            run_ffmpeg(["-loglevel","error","-i",encoded,*audio,"-map","0:v:0",
                *(["-map","1:a:0"] if audio else []),"-t",seconds(plan["frames"],fps),
                "-c:v","copy","-bsf:v","h264_metadata="+color_metadata,
                *audio_options(normalize_audio,audio),"-movflags","+faststart+write_colr",
                "-video_track_timescale",fps.numerator,tmp/"final.mp4"],tmp,cancel)
            if cancel is not None and cancel.is_set():
                raise RenderCancelled()
            (tmp/"final.mp4").replace(output)
            if observed:
                observed(plan["frames"],plan["frames"],output.stat().st_size)
    finally:
        capture.release()
