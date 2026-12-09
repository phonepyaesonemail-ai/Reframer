from fractions import Fraction
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

from .media import seconds, tool
from .timeline import frame_count, source_spans

PRESETS = {"mezzanine": 18, "high": 15, "lossless": None}


def export_filename(value):
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]',"_",value.strip().rstrip(" ."))
    if stem.casefold().endswith(".mp4"):
        stem = stem[:-4]
    stem = stem.strip(" .")
    if not stem:
        raise ValueError("Enter a filename for the MP4.")
    stem = stem.encode("utf-16-le")[:360].decode("utf-16-le","ignore").rstrip(" .")
    if re.fullmatch(r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³]",
                    stem.split(".")[0].rstrip(),re.I):
        stem = "_"+stem
    return stem+".mp4"


def export_target(folder,name):
    return next((path for path in folder.iterdir() if path.name.casefold()==name.casefold()),folder/name)


def suggest_export_filename(folder,source,quality):
    # Leave space for the preset and sequence so a suggested name survives
    # the same Windows length limit when the UI later submits that name.
    stem = source.stem.encode("utf-16-le")[:280].decode("utf-16-le","ignore")
    prefix = export_filename(stem+"_"+quality)[:-4]
    pattern = re.compile(re.escape(prefix)+r"_v([0-9]{1,12})\.mp4",re.I)
    versions = [int(match[1]) for path in folder.iterdir() if (match := pattern.fullmatch(path.name))]
    return f"{prefix}_v{max(versions,default=0)+1:02d}.mp4"


def publish_export(final,output,overwrite):
    try:
        if overwrite:
            final.replace(output)
        elif os.name=="nt":
            final.rename(output)
        else:
            os.link(final,output)
    except FileExistsError as exc:
        raise FileExistsError(f"{output.name} already exists. Choose another filename or confirm overwrite.") from exc


def video_options(preset):
    if preset == "lossless":
        return ["-preset","p1","-tune","lossless","-rc","constqp","-qp","0",
                "-profile:v","high444p","-pix_fmt","gbrp","-color_range","pc","-colorspace","0"]
    return ["-preset","p6","-rc","vbr","-cq",str(PRESETS[preset]),"-pix_fmt","yuv420p",
            "-colorspace","bt709"]


def validate(plan, *, allow_empty=False):
    entries = plan["entries"]
    fps = Fraction(plan["fps"])
    expected = plan["first"]
    stop = expected+plan["frames"]
    studio = plan.get("version",1)>=3
    for entry in entries:
        start,end = entry["start"],entry["end"]
        if start<expected or end<start or end>=stop or (not studio and start!=expected):
            raise ValueError(f"Invalid frame range in entry {entry['id']}")
        expected = end+1
        if studio and entry["mode"]=="split_stack":
            from .qc import validate_split_stack
            from .schemas import PlanEntry
            if plan.get("version",1)>=6:
                PlanEntry.model_validate(entry)
            if "top_box" in entry or entry.get("split_kind")=="cross_shot":
                validate_split_stack(entry,plan)
    if not entries and not allow_empty:
        raise ValueError("Add at least one shot before exporting")
    if not studio and expected!=stop:
        raise ValueError("Plan does not cover the requested source frames")
    return entries, fps


def run_ffmpeg(args, tmp, cancel, on_frame=None, *, stall_timeout=None):
    stats=tmp/"progress.txt"
    log=tmp/"ffmpeg.log"
    stats.unlink(missing_ok=True)
    with log.open("wb") as errors:
        process=subprocess.Popen([tool("ffmpeg"),"-nostdin","-hide_banner","-y",
                                  "-progress",str(stats),"-stats_period","0.25",*map(str,args)],
                                 stdout=subprocess.DEVNULL,stderr=errors,
                                 creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
        try:
            last,updated = -1,monotonic()
            while process.poll() is None:
                if cancel is not None and cancel.is_set():
                    raise RenderCancelled()
                if (on_frame or stall_timeout) and stats.is_file():
                    with stats.open("rb") as stream:
                        stream.seek(max(0,stats.stat().st_size-4096))
                        rows=stream.read().splitlines()
                    frames=[int(r[6:]) for r in rows if r.startswith(b"frame=") and r[6:].strip().isdigit()]
                    if frames and frames[-1]>last:
                        last,updated=frames[-1],monotonic()
                        if on_frame:
                            on_frame(last)
                if stall_timeout and monotonic()-updated>stall_timeout:
                    raise RuntimeError(f"FFmpeg stopped advancing after {max(0,last)} frames. "+
                                       log.read_text(errors="replace")[-4000:])
                try:
                    process.wait(timeout=.12)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    if process.returncode:
        raise RuntimeError(log.read_text(errors="replace"))
    if on_frame is not None and stats.is_file():
        rows=stats.read_bytes().splitlines()
        frames=[int(r[6:]) for r in rows if r.startswith(b"frame=") and r[6:].strip().isdigit()]
        if frames and frames[-1]>last:
            on_frame(frames[-1])
    stats.unlink(missing_ok=True)


class RenderCancelled(Exception):
    pass


def audio_options(normalize, audio):
    if normalize and audio:
        return ["-af","loudnorm=I=-16:TP=-1.5:LRA=11","-ar","48000","-c:a","aac","-b:a","192k"]
    return ["-c:a","copy"]


def mux_audio(plan, fps, tmp, normalize, trimmed):
    if not plan["audio"]:
        return [],[]
    if not trimmed:
        return (["-ss",seconds(plan["first"],fps),"-i",plan["source"]],
                ["-map","1:a:0",*audio_options(normalize,True)])
    spans = source_spans(plan["entries"])
    labels = [f"a{i}" for i in range(len(spans))]
    graph = []
    if len(spans)>1:
        graph.append(f"[1:a:0]asplit={len(spans)}"+"".join(f"[{label}]" for label in labels))
    for i,(start,stop) in enumerate(spans):
        label = labels[i] if len(spans)>1 else "1:a:0"
        graph.append(f"[{label}]atrim=start={seconds(start,fps)}:end={seconds(stop,fps)},"
                     f"asetpts=PTS-STARTPTS[p{i}]")
    joined = "".join(f"[p{i}]" for i in range(len(spans)))
    graph.append(joined+f"concat=n={len(spans)}:v=0:a=1"+
                 (",loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000" if normalize else "")+"[a]")
    script = tmp/"audio.txt"
    script.write_text(";\n".join(graph),encoding="ascii")
    return ["-i",plan["source"]],["-/filter_complex",script,"-map","[a]","-c:a","aac","-b:a","192k"]


def render_rgb(plan,entries,fps,encoded,cuts,quality,sharpen_zoom,progress,cancel,total,observed):
    from .geometry import composed_frame, recover_detail
    from .video_io import FrameReader, render_source

    source,origin = render_source(plan)
    tmp = encoded.parent
    with FrameReader(source) as capture:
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
                        pixels = composed_frame(lambda f:capture.read(f-origin),plan,entry,frame,sharpen=sharpen)
                        encoder.stdin.write(memoryview(pixels).cast("B"))
                        done += 1
                        if progress and (done%8==0 or done==total):
                            progress(done,total)
                        if observed and (done%8==0 or done==total) and encoded.is_file():
                            observed(done,total,encoded.stat().st_size)
                    if not progress:
                        print(f"Rendered {done}/{total} frames",flush=True)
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
    return "ffmpeg_rgb_nvenc"


def render(plan,output,normalize_audio=False,progress=None,cancel=None,quality="mezzanine",
           *, sharpen_zoom=False, observed=None, overwrite=True):
    if quality not in PRESETS:
        raise ValueError(f"Unknown quality preset: {quality}")
    entries,fps = validate(plan)
    if plan.get("version",1)<3:
        raise ValueError("Render requires a Studio plan from v3 or later")
    if not overwrite and os.path.lexists(output):
        raise FileExistsError(f"{output.name} already exists. Choose another filename or confirm overwrite.")
    total = frame_count(plan)
    with TemporaryDirectory(dir=output.parent) as directory:
        tmp = Path(directory)
        cuts = tmp/"cuts.txt"
        cuts_at = []
        offset = 0
        for entry in entries:
            cuts_at.append(seconds(offset,fps))
            offset += entry["end"]-entry["start"]+1
        cuts.write_text(",".join(cuts_at),encoding="ascii")
        encoded = tmp/"video.mp4"
        if quality=="lossless" or plan.get("version",1)>=6 and not (plan["width"]%2 or plan["height"]%2):
            from .nvenc import encode_native

            backend = encode_native(plan,entries,fps,encoded,cuts,video_options(quality),sharpen_zoom,
                                    progress,cancel,total,observed,rgb=quality=="lossless")
        else:
            backend = render_rgb(plan,entries,fps,encoded,cuts,quality,sharpen_zoom,progress,
                                 cancel,total,observed)
        if cancel is not None and cancel.is_set():
            raise RenderCancelled()
        audio_input,audio_mapping = mux_audio(plan,fps,tmp,normalize_audio,total!=plan["frames"])
        color_metadata = ("colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1"
                          if quality!="lossless" else
                          "colour_primaries=1:transfer_characteristics=1:matrix_coefficients=0:video_full_range_flag=1")
        run_ffmpeg(["-loglevel","error","-i",encoded,*audio_input,"-map","0:v:0",
            *audio_mapping,"-t",seconds(total,fps),"-c:v","copy","-bsf:v","h264_metadata="+color_metadata,
            "-movflags","+write_colr" if quality=="lossless" else "+faststart+write_colr",
            "-video_track_timescale",fps.numerator,tmp/"final.mp4"],tmp,cancel)
        if cancel is not None and cancel.is_set():
            raise RenderCancelled()
        publish_export(tmp/"final.mp4",output,overwrite)
        if observed:
            observed(total,total,output.stat().st_size)
    return backend
