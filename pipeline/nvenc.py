"""One native FFmpeg graph for NVDEC, exact crop transforms, and NVENC."""
import subprocess

from .geometry import active_rect, framing_boxes, recover_detail
from .media import ff, seconds
from .video_io import render_source

FINISH = "scale=1080:1920:flags=lanczos:param0=4:out_color_matrix=bt709,setsar=1"


def source_boxes(plan,entry,frame):
    x0,y0,_,_ = active_rect(plan,entry)
    return [(x+x0,y+y0,w,h) for x,y,w,h in framing_boxes(plan,entry,frame)]


def crop(rect,name=""):
    x,y,w,h = rect
    return f"crop{name}={w}:{h}:{x}:{y}:exact=1"


def commands(plan,entry,fps,label):
    prior = source_boxes(plan,entry,entry["start"])[0]
    for frame in range(entry["start"]+1,entry["end"]+1):
        rect = source_boxes(plan,entry,frame)[0]
        changes = [f"crop@{label} {key} {value}" for key,value,last in
                   zip(("w","h","x","y"),(*rect[2:],*rect[:2]),(*prior[2:],*prior[:2])) if value!=last]
        if changes:
            # Schedule just before the exact frame PTS to avoid float equality at
            # fractional rates. All commands apply before that frame is cropped.
            yield f"{seconds((frame-entry['start'])-.125,fps)} "+", ".join(changes)+";"
        prior = rect


def filter_entry(plan,entry,frame,source,output,label,sharpen=False,command_path=None):
    boxes = source_boxes(plan,entry,frame)
    tail = (",unsharp=3:3:0.35:3:3:0.0" if sharpen and recover_detail(plan,entry) else "")
    if entry["mode"]=="crop":
        prefix = "" if command_path is None else f"sendcmd=f='{command_path}',"
        return f"{source}{prefix}{crop(boxes[0],'@'+label)},{FINISH}{tail}{output}"
    a,b,t,d = (f"[{label}{suffix}]" for suffix in ("a","b","t","d"))
    if entry["mode"]=="split_stack":
        scale = "scale=1080:960:flags=lanczos:param0=4:out_color_matrix=bt709,setsar=1"
        return (f"{source}split{a}{b};{a}{crop(boxes[0])},{scale}{t};"
                f"{b}{crop(boxes[1])},{scale}{d};{t}{d}vstack{tail}{output}")
    x,y,w,h = active_rect(plan,entry)
    from .geometry import box_rect

    cx,cy,cw,ch = box_rect(w,h,9/16,.5,.5)
    # Blur full-resolution chroma at the same radius as luma before subsampling.
    return (f"{source}split{a}{b};"
            f"{a}{crop((x+cx,y+cy,cw,ch))},scale=136:240:flags=area,format=yuv444p,"
            f"gblur=sigma=6:steps=4,format=yuv420p,"
            f"scale=1080:1920:flags=bilinear:out_color_matrix=bt709,setsar=1{t};"
            f"{b}{crop((x,y,w,h))},scale=1080:1920:force_original_aspect_ratio=decrease:"
            f"force_divisible_by=2:flags=lanczos:param0=4:out_color_matrix=bt709,setsar=1{d};"
            f"{t}{d}overlay=(W-w)/2:(H-h)/2:format=yuv420{tail}{output}")


def graph(plan,entries,fps,folder,sharpen,hardware):
    origin = entries[0]["start"]
    nodes = []
    labels = [f"s{i}" for i in range(len(entries))]
    # Planar chroma preserves channel order when an exact crop begins on an odd X.
    decoding = "scale_cuda=format=yuv420p,hwdownload,format=yuv420p" if hardware else "format=yuv420p"
    if len(entries)>1:
        nodes.append(f"[0:v]{decoding},split={len(entries)}"+"".join(f"[{s}]" for s in labels))
    else:
        nodes.append(f"[0:v]{decoding}[s0]")
    for i,(entry,label) in enumerate(zip(entries,labels)):
        begin,end = entry["start"]-origin,entry["end"]+1-origin
        nodes.append(f"[{label}]trim=start_frame={begin}:end_frame={end},setpts=PTS-STARTPTS[in{i}]")
        command_path = None
        if entry["mode"]=="crop" and entry.get("keyframes") and entry.get("interpolation")!="static":
            events = list(commands(plan,entry,fps,label))
            if events:
                file = folder/f"crop-{i}.txt"
                file.write_text("\n".join(events),encoding="ascii")
                command_path = file.as_posix().replace("'","'\\\\''")
        nodes.append(filter_entry(plan,entry,entry["start"],f"[in{i}]",f"[v{i}]",label,
                                  sharpen,command_path))
    joined = "".join(f"[v{i}]" for i in range(len(entries)))
    nodes.append(f"{joined}concat=n={len(entries)}:v=1:a=0,setpts=N/({fps}*TB),format=nv12[out]")
    file = folder/"filter.txt"
    file.write_text(";\n".join(nodes),encoding="utf-8")
    return file


def encode_native(plan,entries,fps,encoded,cuts,options,sharpen,progress,cancel,total,observed):
    from .render import run_ffmpeg

    folder = encoded.parent
    source,origin = render_source(plan)
    def notify(done):
        if progress:
            progress(min(done,total),total)
        if observed and encoded.is_file():
            observed(min(done,total),total,encoded.stat().st_size)

    for hardware in (True,False):
        script = graph(plan,entries,fps,folder,sharpen,hardware)
        decode = (["-hwaccel","cuda","-hwaccel_output_format","cuda","-extra_hw_frames","16"]
                  if hardware else ["-threads","8"])
        try:
            run_ffmpeg(["-loglevel","error","-filter_complex_threads","5",
                "-ss",seconds(entries[0]["start"]-origin,fps),*decode,"-i",source,
                "-/filter_complex",script,"-map","[out]","-an","-frames:v",total,
                "-c:v","h264_nvenc",*options,"-pix_fmt","nv12","-color_primaries","bt709",
                "-color_trc","bt709","-g","300","-bf","0","-forced-idr","1",
                "-/force_key_frames",cuts,"-fps_mode","cfr","-r",str(fps),
                "-video_track_timescale",fps.numerator,encoded],folder,cancel,notify)
            return "ffmpeg_nvdec_filter_nvenc" if hardware else "ffmpeg_decode_filter_nvenc"
        except RuntimeError as exc:
            if not hardware:
                raise
            print(f"Native NVDEC render failed. Trying the software decoder. {exc}",flush=True)


def preview_nv12(image,plan,entry,frame,sharpen=False):
    graph = "[0:v]format=yuv420p[src];"+filter_entry(plan,entry,frame,"[src]","[out]","still",sharpen)
    matrix = plan.get("source_color_space","bt709")
    matrix = matrix if matrix in {"bt709","smpte170m","bt470bg","smpte240m","bt2020nc"} else "bt709"
    result = ff(["-v","error","-f","rawvideo","-pix_fmt","nv12",
                 "-video_size",f"{plan['width']}x{plan['height']}","-colorspace",matrix,"-i","pipe:0",
                 "-filter_complex",graph,"-map","[out]","-frames:v","1","-pix_fmt","rgb24",
                 "-vcodec","png","-f","image2pipe","pipe:1"],
                input=image.tobytes(),stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    return result.stdout
