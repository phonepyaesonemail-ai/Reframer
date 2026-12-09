"""One native FFmpeg graph for NVDEC, exact crop transforms, and NVENC."""
import subprocess

from .geometry import active_rect, framing_boxes, recover_detail
from .geometry import panel_rect, resolve_panel_frame
from .media import ff, seconds
from .video_io import render_source

FINISH = "scale=1080:1920:flags=lanczos:param0=4:out_color_matrix=bt709,setsar=1"


def source_boxes(plan,entry,frame):
    x0,y0,_,_ = active_rect(plan,entry)
    return [(x+x0,y+y0,w,h) for x,y,w,h in framing_boxes(plan,entry,frame)]


def crop(rect,name=""):
    x,y,w,h = rect
    return f"crop{name}={w}:{h}:{x}:{y}:exact=1"


def crop_commands(start,end,boxes_at,fps,labels):
    prior = boxes_at(start)
    for frame in range(start+1,end+1):
        boxes = boxes_at(frame)
        changes = [f"crop@{label} {key} {value}"
                   for label,rect,previous in zip(labels,boxes,prior)
                   for key,value,last in zip(("w","h","x","y"),(*rect[2:],*rect[:2]),
                                             (*previous[2:],*previous[:2])) if value!=last]
        if changes:
            # Schedule just before the exact frame PTS to avoid float equality at
            # fractional rates. All commands apply before that frame is cropped.
            yield f"{seconds((frame-start)-.125,fps)} "+", ".join(changes)+";"
        prior = boxes


def send_commands(path, events):
    events = list(events)
    if not events:
        return ""
    path.write_text("\n".join(events),encoding="ascii")
    name = path.as_posix().replace("'","'\\\\''")
    return f"sendcmd=f='{name}',"


def filter_entry(plan,entry,frame,source,output,label,sharpen=False,prefix="",*,rgb=False):
    boxes = source_boxes(plan,entry,frame)
    tail = (",unsharp=3:3:0.35:3:3:0.0" if sharpen and recover_detail(plan,entry) else "")
    if entry["mode"]=="crop":
        return f"{source}{prefix}{crop(boxes[0],'@'+label)},{FINISH}{tail}{output}"
    a,b,t,d = (f"[{label}{suffix}]" for suffix in ("a","b","t","d"))
    if entry["mode"]=="split_stack":
        scale = "scale=1080:960:flags=lanczos:param0=4:out_color_matrix=bt709,setsar=1"
        return (f"{source}{prefix}split{a}{b};{a}{crop(boxes[0],'@'+label+'p0')},{scale}{t};"
                f"{b}{crop(boxes[1],'@'+label+'p1')},{scale}{d};{t}{d}vstack{tail}{output}")
    x,y,w,h = active_rect(plan,entry)
    from .geometry import box_rect

    cx,cy,cw,ch = box_rect(w,h,9/16,.5,.5)
    blur_in,blur_out,overlay = ("gbrp","gbrp","gbrp") if rgb else ("yuv444p","yuv420p","yuv420")
    # Blur full-resolution chroma at the same radius as luma before subsampling.
    return (f"{source}split{a}{b};"
            f"{a}{crop((x+cx,y+cy,cw,ch))},scale=136:240:flags=area,format={blur_in},"
            f"gblur=sigma=6:steps=4,format={blur_out},"
            f"scale=1080:1920:flags=bilinear:out_color_matrix=bt709,setsar=1{t};"
            f"{b}{crop((x,y,w,h))},scale=1080:1920:force_original_aspect_ratio=decrease:"
            f"force_divisible_by=2:flags=lanczos:param0=4:out_color_matrix=bt709,setsar=1{d};"
            f"{t}{d}overlay=(W-w)/2:(H-h)/2:format={overlay}{tail}{output}")


def cross_graph(plan,entry,origin,label,fps,folder,sharpen):
    a,b = (entry[k] for k in ("top_panel","bottom_panel"))
    out_count = entry["end"]-entry["start"]+1
    nodes = [f"[{label}]split[{label}0][{label}1]"]
    for i,(key,panel) in enumerate(zip(("top_panel","bottom_panel"),(a,b))):
        start,end = panel["start"],panel["end"]
        name = f"{label}p{i}"
        rect = panel_rect(plan,panel,start)
        dynamic = ""
        if panel.get("keyframes") and panel.get("interpolation")!="static":
            dynamic = send_commands(folder/f"{name}.txt",crop_commands(
                start,end,lambda f:[panel_rect(plan,panel,f)],fps,[name]))
        order = " ".join(str(resolve_panel_frame(entry,key,f)-start)
                         for f in range(entry["start"],entry["end"]+1))
        pad = out_count-(end-start+1)
        nodes.append(f"[{label}{i}]trim=start_frame={start-origin}:end_frame={end-origin+1},"
            f"setpts=PTS-STARTPTS,{dynamic}{crop(rect,'@'+name)},"
            f"scale=1080:960:flags=lanczos:param0=4:out_color_matrix=bt709,setsar=1,"
            f"tpad=stop={pad}:stop_mode=clone,shuffleframes='{order}',setpts=N/({fps}*TB)[{name}]")
    tail = ",unsharp=3:3:0.35:3:3:0.0" if sharpen and recover_detail(plan,entry) else ""
    nodes.append(f"[{label}p0][{label}p1]vstack,drawbox=x=0:y=959:w=iw:h=2:color=0x0B0D12:t=fill{tail}")
    return nodes


def graph(plan,entries,fps,folder,sharpen,hardware,*,rgb=False):
    origin = entries[0]["start"]
    nodes = []
    labels = [f"s{i}" for i in range(len(entries))]
    # Planar chroma preserves channel order when an exact crop begins on an odd X.
    decoding = "scale_cuda=format=yuv420p,hwdownload,format=yuv420p" if hardware else "format=yuv420p"
    if rgb:
        decoding = (decoding+"," if hardware else "")+"scale=in_color_matrix=bt709:out_range=pc,format=gbrp"
    if len(entries)>1:
        nodes.append(f"[0:v]{decoding},split={len(entries)}"+"".join(f"[{s}]" for s in labels))
    else:
        nodes.append(f"[0:v]{decoding}[s0]")
    for i,(entry,label) in enumerate(zip(entries,labels)):
        if entry.get("split_kind")=="cross_shot":
            branch = cross_graph(plan,entry,origin,label,fps,folder,sharpen)
            branch[-1] += f"[v{i}]"
            nodes.extend(branch)
            continue
        begin,end = entry["start"]-origin,entry["end"]+1-origin
        nodes.append(f"[{label}]trim=start_frame={begin}:end_frame={end},setpts=PTS-STARTPTS[in{i}]")
        cameras = []
        if entry["mode"]=="crop":
            cameras = [(label,entry)]
        elif entry["mode"]=="split_stack":
            cameras = [(f"{label}p{index}",entry.get(key) or {})
                       for index,key in enumerate(("top_box","bottom_box"))]
        dynamic = ""
        if any(camera.get("keyframes") and camera.get("interpolation")!="static" for _,camera in cameras):
            dynamic = send_commands(folder/f"crop-{i}.txt",crop_commands(
                entry["start"],entry["end"],lambda f:source_boxes(plan,entry,f),fps,[name for name,_ in cameras]))
        nodes.append(filter_entry(plan,entry,entry["start"],f"[in{i}]",f"[v{i}]",label,
                                  sharpen,dynamic,rgb=rgb))
    joined = "".join(f"[v{i}]" for i in range(len(entries)))
    pix_fmt = "gbrp" if rgb else "nv12"
    nodes.append(f"{joined}concat=n={len(entries)}:v=1:a=0,setpts=N/({fps}*TB),format={pix_fmt}[out]")
    file = folder/"filter.txt"
    file.write_text(";\n".join(nodes),encoding="utf-8")
    return file


def encode_native(plan,entries,fps,encoded,cuts,options,sharpen,progress,cancel,total,observed,*,rgb=False):
    from .render import run_ffmpeg

    folder = encoded.parent
    source,origin = render_source(plan)
    def notify(done):
        if progress:
            progress(min(done,total),total)
        if observed and encoded.is_file():
            observed(min(done,total),total,encoded.stat().st_size)

    configurations = (True,False) if not (plan["width"]%2 or plan["height"]%2) else (False,)
    pix_fmt = "gbrp" if rgb else "nv12"
    for hardware in configurations:
        script = graph(plan,entries,fps,folder,sharpen,hardware,rgb=rgb)
        decode = (["-hwaccel","cuda","-hwaccel_output_format","cuda","-extra_hw_frames","16"]
                  if hardware else ["-threads","8"])
        try:
            run_ffmpeg(["-loglevel","error","-filter_complex_threads","5",
                "-ss",seconds(entries[0]["start"]-origin,fps),*decode,"-i",source,
                "-/filter_complex",script,"-map","[out]","-an","-frames:v",total,
                "-c:v","h264_nvenc",*options,"-pix_fmt",pix_fmt,"-color_primaries","bt709",
                "-color_trc","bt709","-g","300","-bf","0","-forced-idr","1",
                "-/force_key_frames",cuts,"-fps_mode","cfr","-r",str(fps),
                "-video_track_timescale",fps.numerator,encoded],folder,cancel,notify,stall_timeout=60)
            backend = "ffmpeg_nvdec_filter_nvenc" if hardware else "ffmpeg_decode_filter_nvenc"
            return backend+"_rgb" if rgb else backend
        except RuntimeError as exc:
            if not hardware:
                raise
            print(f"Native NVDEC render failed. Trying the software decoder. {exc}",flush=True)


def preview_cross_nv12(read_frame,plan,entry,frame,sharpen=False):
    graph = ["[0:v]format=yuv420p,split[a][b]"]
    raw = []
    for i,key in enumerate(("top_panel","bottom_panel")):
        f = resolve_panel_frame(entry,key,frame)
        raw.append(read_frame(f).tobytes())
        rect = panel_rect(plan,entry[key],f)
        label = "ab"[i]
        graph.append(f"[{label}]trim=start_frame={i}:end_frame={i+1},setpts=PTS-STARTPTS,{crop(rect)},"
                     f"scale=1080:960:flags=lanczos:param0=4:out_color_matrix=bt709,setsar=1[p{i}]")
    tail = ",unsharp=3:3:0.35:3:3:0.0" if sharpen and recover_detail(plan,entry) else ""
    graph.append(f"[p0][p1]vstack,drawbox=x=0:y=959:w=iw:h=2:color=0x0B0D12:t=fill{tail}[out]")
    return preview_bytes(b"".join(raw),plan,";".join(graph))


def preview_nv12(image,plan,entry,frame,sharpen=False):
    graph = "[0:v]format=yuv420p[src];"+filter_entry(plan,entry,frame,"[src]","[out]","still",sharpen)
    return preview_bytes(image.tobytes(),plan,graph)


def preview_bytes(raw,plan,graph):
    matrix = plan.get("source_color_space","bt709")
    matrix = matrix if matrix in {"bt709","smpte170m","bt470bg","smpte240m","bt2020nc"} else "bt709"
    result = ff(["-v","error","-f","rawvideo","-pix_fmt","nv12",
                 "-video_size",f"{plan['width']}x{plan['height']}","-colorspace",matrix,"-i","pipe:0",
                 "-filter_complex",graph,"-map","[out]","-frames:v","1","-pix_fmt","rgb24",
                 "-vcodec","png","-f","image2pipe","pipe:1"],
                input=raw,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    return result.stdout
