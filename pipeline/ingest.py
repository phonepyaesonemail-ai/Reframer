"""Decode one source interval into all the proxies and audio used by v6."""
from fractions import Fraction
import subprocess
from time import perf_counter

from .media import ff, seconds, streams

TAP_W,TAP_H = 160,90


def dimensions(width,height,limit_w,limit_h):
    scale = min(1.,limit_w/width,limit_h/height)
    return max(2,round(width*scale/2)*2),max(2,round(height*scale/2)*2)


def ingest_proxies(source,start,duration,folder):
    info = streams(source)
    video = next(s for s in info if s["codec_type"]=="video")
    audio = next((s for s in info if s["codec_type"]=="audio"),{})
    average = Fraction(video["avg_frame_rate"])
    nominal = Fraction(video["r_frame_rate"])
    if average<=0:
        average = nominal if nominal>0 else Fraction(30)
    vfr = nominal!=average
    fps = Fraction(max(1,min(60,round(average)))) if vfr else average
    first = round(Fraction(str(start))*fps)
    length = video.get("duration")
    listed = str(video.get("nb_frames",""))
    if listed.isdecimal() and not vfr:
        total = int(listed)
    else:
        if not length:
            from .media import duration_seconds

            length = duration_seconds(source)
        total = round(Fraction(str(length))*fps)
    count = total-first
    if duration is not None:
        count = min(count,round(Fraction(str(duration))*fps))
    if count<=0:
        raise ValueError("Empty source interval")

    w,h = video["width"],video["height"]
    edit_w,edit_h = dimensions(w,h,1280,720)
    analysis_w,analysis_h = dimensions(w,h,960,540)
    stop = seconds(count,fps)
    samples = max(1,round(Fraction(count*25,1)/fps))
    began = perf_counter()
    for gpu in (True,False):
        split = "[raw][edit][analysis]"+("[normalized]" if vfr else "")
        resize = "scale_cuda" if gpu else "scale"
        tap = (f"{resize}={TAP_W}:{TAP_H}:format=nv12,hwdownload,format=nv12"
               if gpu else f"scale={TAP_W}:{TAP_H}")
        scale_format = ":format=nv12:passthrough=0" if gpu else ""
        graph = [f"[0:v]fps={fps}:start_time=0:round=near,split={4 if vfr else 3}{split}",
                 f"[raw]{tap},format=rgb24[tap]",
                 f"[edit]{resize}={edit_w}:{edit_h}{scale_format},setsar=1[e]",
                 f"[analysis]fps=25:start_time=0,{resize}={analysis_w}:{analysis_h}{scale_format},setsar=1[a]"]
        if vfr:
            graph.append("[normalized]"+("scale_cuda=format=nv12:passthrough=0," if gpu else "")+"setsar=1[n]")
        args = ["-loglevel","error","-filter_complex_threads","4","-ss",seconds(first,fps)]
        if gpu:
            args.extend(["-hwaccel","cuda","-hwaccel_output_format","cuda","-extra_hw_frames","12"])
        encode = ["-c:v","h264_nvenc","-preset","p1","-rc","vbr","-bf","0",
                  "-color_primaries","bt709","-colorspace","bt709","-color_trc","bt709"]
        args.extend(["-i",source,"-filter_complex",";".join(graph),
                     "-map","[tap]","-frames:v",count,"-f","rawvideo",folder/"frames.rgb",
                     "-map","[e]","-t",stop,*encode,"-cq","21","-g","15","-movflags","+faststart"])
        if audio:
            args.extend(["-map","0:a:0","-c:a","aac","-b:a","128k"])
        args.extend([folder/"edit_proxy.mp4","-map","[a]","-frames:v",samples,
                     *encode,"-cq","18","-g","25",folder/"proxy.mp4"])
        if vfr:
            args.extend(["-map","[n]","-frames:v",count,*encode,"-cq","12","-g","24",
                         folder/"normalized.mp4"])
        if audio:
            args.extend(["-map","0:a:0","-t",stop,"-ac","2","-ar","44100",
                         "-c:a","pcm_s16le",folder/"mix.wav"])
        try:
            ff(args,stderr=subprocess.PIPE)
            break
        except subprocess.CalledProcessError as exc:
            if not gpu:
                raise RuntimeError(exc.stderr.decode(errors="replace")) from exc
            print("NVDEC ingest unavailable. Retrying with one software decode pass.",flush=True)
    actual = (folder/"frames.rgb").stat().st_size//(TAP_W*TAP_H*3)
    if actual<1 or (not vfr and actual!=count):
        raise RuntimeError(f"Ingest decoded {actual} of {count} working frames")
    return dict(version=6,source=str(source),fps=str(fps),working_fps=str(fps),
                source_fps_raw=str(average),vfr_normalized=vfr,
                normalized_video=str(folder/"normalized.mp4") if vfr else None,
                width=w,height=h,first=first,source_frames=total,frames=actual,
                audio=bool(audio),audio_bitrate=int(audio.get("bit_rate") or 0),
                source_color_space=video.get("color_space","bt709" if w>=1280 else "smpte170m"),
                shot_decode="nvdec" if gpu else "cpu_fallback",
                proxy_decode="single_pass",shot_decode_seconds=round(perf_counter()-began,3),
                edit_proxy=str(folder/"edit_proxy.mp4"),proxy_origin=first)
