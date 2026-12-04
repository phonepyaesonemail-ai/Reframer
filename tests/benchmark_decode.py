import re
import subprocess
from pathlib import Path
from time import perf_counter

from pipeline.media import read,save,tool


def main():
    work=Path("work/test_15m")
    p=read(work/"reframe_plan.json")
    width,height,active,top=(p[k] for k in ("width","height","active_h","active_y"))
    h=max(28,2*round(14*height/active))
    y=min(h-28,2*round(top*h/height/2))
    routes={
        "cpu":([],f"crop={width}:{active}:0:{top},scale=48:27"),
        "nvdec":(["-hwaccel","cuda","-hwaccel_output_format","cuda"],
                 f"scale_cuda=48:{h}:format=nv12,hwdownload,format=nv12,crop=48:28:0:{y},scale=48:27")
    }
    result={}
    for mode,(decoder,filters) in routes.items():
        start=perf_counter()
        command=[tool("ffmpeg"),"-nostdin","-hide_banner","-benchmark",*decoder,"-i",p["source"],
                 "-an","-frames:v",str(p["frames"]),"-vf",filters,"-pix_fmt","rgb24",
                 "-fps_mode","passthrough","-c:v","rawvideo","-f","null","-"]
        run=subprocess.run(command,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,check=True)
        times=re.findall(rb"utime=([\d.]+)s stime=([\d.]+)s rtime=([\d.]+)s",run.stderr)
        user,kernel,wall=map(float,times[-1])
        result[mode]={"wall_seconds":round(perf_counter()-start,3),
                      "ffmpeg_seconds":wall,"cpu_seconds":round(user+kernel,3)}
    save(work/"nvdec_benchmark_v3.json",result)
    print(result,flush=True)


if __name__=="__main__":
    main()
