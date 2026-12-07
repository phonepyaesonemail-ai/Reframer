from contextlib import asynccontextmanager, contextmanager
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Event, Lock, Thread
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Literal
from urllib.parse import urlencode, urlsplit

import cv2
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from pipeline.media import read, save
from pipeline.export_size import estimate, observed_size
from pipeline.geometry import compose, recover_detail
from pipeline.planner import plan as make_plan
from pipeline.qc import apply_tags, audit, timeline_report
from pipeline.render import RenderCancelled, render, run_ffmpeg, validate
from .project import trim_path

DIST = Path("studio_app/dist")
WORK = Path("work")
StyleName = Literal["cinema_balanced","dynamic_action","dialogue_tight","documentary_steady"]


class Pose(BaseModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    zoom: float = Field(ge=1, le=1.4)


class Keyframe(Pose):
    t_norm: float = Field(ge=0, le=1)


class Entry(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: int = Field(ge=0)
    shot_id: int = Field(ge=0)
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    mode: Literal["crop", "blur_fit", "split_stack"]
    source: str = "ai"
    x: float = Field(default=.5, ge=0, le=1)
    y: float = Field(default=.5, ge=0, le=1)
    zoom: float = Field(default=1., ge=1, le=1.4)
    interpolation: Literal["static", "linear", "ease_in_out"] = "static"
    keyframes: list[Keyframe] = []
    top_box: Pose | None = None
    bottom_box: Pose | None = None
    approved: bool = False
    needs_review: bool


class PlanEdit(BaseModel):
    revision: str
    entries: list[Entry]


class Export(BaseModel):
    quality: Literal["mezzanine","high","lossless"] = "mezzanine"
    normalize_audio: bool = False
    sharpen_zoom: bool = False


class TrackObject(BaseModel):
    revision: str
    id: int
    seed_t_norm: float = Field(ge=0,le=1)
    seed_x_norm: float = Field(ge=0,le=1)
    seed_y_norm: float = Field(ge=0,le=1)


class Replan(BaseModel):
    revision: str
    style: StyleName


class MediaResponse(FileResponse):
    chunk_size = 768 * 1024


def revision(plan):
    return sha256(json.dumps(plan,sort_keys=True,separators=(",", ":")).encode()).hexdigest()


@contextmanager
def plan_lock(path):
    """Serialize writes from separate native and LAN server processes."""
    with path.with_suffix(".lock").open("a+b") as stream:
        if os.name=="nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(),msvcrt.LK_LOCK,1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl

            fcntl.flock(stream,fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream,fcntl.LOCK_UN)


class StudioProject:
    def __init__(self, path):
        self.path = Path(path)
        self.work = self.path.parent
        plan = read(self.path)
        self.source = Path(plan["source"])
        self.lock = Lock()
        self.thumb_lock = Lock()
        self.closed = Event()
        self.media = {"proxy":"pending","waveform":"pending"}
        self.workers = []
        self.job = {"state":"idle"}
        self.cancel = Event()
        self.proxy = self.work/"edit_proxy.mp4"
        tracks = next((self.work/f"tracks_v{version}.json" for version in (5,3)
                       if (self.work/f"tracks_v{version}.json").is_file()),None)
        self.tracks = read(tracks) if tracks else None
        self.signals = self.tracks["shots"] if self.tracks else []
        stat = self.source.stat()
        self.fingerprint = {"source":str(self.source),"bytes":stat.st_size,
                            "mtime":stat.st_mtime_ns,"fps":plan["fps"],"proxy_profile":2}

    def background(self, func, *args):
        worker = Thread(target=func,args=args,daemon=True)
        self.workers.append(worker)
        worker.start()

    def prepare(self):
        self.background(self.build_proxy)
        self.background(self.build_waveform)
        if self.tracks and self.tracks.get("version",1)>=5:
            self.background(self.warm_tracking)

    @staticmethod
    def warm_tracking():
        import importlib

        importlib.import_module("pipeline.point_tracker")

    def cached(self, path, stamp):
        return (path.is_file() and stamp.is_file() and read(stamp)==self.fingerprint)

    def build_proxy(self):
        stamp = self.work/"edit_proxy_source.json"
        try:
            if not self.cached(self.proxy,stamp):
                with TemporaryDirectory(dir=self.work) as folder:
                    temp=Path(folder)
                    partial=temp/"edit_proxy.mp4"
                    args=["-loglevel","error","-i",self.source,
                        "-map","0:v:0","-map","0:a:0?",
                        "-vf","scale='min(1280,iw)':'min(720,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1",
                        "-c:v","h264_nvenc","-preset","p1","-rc","vbr","-cq","23","-g","12","-bf","0",
                        "-pix_fmt","yuv420p","-c:a","aac","-b:a","128k","-movflags","+faststart",partial]
                    try:
                        run_ffmpeg([*args[:2],"-hwaccel","cuda",*args[2:]],temp,self.closed)
                    except RuntimeError:
                        run_ffmpeg(args,temp,self.closed)
                    partial.replace(self.proxy)
                    save(stamp,self.fingerprint)
            self.media["proxy"]="ready"
        except (RenderCancelled, RuntimeError, OSError, ValueError) as exc:
            self.media["proxy"]="error"
            self.media["proxy_error"]=str(exc)

    def build_waveform(self):
        import numpy as np

        path = self.work/"waveform.json"
        stamp = self.work/"waveform_source.json"
        try:
            if not self.cached(path,stamp):
                peaks=[]
                if read(self.path)["audio"]:
                    with TemporaryDirectory(dir=self.work) as folder:
                        temp=Path(folder)
                        pcm=temp/"audio.pcm"
                        run_ffmpeg(["-loglevel","error","-i",self.source,"-vn","-ac",1,"-ar",4000,
                                    "-f","s16le",pcm],temp,self.closed)
                        data=np.fromfile(pcm,dtype="<i2").astype(np.int32)
                        if data.size:
                            data=np.pad(data,(0,(-len(data))%160))
                            peaks=np.round(np.abs(data.reshape(-1,160)).max(axis=1)/32768,4).tolist()
                save(path,{"hz":25,"peaks":peaks})
                save(stamp,self.fingerprint)
            self.media["waveform"]="ready"
        except (RenderCancelled, RuntimeError, OSError, ValueError) as exc:
            self.media["waveform"]="error"
            self.media["waveform_error"]=str(exc)

    def start_export(self, options):
        with self.lock:
            if self.job["state"] in {"running","cancelling"}:
                raise HTTPException(409,"An export is already running")
            plan=read(self.path)
            self.cancel=Event()
            prediction = self.estimate(plan,options)
            self.job={"state":"running","percent":0,"fps":0,"eta":None,
                      **options.model_dump(),"estimate":prediction}
            self.background(self.export,plan,options,self.cancel,prediction)
            return dict(self.job)

    def estimate(self,plan,options):
        return estimate(plan,options.quality,options.normalize_audio,options.sharpen_zoom)

    def export(self,plan,options,cancel,prediction):
        begun=perf_counter()
        output=self.work/f"vertical_v{plan['version']}.mp4"
        def progress(done,total):
            fps=done/max(.001,perf_counter()-begun)
            with self.lock:
                self.job.update(percent=min(99.9,100*done/total),fps=round(fps,1),
                                eta=round((total-done)/max(.001,fps)))
        def observed(done,total,size):
            with self.lock:
                self.job["estimate"] = observed_size(prediction,done,total,size)
        try:
            render(plan,output,options.normalize_audio,progress,cancel,options.quality,
                   sharpen_zoom=options.sharpen_zoom,observed=observed)
            size = output.stat().st_size
            status={"state":"complete","percent":100,"eta":0,"output":str(output),
                    "estimate":{**prediction,"bytes":size,"low_bytes":size,"high_bytes":size,
                                "actual_bytes":size}}
        except RenderCancelled:
            status={"state":"cancelled"}
        except Exception as exc:
            status={"state":"failed","error":str(exc)}
        with self.lock:
            self.job.update(status)

    def open_output(self):
        with self.lock:
            if self.job["state"]!="complete":
                raise HTTPException(409,"Complete an export first")
        os.startfile(str(self.work.resolve()))
        return {"opened":True}


def checked_plan(project, expected):
    plan = read(project.path)
    if expected!=revision(plan):
        raise HTTPException(409,"The plan changed in another window. Reload before saving.")
    return plan


def persist(project, previous, new):
    try:
        validate(new)
        json.dumps(new,allow_nan=False)
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc
    save(project.path.with_suffix(".json.bak"),previous)
    save(project.path,new)
    save(project.work/"qc_report.json",timeline_report(new))
    return revision(new)


def preserve_edits(previous, fresh):
    manual = [e for e in previous["entries"]
              if e.get("source")=="manual_ui" or e.get("approved") or e.get("manual_flag")]
    occupied = {e["id"] for e in manual}
    next_id = max(occupied,default=-1)+1
    result = manual.copy()
    index = 0
    for entry in fresh["entries"]:
        first,end = entry["start"],entry["end"]
        while index<len(manual) and manual[index]["end"]<first:
            index += 1
        ranges = []
        for hold in manual[index:]:
            if hold["start"]>end:
                break
            if hold["start"]>first:
                ranges.append((first,hold["start"]-1))
            first = max(first,hold["end"]+1)
        if first<=end:
            ranges.append((first,end))
        for start,stop in ranges:
            new = trim_path(entry,start,stop) if (start,stop)!=(entry["start"],entry["end"]) else entry.copy()
            new["real_cut"] = entry["real_cut"] and start==entry["start"]
            if new["id"] in occupied:
                while next_id in occupied:
                    next_id += 1
                new["id"] = next_id
            occupied.add(new["id"])
            result.append(new)
    return sorted(result,key=lambda e:e["start"])


def create_app(path, *, project=None):
    initial = project or StudioProject(path)
    opened = {initial.work.name:initial}
    access = Lock()

    def project_paths():
        paths = {initial.work.name:initial.path}
        for plan in WORK.glob("*/reframe_plan.json"):
            if plan.resolve().is_relative_to(WORK.resolve()):
                paths.setdefault(plan.parent.name,plan)
        return paths

    def resolve_project(project: str | None = None):
        if project is None:
            return initial
        with access:
            if project not in opened:
                selected = project_paths().get(project)
                if selected is None:
                    raise HTTPException(404,"Project not found")
                try:
                    candidate = StudioProject(selected)
                    if (not candidate.source.resolve().is_relative_to(Path.cwd().resolve())
                            or read(selected).get("version",1)<3):
                        raise ValueError("Unsupported Studio project")
                except (OSError,ValueError,KeyError) as exc:
                    raise HTTPException(422,"Cannot open project") from exc
                opened[project] = candidate
                candidate.prepare()
            return opened[project]

    @asynccontextmanager
    async def lifespan(_):
        initial.prepare()
        try:
            yield
        finally:
            for project in opened.values():
                project.closed.set()
                project.cancel.set()
                for worker in project.workers:
                    worker.join(timeout=3)

    app=FastAPI(lifespan=lifespan)
    app.state.project=initial

    @app.middleware("http")
    async def same_origin(request: Request, call_next):
        origin=request.headers.get("origin")
        if request.method in {"PUT","POST"} and origin and urlsplit(origin).netloc!=request.headers.get("host"):
            return Response(status_code=403)
        return await call_next(request)

    @app.get("/api/projects")
    def projects():
        return [{"id":name,"title":name} for name in sorted(project_paths())]

    @app.get("/api/project")
    def metadata(project: StudioProject = Depends(resolve_project)):
        with project.lock:
            plan=read(project.path)
        original=next((project.work/name for name in ("reframe_plan_style.json","reframe_plan_ai.json")
                       if (project.work/name).is_file()),project.path)
        if read(original).get("style")!=plan.get("style"):
            original=project.work/"reframe_plan_ai.json"
        baseline=read(original)["entries"] if original.is_file() else plan["entries"]
        qc=project.work/"qc_report.json"
        cast={}
        for e in plan["entries"]:
            key=e.get("selected_track")
            sid=e["shot_id"]
            if key and key[0]=="faces" and sid<len(project.signals):
                label=next((d.get("cast_id") for d in project.signals[sid]["faces"]
                            if d["id"]==key[1] and d.get("cast_id")),None)
                if label:
                    cast[e["id"]]=label
        query = urlencode({"project":project.work.name})
        return {"id":project.work.name,"plan":plan,"revision":revision(plan),"baseline":baseline,"cast":cast,
                "fps":float(Fraction(plan["fps"])),"title":project.source.stem,
                "qc":read(qc).get("breakdown",{}) if qc.is_file() else {},
                "waveform_url":f"/api/waveform?{query}","proxy_url":f"/api/media/proxy?{query}","media":dict(project.media)}

    @app.put("/api/plan")
    def update(edit: PlanEdit, project: StudioProject = Depends(resolve_project)):
        with project.lock, plan_lock(project.path):
            previous=checked_plan(project,edit.revision)
            rows=[entry.model_dump(exclude_none=True) for entry in edit.entries]
            ids=set()
            for e in rows:
                if e["id"] in ids:
                    raise HTTPException(422,"Shot IDs must be unique")
                ids.add(e["id"])
                times=[point["t_norm"] for point in e["keyframes"]]
                if times!=sorted(set(times)):
                    raise HTTPException(422,"Keyframe times must be unique and strictly increasing")
                if e["mode"]=="split_stack" and ("top_box" not in e or "bottom_box" not in e):
                    raise HTTPException(422,"Manual split-stack requires both boxes")
                try:
                    apply_tags(e,e.get("qc_flags",[]))
                except ValueError as exc:
                    raise HTTPException(422,str(exc)) from exc
            new={**previous,"entries":rows}
            return {"revision":persist(project,previous,new),"entries":rows}

    @app.post("/api/replan")
    def replan(edit: Replan, project: StudioProject = Depends(resolve_project)):
        started = perf_counter()
        with project.lock, plan_lock(project.path):
            previous = checked_plan(project,edit.revision)
            tracks = project.tracks
            if not tracks or any(previous[k]!=tracks[k] for k in ("first","frames","source")):
                raise HTTPException(409,"The matching analysis cache is missing")
            fresh = make_plan(tracks,edit.style)
            audit(fresh,tracks,repair=False)
            baseline = fresh["entries"]
            fresh["entries"] = preserve_edits(previous,fresh)
            new_revision = persist(project,previous,fresh)
            save(project.work/"reframe_plan_style.json",{**fresh,"entries":baseline})
            return {"revision":new_revision,"plan":fresh,"baseline":baseline,
                    "seconds":round(perf_counter()-started,3)}

    @app.post("/api/shot/track-object")
    def track_object(edit: TrackObject, project: StudioProject = Depends(resolve_project)):
        from pipeline.point_tracker import track_point_in_shot

        plan = checked_plan(project,edit.revision)
        entry = next((e for e in plan["entries"] if e["id"]==edit.id),None)
        if entry is None:
            raise HTTPException(404,"Shot not found")
        source = project.source
        if project.media["proxy"]=="ready":
            source = project.proxy
        try:
            keyframes = track_point_in_shot(source,entry["start"],entry["end"],edit.seed_t_norm,
                                          edit.seed_x_norm,edit.seed_y_norm,geometry=plan,
                                          style=plan.get("style","cinema_balanced"))
        except (RuntimeError,ValueError,OSError) as exc:
            raise HTTPException(422,str(exc)) from exc
        with project.lock, plan_lock(project.path):
            previous = checked_plan(project,edit.revision)
            rows = previous["entries"]
            row = next(e for e in rows if e["id"]==edit.id)
            new_entry = {**row,**{k:keyframes[0][k] for k in ("x","y","zoom")},
                         "mode":"crop","source":"manual_ui","approved":False,
                         "interpolation":"linear","keyframes":keyframes}
            apply_tags(new_entry,[])
            new = {**previous,"entries":[new_entry if e["id"]==edit.id else e for e in rows]}
            return {"revision":persist(project,previous,new),"entry":new_entry,"keyframes":keyframes}

    @app.get("/api/program/{entry_id}/{frame}")
    def program_frame(entry_id: int, frame: int, rev: str, sharpen: bool = False,
                      project: StudioProject = Depends(resolve_project)):
        plan = checked_plan(project,rev)
        entry = next((e for e in plan["entries"] if e["id"]==entry_id and e["start"]<=frame<=e["end"]),None)
        if entry is None:
            raise HTTPException(404,"Program frame not found")
        capture = cv2.VideoCapture(str(project.source))
        try:
            capture.set(cv2.CAP_PROP_POS_FRAMES,frame)
            ok,image = capture.read()
        finally:
            capture.release()
        if not ok:
            raise HTTPException(422,"Cannot decode native program frame")
        pixels = compose(image,plan,entry,frame,sharpen=sharpen and recover_detail(plan,entry))
        return Response(cv2.imencode(".png",pixels,[cv2.IMWRITE_PNG_COMPRESSION,1])[1].tobytes(),
                        media_type="image/png",headers={"Cache-Control":"private, max-age=3600"})

    @app.get("/api/media/status")
    def media_status(project: StudioProject = Depends(resolve_project)):
        return dict(project.media)

    @app.api_route("/api/media/proxy",methods=["GET","HEAD"])
    def media(project: StudioProject = Depends(resolve_project)):
        if project.media["proxy"]!="ready":
            raise HTTPException(503,"Edit proxy is being prepared",headers={"Retry-After":"2"})
        return MediaResponse(project.proxy,media_type="video/mp4")

    @app.get("/api/waveform")
    def waveform(project: StudioProject = Depends(resolve_project)):
        if project.media["waveform"]!="ready":
            raise HTTPException(503,"Waveform is being prepared")
        return FileResponse(project.work/"waveform.json",media_type="application/json")

    @app.get("/api/thumbs/{shot_index}")
    def thumb(shot_index: int, project: StudioProject = Depends(resolve_project)):
        if project.media["proxy"]!="ready":
            raise HTTPException(503,"Edit proxy is being prepared")
        plan=read(project.path)
        entry=next((e for e in plan["entries"] if e["id"]==shot_index),None)
        if entry is None:
            raise HTTPException(404,"Shot not found")
        folder=project.work/"thumbs"
        folder.mkdir(exist_ok=True)
        identity=project.fingerprint["mtime"]
        thumb_path=folder/f"{identity}-{entry['start']}-{entry['end']}.jpg"
        with project.thumb_lock:
            if not thumb_path.is_file():
                capture=cv2.VideoCapture(str(project.proxy))
                try:
                    capture.set(cv2.CAP_PROP_POS_FRAMES,(entry["start"]+entry["end"])//2)
                    ok,frame=capture.read()
                    if not ok:
                        raise HTTPException(422,"Cannot decode thumbnail")
                    thumb_path.write_bytes(cv2.imencode(".jpg",cv2.resize(frame,(160,90),
                                           interpolation=cv2.INTER_AREA))[1].tobytes())
                finally:
                    capture.release()
        return FileResponse(thumb_path,media_type="image/jpeg")

    @app.get("/api/overlay/{shot_id}")
    def overlay(shot_id: int, project: StudioProject = Depends(resolve_project)):
        shots=project.signals
        if not 0<=shot_id<len(shots):
            return []
        shot=shots[shot_id]
        return [d for d in shot["faces"] if d["confidence"]>=.38]

    @app.post("/api/export",status_code=202)
    def export(options: Export, project: StudioProject = Depends(resolve_project)):
        return project.start_export(options)

    @app.get("/api/export/status")
    def export_status(project: StudioProject = Depends(resolve_project)):
        with project.lock:
            return dict(project.job)

    @app.post("/api/export/cancel")
    def cancel(project: StudioProject = Depends(resolve_project)):
        with project.lock:
            if project.job["state"]=="running":
                project.job["state"]="cancelling"
                project.cancel.set()
            return dict(project.job)

    @app.post("/api/os/open-output")
    def open_output(request: Request, project: StudioProject = Depends(resolve_project)):
        if not request.client or request.client.host not in {"127.0.0.1","::1"}:
            raise HTTPException(403,"Open Folder is available on the Studio PC")
        return project.open_output()

    @app.post("/api/export/estimate")
    def export_estimate(options: Export, project: StudioProject = Depends(resolve_project)):
        return project.estimate(read(project.path),options)

    if (DIST/"index.html").is_file():
        app.mount("/",StaticFiles(directory=DIST,html=True),name="studio")
    return app
