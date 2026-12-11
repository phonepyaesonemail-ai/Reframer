from contextlib import asynccontextmanager, contextmanager
from fractions import Fraction
from hashlib import sha256
from html import escape
import json
import os
from pathlib import Path
import subprocess
from threading import Event, Lock, Thread
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Literal
from urllib.parse import urlencode, urlsplit
from urllib.error import URLError

import cv2
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictBool, ValidationError

from pipeline.ai_editor import EditUnavailable, HandoffClickTrack, ResidentEditor, execute, fast_path, story_frame
from pipeline.gpu_check import EXPORT_FREE_MIB, TRACKING_FREE_MIB, HardwareError, gpu_stage, preflight
from pipeline.media import gpu_samples, peak_device, read, save
from pipeline.export_size import estimate, observed_size
from pipeline.geometry import compose, recover_detail
from pipeline.planner import plan as make_plan
from pipeline.qc import apply_tags, audit, timeline_report, validate_split_stack
from pipeline.render import (RenderCancelled, export_filename, export_target, render, run_ffmpeg,
                             suggest_export_filename, validate)
from pipeline.schemas import PlanEntry, QCReport, Style, load_tracks, plan_contract
from pipeline.timeline import source_spans
from pipeline.video_io import FrameReader, render_source
from .framing import preview_choices
from .project import trim_path
from .tracker_worker import TrackerWorker

DIST = Path("studio_app/dist")
WORK = Path("work")


class PlanEdit(BaseModel):
    revision: str
    entries: list[PlanEntry]


Quality = Literal["mezzanine","high","lossless"]


class Export(BaseModel):
    quality: Quality = "mezzanine"
    normalize_audio: bool = False
    sharpen_zoom: bool = False
    filename: str | None = Field(default=None,max_length=512)
    overwrite: StrictBool = False


class TrackObject(BaseModel):
    revision: str
    id: int
    seed_t_norm: float = Field(ge=0,le=1)
    seed_x_norm: float = Field(ge=0,le=1)
    seed_y_norm: float = Field(ge=0,le=1)


class Replan(BaseModel):
    revision: str
    style: Style


class AIEdit(BaseModel):
    revision: str
    id: int
    frame: int
    prompt: str = Field(min_length=1,max_length=600)
    panel: Literal[0,1] = 0
    request_id: str | None = Field(default=None,max_length=80)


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


class StudioGPUManager:
    def __init__(self):
        self.lock = Lock()
        self.tracker = TrackerWorker()
        self.editor = ResidentEditor(self.lock)

    @contextmanager
    def encoding(self, stage):
        self.editor.close()
        try:
            self.tracker.begin_export()
            with gpu_stage(stage,EXPORT_FREE_MIB):
                yield
        finally:
            self.tracker.end_export()

    def close(self):
        with self.lock:
            self.editor.close()
            self.tracker.close()


class StudioProject:
    def __init__(self, path):
        self.path = Path(path)
        self.work = self.path.parent
        plan = read(self.path)
        self.source = Path(plan["source"])
        self.lock = Lock()
        self.thumb_lock = Lock()
        self.read_lock = Lock()
        self.readers = {}
        self.gpu = None
        self.ai_phases = {}
        self.closed = Event()
        self.media = {"proxy":"pending","waveform":"pending"}
        self.workers = []
        self.job = {"state":"idle"}
        self.cancel = Event()
        proxy = Path(plan["edit_proxy"]) if plan.get("edit_proxy") else None
        self.proxy = proxy if proxy and proxy.is_file() else self.work/"edit_proxy.mp4"
        self.proxy_origin = plan.get("proxy_origin",0) if proxy==self.proxy else 0
        self.media["frame_origin"] = self.proxy_origin
        if proxy==self.proxy:
            self.media["proxy"] = "ready"
        self.tracks = load_tracks(self.work)
        self.signals = self.tracks["shots"] if self.tracks else []
        stat = self.source.stat()
        self.fingerprint = {"source":str(self.source),"bytes":stat.st_size,
                            "mtime":stat.st_mtime_ns,"fps":plan["fps"],"proxy_profile":2}

    def background(self, func, *args):
        worker = Thread(target=func,args=args,daemon=True)
        self.workers.append(worker)
        worker.start()

    def prepare(self):
        if self.media["proxy"]=="ready":
            self.background(self.prepare_thumbnails)
        else:
            self.background(self.build_proxy)
        self.background(self.build_waveform)
        if self.tracks and self.tracks.get("version",1)>=5:
            def warm():
                with self.gpu.lock:
                    if self.closed.is_set() or self.gpu.editor.server:
                        return
                    try:
                        with gpu_stage("Studio tracking",TRACKING_FREE_MIB):
                            future = self.gpu.tracker.warm()
                            if future:
                                future.result()
                    except HardwareError as exc:
                        self.media["tracking_error"] = str(exc)
            self.background(warm)

    def read_frame(self,path,frame,kind,*,pixel_format="bgr24"):
        with self.read_lock:
            current,reader = self.readers.get(kind,(None,None))
            if current!=path:
                if reader:
                    reader.close()
                reader = FrameReader(path,cache=8 if kind=="program" else 24,pixel_format=pixel_format)
                self.readers[kind]=(path,reader)
            return reader.read(frame)

    def close_readers(self):
        with self.read_lock:
            for _,reader in self.readers.values():
                reader.close()
            self.readers.clear()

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
                    with self.gpu.lock,self.gpu.encoding("Studio NVENC preview"):
                        try:
                            run_ffmpeg([*args[:2],"-hwaccel","cuda",*args[2:]],temp,self.closed)
                        except RuntimeError:
                            run_ffmpeg(args,temp,self.closed)
                    partial.replace(self.proxy)
                    save(stamp,self.fingerprint)
            self.media["proxy"]="ready"
            self.prepare_thumbnails()
        except (RenderCancelled, RuntimeError, OSError, ValueError) as exc:
            self.media["proxy"]="error"
            self.media["proxy_error"]=str(exc)

    def thumbnail(self, entry):
        folder = self.work/"thumbs"
        folder.mkdir(exist_ok=True)
        start,end = entry["start"],entry["end"]
        path = folder/f"{self.fingerprint['mtime']}-{self.proxy_origin}-{start}-{end}.jpg"
        with self.thumb_lock:
            if not path.is_file():
                frame = self.read_frame(self.proxy,(start+end)//2-self.proxy_origin,"thumb")
                pixels = cv2.resize(frame,(160,90),interpolation=cv2.INTER_AREA)
                path.write_bytes(cv2.imencode(".jpg",pixels)[1].tobytes())
        return path

    def prepare_thumbnails(self):
        for entry in read(self.path)["entries"]:
            if self.closed.is_set():
                break
            try:
                self.thumbnail(entry)
            except (RuntimeError,ValueError,OSError):
                break

    def build_waveform(self):
        import numpy as np

        path = self.work/"waveform.json"
        stamp = self.work/"waveform_source.json"
        try:
            plan = read(self.path)
            if self.tracks and self.proxy_origin==plan["first"] and plan.get("edit_proxy"):
                peaks = self.tracks.get("waveform",{"hz":20,"peaks":[]})
                save(path,{**peaks,"first":self.proxy_origin})
                self.media["waveform"]="ready"
                return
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

    def export_name(self,quality,filename=None):
        suggested = suggest_export_filename(self.work,self.source,quality)
        name = export_filename(filename) if filename is not None else suggested
        output = export_target(self.work,name)
        return output, suggested

    def start_export(self, options):
        with self.lock:
            if self.job["state"] in {"running","cancelling"}:
                raise HTTPException(409,"An export is already running")
            plan=read(self.path)
            try:
                validate(plan)
                output,_ = self.export_name(options.quality,options.filename)
            except ValueError as exc:
                raise HTTPException(422,str(exc)) from exc
            if output.is_dir() or output.is_symlink():
                raise HTTPException(409,"Choose a filename that does not point to a folder or link.")
            if output.exists() and not options.overwrite:
                raise HTTPException(409,f"{output.name} already exists. Choose Next Version or confirm overwrite.")
            self.cancel=Event()
            prediction = self.estimate(plan,options)
            self.job={"state":"running","percent":0,"fps":0,"eta":None,
                      **options.model_dump(),"filename":output.name,"estimate":prediction,"revision":revision(plan)}
            self.background(self.export,plan,options,self.cancel,prediction,output)
            return dict(self.job)

    def estimate(self,plan,options):
        return estimate(plan,options.quality,options.normalize_audio,options.sharpen_zoom)

    def export(self,plan,options,cancel,prediction,output):
        begun=perf_counter()
        def progress(done,total):
            fps=done/max(.001,perf_counter()-begun)
            with self.lock:
                self.job.update(percent=min(99.9,100*done/total),fps=round(fps,1),
                                eta=round((total-done)/max(.001,fps)))
        def observed(done,total,size):
            with self.lock:
                self.job["estimate"] = observed_size(prediction,done,total,size)
        try:
            while not self.gpu.lock.acquire(timeout=.10):
                if cancel.is_set():
                    raise RenderCancelled()
            try:
                if cancel.is_set():
                    raise RenderCancelled()
                with self.gpu.encoding("Studio NVENC export"):
                    if cancel.is_set():
                        raise RenderCancelled()
                    with gpu_samples(self.work,filename="studio_export_gpu.csv"):
                        backend = render(plan,output,options.normalize_audio,progress,cancel,options.quality,
                                         sharpen_zoom=options.sharpen_zoom,observed=observed,
                                         overwrite=options.overwrite)
            finally:
                self.gpu.lock.release()
            size = output.stat().st_size
            status={"state":"complete","percent":100,"eta":0,"backend":backend,
                    "output":str(output.absolute()),
                    "peak_device_mib":peak_device(self.work,filename="studio_export_gpu.csv"),
                    "seconds":round(perf_counter()-begun,3),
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
            output = self.job["output"]
        if not Path(output).is_file():
            raise HTTPException(404,"The completed export is no longer in its saved location.")
        try:
            subprocess.Popen(["explorer.exe","/select,",output])
        except OSError as exc:
            raise HTTPException(500,"Windows Explorer could not reveal the export.") from exc
        return {"opened":True}


def baseline_plan(project, plan):
    for name in ("reframe_plan_style.json","reframe_plan_ai.json"):
        path = project.work/name
        if path.is_file():
            saved = read(path)
            if all(saved.get(k)==plan.get(k) for k in ("style","source","first","frames")):
                return saved
    return plan


def checked_plan(project, expected):
    plan = read(project.path)
    if expected!=revision(plan):
        raise HTTPException(409,"The plan changed in another window. Reload before saving.")
    return plan


def persist(project, previous, new):
    try:
        validate(new,allow_empty=True)
        plan_contract(new)
        json.dumps(new,allow_nan=False)
    except ValueError as exc:
        raise HTTPException(422,str(exc)) from exc
    save(project.path.with_suffix(".json.bak"),previous)
    save(project.path,new)
    save(project.work/"qc_report.json",QCReport.model_validate(timeline_report(new)).model_dump(mode="json"))
    return revision(new)


def preserve_edits(previous, fresh):
    manual = []
    sequential = [part for e in fresh["entries"] for part in (e.get("merged_from_entries") or [e])]
    for entry in previous["entries"]:
        if not (entry.get("source")=="manual_ui" or entry.get("approved") or entry.get("manual_flag")):
            continue
        row = dict(entry)
        if row.get("source")=="manual_ui" or row.get("split_kind")=="cross_shot":
            manual.append(row)
            continue
        if fresh["entries"]:
            matched = max(sequential,key=lambda e:
                          min(e["end"],row["end"])-max(e["start"],row["start"]))
            row.update(shot_id=matched["shot_id"],scene_id=matched.get("scene_id",0))
            for field in ("narrative_beat","framing_rationale","risk_note"):
                row.setdefault(field,matched.get(field))
            if matched.get("editorial_decision"):
                row.setdefault("editorial_decision",dict(matched["editorial_decision"]))
            graph = fresh.get("scene_graph",{})
            nodes = graph.get("nodes",[])
            node = nodes[row["shot_id"]] if row["shot_id"]<len(nodes) else {}
            blocked_target = any(row.get("selected_track")==[s["kind"],s["id"]]
                                 and s["is_ots_occluder"] for s in node.get("subjects",[]))
            if row["mode"]=="crop" and blocked_target and node.get("primary"):
                front = node["primary"]
                row.update(x=front["x"],y=.5,zoom=1.,interpolation="static",keyframes=[],
                           selected_track=[front["kind"],front["id"]],approved=False,
                           qc_flags=["OTS_TARGET_REPAIRED"])
                row["framing_rationale"] = f"Hold the front-facing subject at x={front['x']:.2f} through the reverse angle."
            if row.get("split_kind")!="cross_shot":
                try:
                    validate_split_stack(row,fresh)
                except ValueError as exc:
                    # Preserve the original in the edit backup. Keep its cut boundaries.
                    row.update(mode="crop",selected_track=matched.get("selected_track"),x=matched.get("x",.5),
                               y=matched.get("y",.5),zoom=1.,keyframes=[],interpolation="static",approved=False,
                               manual_flag=True,risk_note=str(exc))
                    row.pop("top_box",None)
                    row.pop("bottom_box",None)
        manual.append(row)
    occupied = {e["id"] for e in manual}
    next_id = max(occupied,default=-1)+1
    result = manual.copy()
    blocked = manual.copy()
    cursor = previous["first"]
    for start,stop in source_spans(previous["entries"]):
        if cursor<start:
            blocked.append({"start":cursor,"end":start-1})
        cursor = stop
    stop = previous["first"]+previous["frames"]
    if cursor<stop:
        blocked.append({"start":cursor,"end":stop-1})
    blocked.sort(key=lambda e:e["start"])
    index = 0
    compatible = []
    for entry in fresh["entries"]:
        overlap = any(e["end"]>=entry["start"] and e["start"]<=entry["end"] for e in blocked)
        compatible.extend(entry["merged_from_entries"] if overlap and entry.get("split_kind")=="cross_shot" else [entry])
    for entry in compatible:
        first,end = entry["start"],entry["end"]
        while index<len(blocked) and blocked[index]["end"]<first:
            index += 1
        ranges = []
        for j in range(index,len(blocked)):
            hold = blocked[j]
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
    try:
        preflight("Studio startup")
    except HardwareError as exc:
        message = str(exc)
        print(message,flush=True)
        app = FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
        app.state.hardware_error = message

        @app.api_route("/{path:path}",methods=["GET","POST","PUT","PATCH","DELETE","HEAD"])
        async def hardware_error(path: str):
            if path.startswith("api/"):
                return JSONResponse({"detail":message},status_code=503)
            return HTMLResponse(f"""<!doctype html><html lang="en"><meta charset="utf-8">
                <meta name="viewport" content="width=device-width,initial-scale=1">
                <title>Reframer Studio Hardware Requirements</title>
                <style>body{{background:#0b0d12;color:#f1f4fa;font:16px system-ui;margin:4rem auto;
                max-width:44rem;padding:0 1.5rem}}p{{white-space:pre-line;line-height:1.6}}</style>
                <main role="alert"><h1>Studio hardware requirements</h1>
                <p>{escape(message)}</p></main></html>""",status_code=503)

        return app

    initial = project or StudioProject(path)
    gpu = StudioGPUManager()
    initial.gpu = gpu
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
                candidate.gpu = gpu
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
                project.close_readers()
            gpu.close()

    app=FastAPI(lifespan=lifespan)
    app.state.hardware_error=None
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
        baseline=baseline_plan(project,plan)["entries"]
        qc=project.work/"qc_report.json"
        cast={}
        cast_by_track = {
            shot["shot_id"]: {d["id"]: d["cast_id"] for d in shot["faces"] if d.get("cast_id")}
            for shot in project.signals
        }
        for e in plan["entries"]:
            key=e.get("selected_track")
            sid=e["shot_id"]
            if key and key[0]=="faces" and sid<len(project.signals):
                label=cast_by_track.get(sid, {}).get(key[1])
                if label:
                    cast[e["id"]]=label
        query = urlencode({"project":project.work.name})
        return {"id":project.work.name,"plan":plan,"revision":revision(plan),"baseline":baseline,"cast":cast,
                "cast_by_track":cast_by_track,
                "fps":float(Fraction(plan["fps"])),"title":project.source.stem,
                "qc":read(qc).get("breakdown",{}) if qc.is_file() else {},
                "waveform_url":f"/api/waveform?{query}","proxy_url":f"/api/media/proxy?{query}","media":dict(project.media)}

    @app.put("/api/plan")
    def update(edit: PlanEdit, project: StudioProject = Depends(resolve_project)):
        with project.lock, plan_lock(project.path):
            previous=checked_plan(project,edit.revision)
            rows=[entry.model_dump(mode="json",exclude_unset=True) for entry in edit.entries]
            ids=set()
            for e in rows:
                if e["id"] in ids:
                    raise HTTPException(422,"Shot IDs must be unique")
                ids.add(e["id"])
                try:
                    validate_split_stack(e,previous)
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
        plan = checked_plan(project,edit.revision)
        entry = next((e for e in plan["entries"] if e["id"]==edit.id),None)
        if entry is None:
            raise HTTPException(404,"Shot not found")
        if entry.get("split_kind")=="cross_shot":
            raise HTTPException(422,"Choose an individual source shot before tracking")
        source,origin = render_source(plan)
        if project.media["proxy"]=="ready":
            source,origin = project.proxy,project.proxy_origin
        try:
            with gpu.lock:
                if project.job["state"] in {"running","cancelling"}:
                    raise RuntimeError("Object tracking is paused during export")
                gpu.editor.close()
                with gpu_stage("Studio tracking",TRACKING_FREE_MIB):
                    keyframes = gpu.tracker.track(source,entry,(edit.seed_t_norm,edit.seed_x_norm,edit.seed_y_norm),
                                                  plan,origin)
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

    @app.get("/api/shot/ai-edit/status")
    def ai_edit_status(request_id: str, project: StudioProject = Depends(resolve_project)):
        return {"phase":project.ai_phases.get(request_id)}

    @app.post("/api/shot/ai-edit/preview")
    def ai_edit(edit: AIEdit, project: StudioProject = Depends(resolve_project)):
        started = perf_counter()
        plan = checked_plan(project,edit.revision)
        row = next((e for e in plan["entries"] if e["id"]==edit.id),None)
        if row is None or not row["start"]<=edit.frame<=row["end"]:
            raise HTTPException(422,"Choose a shot at the current playhead")
        command = fast_path(edit.prompt)
        local = command is not None
        labels = {}
        backend = "local" if local else "qwen3-vl"

        def respond(reply, rows=(), ids=(), choices=(), handoff=None):
            return dict(proposed_entries=rows,affected_ids=ids,assistant_reply=reply,
                        clarification_choices=choices,handoff=handoff,used_backend=backend,
                        latency_ms=round((perf_counter()-started)*1000,2))

        def handoff(instruction):
            if row.get("split_kind")=="cross_shot":
                return respond("Unmerge the split to track an object on an individual source shot.",
                               choices=["Unmerge","Swap panels"])
            return respond(instruction,handoff="click_track")

        if local:
            if isinstance(command,HandoffClickTrack):
                return handoff(command.instruction)
            operations = [command]
        else:
            if not project.signals:
                raise HTTPException(409,"Matching tracking data is required for visual edits")
            source,origin = render_source(plan)
            if project.media["proxy"]=="ready":
                source,origin = project.proxy,project.proxy_origin
            try:
                def status(phase):
                    if edit.request_id:
                        project.ai_phases[edit.request_id] = phase
                status("Reading shot and subject tracks…")
                image,context,labels = story_frame(plan,plan["entries"],row,edit.frame,project.signals,
                    lambda frame:project.read_frame(source,frame-origin,"ai-edit"),prompt=edit.prompt,panel=edit.panel)
                status("Waiting for the GPU…")
                if not gpu.lock.acquire(timeout=6):
                    raise HTTPException(409,"The GPU is busy. Try the edit again after export or tracking finishes.")
                try:
                    if project.job["state"] in {"running","cancelling"}:
                        raise HTTPException(409,"Visual AI editing is paused during export")
                    gpu.tracker.evict()
                    decision = gpu.editor.complete(project.work,image,context,edit.prompt,labels,status)
                finally:
                    gpu.lock.release()
            except (ValidationError, json.JSONDecodeError, KeyError, IndexError) as exc:
                raise HTTPException(503,"The local AI Director returned an incomplete edit. Try a shorter request.") from exc
            except (URLError, OSError, TimeoutError, RuntimeError) as exc:
                raise HTTPException(503,f"Visual AI edit unavailable. {exc}") from exc
            finally:
                project.ai_phases.pop(edit.request_id,None)
            operations = decision.operations
            if not operations:
                choices = decision.clarification_choices
                if len(choices)<2:
                    return respond("Which edit should I preview?",choices=["Make static","Crop","Blur-Fit"])
                return respond(decision.assistant_reply,choices=choices)
            if transfer := next((op for op in operations if isinstance(op,HandoffClickTrack)),None):
                return handoff(transfer.instruction)
        try:
            baseline = plan["entries"]
            if command=="reset to ai":
                baseline = baseline_plan(project,plan)["entries"]
            rows,ids,reply = execute(plan,edit.id,edit.frame,operations,project.signals,baseline,labels,
                                     edit.prompt,edit.panel)
            plan_contract({**plan,"entries":rows})
        except ValidationError:
            return respond("That edit would produce an invalid timeline.",choices=["Make static","Crop","Blur-Fit"])
        except ValueError as exc:
            fallback = ["Unmerge","Swap panels"] if row.get("split_kind")=="cross_shot" else ["Make static","Crop","Blur-Fit"]
            return respond(str(exc),choices=exc.choices or fallback if isinstance(exc,EditUnavailable) else fallback)
        return respond(reply,rows,ids)

    def reverse_option(plan,entry,other_id):
        from pipeline.editorial import merged_entry

        rows = plan["entries"]
        index = rows.index(entry)
        for idx in (index-1,index+1):
            if not 0<=idx<len(rows):
                continue
            a,b = sorted((entry,rows[idx]),key=lambda e:e["start"])
            if (rows[idx]["shot_id"]!=other_id or a.get("split_kind")=="cross_shot" or
                    b.get("split_kind")=="cross_shot" or a["end"]+1!=b["start"]):
                continue
            graph = plan.get("scene_graph",{})
            edge = next((e for e in graph.get("edges",[]) if e["shots"]==[a["shot_id"],b["shot_id"]]),None)
            if edge:
                merged = merged_entry(a,b,edge,graph["nodes"])
                merged["source"] = "manual_ui"
                validate_split_stack(merged,plan,automatic=True)
                return merged
        raise HTTPException(422,"These sequential cuts do not form an available reverse-angle pair")

    @app.get("/api/shot/{entry_id}/reverse/{other_id}")
    def reverse_framing(entry_id:int,other_id:int,rev:str,project:StudioProject=Depends(resolve_project)):
        plan = checked_plan(project,rev)
        entry = next((e for e in plan["entries"] if e["id"]==entry_id),None)
        if not entry:
            raise HTTPException(404,"Shot not found")
        return reverse_option(plan,entry,other_id)

    @app.get("/api/shot/{entry_id}/framings")
    def shot_framings(entry_id: int, rev: str, project: StudioProject = Depends(resolve_project)):
        plan = checked_plan(project, rev)
        entry = next((row for row in plan["entries"] if row["id"] == entry_id), None)
        if entry is None:
            raise HTTPException(404, "Shot not found")
        shot = None
        if project.tracks and all(project.tracks[k] == plan[k] for k in ("source", "first", "frames", "fps")):
            sid = entry["shot_id"]
            if 0 <= sid < len(project.signals):
                source_shot = project.signals[sid]
                if source_shot.get("proxy_samples") and source_shot["start"] <= entry["start"] <= entry["end"] <= source_shot["end"]:
                    shot = source_shot
        path, origin = render_source(plan)
        if project.media["proxy"] == "ready":
            path, origin = project.proxy, project.proxy_origin
        try:
            extras = []
            for edge in plan.get("scene_graph",{}).get("edges",[]):
                if entry["shot_id"] in edge["shots"] and entry.get("split_kind")!="cross_shot":
                    other = next(s for s in edge["shots"] if s!=entry["shot_id"])
                    try:
                        extras.append((f"Merge reverse shot {other} as split-stack",reverse_option(plan,entry,other)))
                    except HTTPException:
                        continue
            return preview_choices(plan, entry, shot, lambda frame: project.read_frame(path, frame-origin, "framings"),extras)
        except (RuntimeError, ValueError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/program/{entry_id}/{frame}")
    def program_frame(entry_id: int, frame: int, rev: str, sharpen: bool = False,
                      project: StudioProject = Depends(resolve_project)):
        plan = checked_plan(project,rev)
        entry = next((e for e in plan["entries"] if e["id"]==entry_id and e["start"]<=frame<=e["end"]),None)
        if entry is None:
            raise HTTPException(404,"Program frame not found")
        path,origin = render_source(plan)
        try:
            if entry.get("split_kind")=="cross_shot":
                from pipeline.nvenc import preview_cross_nv12
                png = preview_cross_nv12(lambda f:project.read_frame(path,f-origin,"program",pixel_format="nv12"),
                                         plan,entry,frame,sharpen)
            elif plan.get("version",1)>=6 and not (plan["width"]%2 or plan["height"]%2):
                from pipeline.nvenc import preview_nv12

                image = project.read_frame(path,frame-origin,"program",pixel_format="nv12")
                png = preview_nv12(image,plan,entry,frame,sharpen)
            else:
                image = project.read_frame(path,frame-origin,"program")
                pixels = compose(image,plan,entry,frame,sharpen=sharpen and recover_detail(plan,entry))
                png = cv2.imencode(".png",pixels,[cv2.IMWRITE_PNG_COMPRESSION,1])[1].tobytes()
        except (ValueError,RuntimeError) as exc:
            raise HTTPException(422,str(exc)) from exc
        return Response(png,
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
        try:
            return FileResponse(project.thumbnail(entry),media_type="image/jpeg")
        except (ValueError,RuntimeError) as exc:
            raise HTTPException(422,str(exc)) from exc

    @app.get("/api/overlay/{shot_id}")
    def overlay(shot_id: int, project: StudioProject = Depends(resolve_project)):
        shots=project.signals
        if not 0<=shot_id<len(shots):
            return []
        shot=shots[shot_id]
        return [d for d in shot["faces"] if d["confidence"]>=.38]

    @app.get("/api/export/suggest-name")
    def export_suggestion(quality: Quality = "mezzanine", filename: str | None = Query(default=None,max_length=512),
                          project: StudioProject = Depends(resolve_project)):
        try:
            output,suggested = project.export_name(quality,filename)
        except ValueError as exc:
            raise HTTPException(422,str(exc)) from exc
        return {"suggested":suggested,"filename":output.name,"exists":os.path.lexists(output),
                "replaceable":output.is_file() and not output.is_symlink()}

    @app.post("/api/export",status_code=202)
    @app.post("/api/export/start",status_code=202)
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
            raise HTTPException(403,"Reveal in Explorer is available on the Studio PC")
        return project.open_output()

    @app.post("/api/export/estimate")
    def export_estimate(options: Export, project: StudioProject = Depends(resolve_project)):
        return project.estimate(read(project.path),options)

    if (DIST/"index.html").is_file():
        app.mount("/",StaticFiles(directory=DIST,html=True),name="studio")
    return app
