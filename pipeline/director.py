import base64
import json
import os
import socket
import subprocess
from contextlib import ExitStack, contextmanager
from fractions import Fraction
from pathlib import Path
from time import monotonic, sleep
from typing import Literal
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .intelligence import sampled_frames
from .geometry import active_rect, compose, crop_active, scaled_rect
from .planner import solve_entry
from .qc import CRITIQUE_FLAGS, measure
from .subjects import candidate_groups, choose, rank
from .schemas import Direction
from .video_io import FrameReader

MODEL_NAME = "Qwen3-VL-8B-Instruct"
MODEL_DIR = Path("third_party/models/qwen3-vl")
MODEL = MODEL_DIR / "model-Q4_K_M.gguf"
PROJECTOR = MODEL_DIR / "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"
SIGNED_SERVER = Path("third_party/runtime/ollama/lib/ollama/llama-server.exe")


class Critique(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    verdict: Literal["pass","fix"]
    target_x: float | None = Field(default=None,ge=0,le=1)
    zoom: float | None = Field(default=None,ge=1,le=1.4)
    follow_mode: Literal["static","follow"] | None = None
    layout: Literal["crop","blur_fit"] | None = None


def request(base, path, payload=None, timeout=120):
    data = None if payload is None else json.dumps(payload).encode()
    opener = build_opener(ProxyHandler({}))
    with opener.open(Request(base + path, data, {"Content-Type": "application/json"}),
                     timeout=timeout) as response:
        return json.load(response)


@contextmanager
def local_server(log_path, endpoint, model_name):
    if endpoint:
        url = urlsplit(endpoint)
        if (url.scheme != "http" or url.hostname not in {"127.0.0.1", "localhost", "::1"}
                or url.username or url.password or url.query or url.fragment):
            raise ValueError("The director endpoint must be a local HTTP server")
        base = endpoint.rstrip("/").removesuffix("/v1")
        yield base, model_name
        return

    runtime = Path("third_party/runtime/llama")
    executable = (SIGNED_SERVER if SIGNED_SERVER.is_file() else
                  next(iter(sorted(runtime.rglob("llama-server.exe"))), None))
    if not executable or not MODEL.is_file() or not PROJECTOR.is_file():
        raise FileNotFoundError("Local CUDA llama-server, Qwen GGUF and vision projector are required")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    args = [str(executable), "-m", str(MODEL), "--mmproj", str(PROJECTOR), "-ngl", "99",
            "-c", "4096", "--parallel", "1", "--host", "127.0.0.1", "--port", str(port),
            "--alias", MODEL_NAME, "--no-webui", "--no-warmup",
            "--flash-attn", "off", "--device", "CUDA0", "--image-max-tokens", "768"]
    env = dict(os.environ, GGML_CUDA_DISABLE_GRAPHS="1")
    if executable == SIGNED_SERVER:
        cuda = executable.parent / "cuda_v12"
        env["GGML_BACKEND_PATH"] = str((cuda / "ggml-cuda.dll").resolve())
        env["PATH"] = str(cuda.resolve()) + os.pathsep + env.get("PATH", "")
    with log_path.open("wb") as log:
        process = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            deadline = monotonic() + 180
            while monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"llama-server exited during startup. See {log_path}")
                try:
                    if request(base, "/health", timeout=2).get("status") == "ok":
                        break
                except (URLError, TimeoutError):
                    sleep(.5)
            else:
                raise TimeoutError(f"llama-server did not load the model. See {log_path}")
            yield base, MODEL_NAME
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


@contextmanager
def inference_backend(log_path, endpoint, model_name):
    with local_server(log_path, endpoint, model_name) as (base, model):
        def complete(messages, schema):
            return request(base, "/v1/chat/completions", {
                "model": model, "temperature": 0, "max_tokens": 220,
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": "shot_direction", "strict": True, "schema": schema}},
                "messages": messages})

        yield complete


def contact_sheet(reader,shot,tracks):
    frames = sampled_frames(reader,shot,tracks)
    groups = candidate_groups(shot)
    ordered = sorted(groups, key=lambda key:rank(shot,key,groups[key]),reverse=True)
    matches, telemetry = {}, {}
    for key in ordered:
        track = groups[key]
        nearest = [min(track,key=lambda d:abs(d["sample"]-sample)) for sample,_ in frames]
        if not any(abs(d["sample"]-sample)<=4 for d,(sample,_) in zip(nearest,frames)):
            continue
        # Avoid a second label for a person already represented by a tracked face.
        if key[0]=="objects" and track[0].get("class_id")==0 and any(
                ref[0]=="faces" and abs(np.median([d["x"] for d in matches[ref]]) -
                                         np.median([d["x"] for d in nearest])) < .055 for ref in matches):
            continue
        matches[key] = nearest
        if len(matches)==6:
            break
    labels = {i:dict(kind=key[0],track_id=key[1]) for i,key in enumerate(matches,1)}
    sharp_rank = sorted(matches,key=lambda k:np.median([d["sharpness_score"] for d in groups[k]]),
                        reverse=True)
    depth_rank = sorted(matches,key=lambda k:np.median([d["depth_foreground_score"] for d in groups[k]]),
                        reverse=True)
    for i,key in enumerate(matches,1):
        group = groups[key]
        height = np.median([d["h"] for d in group])
        shot_scale = ("ECU" if height>=.59 else "CU" if height>=.31 else "MS" if height>=.14
                      else "WS" if height>=.05 else "EWS")
        cast_id = group[0].get("cast_id")
        telemetry[i] = dict(cast_id=cast_id,is_scene_lead=bool(cast_id and cast_id==shot["scene_lead"]),
                            area_pct=round(float(np.median([d["w"]*d["h"] for d in group]))*100,2),
                            sharpness_rank=sharp_rank.index(key)+1,depth_rank=depth_rank.index(key)+1,
                            asd_score=round(float(np.percentile([d["score"] for d in group],75)),3)
                            if key[0]=="faces" else None,
                            motion_score=round(float(np.median([d["motion_score"] for d in group])),3),
                            has_wide_text=shot["has_wide_text"],shot_scale=shot_scale)
    panels = []
    for j,(sample,image) in enumerate(frames):
        w,h = 280,round(280*image.shape[0]/image.shape[1])
        panel = cv2.resize(image,(w,h),interpolation=cv2.INTER_AREA)
        for label,key in enumerate(matches,1):
            det = matches[key][j]
            if abs(det["sample"]-sample)>4:
                continue
            x0,y0 = max(0,round((det["x"]-det["w"]/2)*w)),max(0,round((det["y"]-det["h"]/2)*h))
            x1,y1 = min(w-1,round((det["x"]+det["w"]/2)*w)),min(h-1,round((det["y"]+det["h"]/2)*h))
            color = (55,222,255)
            cv2.rectangle(panel,(x0,y0),(x1,y1),color,1)
            cv2.putText(panel,f"[{label}]",(x0,max(13,y0-2)),cv2.FONT_HERSHEY_SIMPLEX,.46,color,1,
                        cv2.LINE_AA)
        panels.append(panel)
    ok,jpeg = cv2.imencode(".jpg",np.hstack(panels),[cv2.IMWRITE_JPEG_QUALITY,86])
    if not ok:
        raise RuntimeError("Could not encode director contact sheet")
    return jpeg.tobytes(),labels,telemetry


def classify(complete,jpeg,labels,telemetry,previous,wide_text):
    prompt = (
        "Choose the vertical framing. Five panels show one shot at 10%, 30%, 50%, 70%, 90%. "
        "Use crop for a readable main subject. Use blur_fit for protected text or a wide composition "
        "whose important content cannot fit in one crop. Main subjects should be sharp and in focus. "
        "Ignore blurred shoulders, extras, and tiny background faces. Prefer the established cast lead "
        "during pauses when that person is the visual focus. Respect a reaction when it is clearly framed. "
        "Use screen-relative gaze. For crop select one numbered track or null if none is valid. "
        "Return a brief reason in under 20 words. "
        f"Wide text detected: {str(wide_text).lower()}. Tracks: {json.dumps(telemetry,separators=(',',':'))}. "
        f"Previous shot continuity: {json.dumps(previous,separators=(',',':'))}."
    )
    schema = Direction.model_json_schema()
    schema["properties"]["selected_track_id"] = {"enum":[*labels,None]}
    schema["required"].append("selected_track_id")
    response = complete([{"role":"user","content":[
        {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+base64.b64encode(jpeg).decode()}},
        {"type":"text","text":prompt}]}],schema)
    decision = Direction.model_validate_json(response["choices"][0]["message"]["content"])
    if decision.selected_track_id is not None and decision.selected_track_id not in labels:
        raise ValueError("The director selected an ID outside the supplied tracks")
    return decision.model_dump()


def direct(tracks,tmp,log_path,endpoint=None,model_name=MODEL_NAME,journal=None):
    count = len(tracks["shots"])
    tracks["director_summary"] = {"requested":count,"classified":0}
    previous = dict(prev_intent=None,prev_crop_x=.5,prev_cast_id=None)
    with FrameReader(tmp/"proxy.mp4",cache=64) as reader, ExitStack() as stack:
        complete = None
        for i,shot in enumerate(tracks["shots"]):
            if journal and (row:=journal.restore(i,shot)):
                previous = row["state"]
            else:
                if complete is None:
                    complete = stack.enter_context(inference_backend(log_path,endpoint,model_name))
                jpeg,labels,telemetry = contact_sheet(reader,shot,tracks)
                try:
                    shot["direction"] = classify(complete,jpeg,labels,telemetry,previous,shot["has_wide_text"])
                    shot["direction_subjects"] = labels
                except (URLError,TimeoutError,ValidationError,ValueError,KeyError,IndexError) as exc:
                    shot["direction_error"] = str(exc)
                    print(f"Director flagged shot {i-1}: {exc}",flush=True)
                _,group = choose(shot)
                guess = float(np.median([d["x"] for d in group])) if group else .5
                _,_,w,h = active_rect(tracks,shot)
                half = h*9/16/w/2
                previous = dict(prev_intent=(shot.get("direction") or {}).get("shot_intent"),
                                prev_crop_x=round(float(np.clip(guess,half,1-half)),4),
                                prev_cast_id=group[0].get("cast_id") if group else None)
                if journal:
                    journal.save(i,shot,previous)
            if shot.get("direction"):
                tracks["director_summary"]["classified"]+=1
            if (i+1)%5==0 or i+1==count:
                print(f"Director processed {i+1}/{count} shots",flush=True)
    if count and not tracks["director_summary"]["classified"]:
        raise RuntimeError("The VLM did not return any valid shot directions")
    return tracks


def critique_sheet(capture, plan, entry):
    fps = Fraction(plan["fps"])
    rows = []
    for fraction in (.12,.5,.88):
        frame = entry["start"]+round((entry["end"]-entry["start"])*fraction)
        image = capture.read(min(capture.count-1,round((frame-plan["first"])*25/fps)))
        h,w = image.shape[:2]
        rect = scaled_rect(plan,entry,w,h)
        preview = compose(image,{**plan,"height":h,"width":w},{**entry,"active_rect":rect},frame,(126,224))
        image = crop_active(image,plan,entry)
        h,w = image.shape[:2]
        source = cv2.resize(image,(318,round(318*h/w)),interpolation=cv2.INTER_AREA)
        row = np.full((224,452,3),22,np.uint8)
        y = (224-source.shape[0])//2
        row[y:y+source.shape[0],:318] = source
        row[:,326:] = preview
        rows.append(row)
    return cv2.imencode(".jpg",np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,87])[1].tobytes()


def critique(plan,tracks,tmp,log_path,endpoint=None,model_name=MODEL_NAME):
    candidates = [e for e in plan["entries"] if CRITIQUE_FLAGS.intersection(e.get("qc_flags",[]))]
    summary = dict(requested=len(candidates),passed=0,applied=0,rejected=0,errors=0)
    if not candidates:
        return summary
    fps = float(Fraction(plan["fps"]))
    with FrameReader(tmp/"proxy.mp4",cache=32) as capture:
        with inference_backend(log_path,endpoint,model_name) as complete:
            for entry in candidates:
                try:
                    jpeg = critique_sheet(capture,plan,entry)
                    flags = ", ".join(entry["qc_flags"])
                    prompt = ("Three moments from one shot. In each row, the source is left and proposed "
                              "vertical program is right. Inspect the proposed 9:16 crop. Is the main "
                              "subject clearly framed without excessive negative space or clipped faces? "
                              "Return strict JSON with verdict pass or fix, corrected normalized source "
                              "target_x, zoom, follow_mode (static or follow), or layout blur_fit if the "
                              f"subject cannot fit. Current QC: {flags}.")
                    response = complete([{"role":"user","content":[
                        {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+
                                                         base64.b64encode(jpeg).decode()}},
                        {"type":"text","text":prompt}]}],Critique.model_json_schema())
                    fix = Critique.model_validate_json(response["choices"][0]["message"]["content"])
                    if fix.verdict=="pass":
                        summary["passed"] += 1
                        continue
                    if not fix.model_dump(exclude_none=True,exclude={"verdict"}):
                        summary["rejected"] += 1
                        continue
                    shot = tracks["shots"][entry["shot_id"]]
                    group = [d for d in candidate_groups(shot).get(tuple(entry["selected_track"] or ()),[])
                             if entry["start"]<=d["frame"]<=entry["end"]]
                    candidate = {**entry,"mode":fix.layout or "crop"}
                    if candidate["mode"]=="crop":
                        _,_,w,h = active_rect(plan,entry)
                        solve_entry(candidate,shot,group,h*9/16/w,fps,plan["style"],fix.model_dump())
                    else:
                        candidate.pop("keyframes",None)
                        candidate["interpolation"] = "static"
                    measure(candidate,shot,plan)
                    before = CRITIQUE_FLAGS.intersection(entry["qc_flags"])
                    after = CRITIQUE_FLAGS.intersection(candidate["qc_flags"])
                    improved = after < before or (
                        candidate["mode"]=="crop" and after<=before and
                        candidate.get("subject_coverage_ratio",0)>=entry.get("subject_coverage_ratio",0) and
                        candidate.get("empty_space_ratio",1)<entry.get("empty_space_ratio",1)-.02)
                    if improved:
                        entry.update(candidate,vlm_critique=fix.model_dump(exclude_none=True))
                        if "keyframes" not in candidate:
                            entry.pop("keyframes",None)
                        summary["applied"] += 1
                    else:
                        summary["rejected"] += 1
                except (URLError,TimeoutError,ValidationError,ValueError,KeyError,IndexError,RuntimeError) as exc:
                    entry["critique_error"] = str(exc)
                    summary["errors"] += 1
    return summary
