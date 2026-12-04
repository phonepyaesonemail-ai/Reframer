import base64
import json
import os
import socket
import subprocess
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from time import monotonic, sleep
from typing import Literal
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .analyze import ASD_THRESHOLD

MODEL_NAME = "Qwen3-VL-8B-Instruct"
MODEL_DIR = Path("third_party/models/qwen3-vl")
MODEL = MODEL_DIR / "model-Q4_K_M.gguf"
PROJECTOR = MODEL_DIR / "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"
SIGNED_SERVER = Path("third_party/runtime/ollama/lib/ollama/llama-server.exe")


class Direction(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    shot_intent: Literal["dialogue_speaker", "silent_reaction", "action_focus",
                         "two_shot_split", "establishing_wide", "title_card"]
    selected_subject_id: int | None
    gaze_direction: Literal["left", "center", "right"]
    layout: Literal["crop", "split_stack", "blur_fit"]
    confidence: float = Field(ge=0, le=1)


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
                "model": model, "temperature": 0, "max_tokens": 180,
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": "shot_direction", "strict": True, "schema": schema}},
                "messages": messages})

        yield complete


def contact_sheet(capture, shot, proxy_count):
    first, stop = shot["proxy_samples"]
    span = max(0, stop-first-1)
    samples = [round(span*f) for f in (.25, .50, .75)]
    groups = defaultdict(list)
    kind = "face" if shot["faces"] else "object"
    for detection in shot["faces"] or shot["objects"]:
        groups[detection["id"]].append(detection)
    ranked = sorted(groups, key=lambda ident: (len(groups[ident]),
                    max(d["score"] for d in groups[ident])), reverse=True)
    matches = {}
    for ident in ranked:
        nearest = [min(groups[ident], key=lambda d: abs(d["sample"]-sample)) for sample in samples]
        if any(abs(d["sample"]-sample) <= 4 for sample, d in zip(samples, nearest)):
            matches[ident] = nearest
        if len(matches) == 6:
            break
    subjects = {label: {"kind": kind, "track_id": ident}
                for label, ident in enumerate(matches, 1)}
    panels = []
    evidence = []
    for index, sample in enumerate(samples):
        capture.set(cv2.CAP_PROP_POS_FRAMES, min(proxy_count-1, first+sample))
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"Cannot decode director panel at proxy frame {first+sample}")
        height = round(384*frame.shape[0]/frame.shape[1])
        panel = cv2.resize(frame, (384, height), interpolation=cv2.INTER_AREA)
        visible = []
        for label, ident in enumerate(matches, 1):
            d = matches[ident][index]
            if abs(d["sample"]-sample) > 4:
                continue
            x, y = round(d["x"]*384), round(d["y"]*height)
            w, h = round(d["w"]*192), round(d["h"]*height/2)
            left, top = max(0, x-w), max(0, y-h)
            cv2.rectangle(panel, (left, top), (x+w, y+h), (35, 235, 255), 2)
            caption = f"[{label}] {d['score']:.2f}" if kind == "face" else f"[{label}]"
            cv2.putText(panel, caption, (left, max(16, top-3)),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (35, 235, 255), 2, cv2.LINE_AA)
            visible.append(f"[{label}] ASD={d['score']:.2f}" if kind == "face" else f"[{label}] ASD=N/A")
        evidence.append(", ".join(visible) or "no tracked subject")
        panels.append(panel)
    ok, jpeg = cv2.imencode(".jpg", np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 84])
    if not ok:
        raise RuntimeError("Could not encode director contact strip")
    return jpeg.tobytes(), subjects, evidence


def classify(complete, jpeg, subjects, evidence):
    prompt = (
        "Choose one vertical framing for this shot. The image is one horizontal strip of the "
        "same shot at 25%, 50%, and 75%, left to right. Bracketed IDs repeat across panels. "
        f"Panel evidence: {' | '.join(evidence)}. "
        "Prefer dialogue_speaker for a visible speaking subject, silent_reaction when a "
        "listener's reaction is the visual focus, and action_focus for a clear action or object. "
        "Use two_shot_split and split_stack only for two distinct subjects with equal importance "
        "or a quick exchange, title_card and blur_fit when designed text needs its full width, "
        "and establishing_wide with blur_fit when the setting itself matters. Otherwise choose crop. "
        "For crop, identify the actual focal subject from the bracketed IDs. Use null if there "
        "is no identifiable subject. Gaze is screen-left, center, or screen-right for that subject. "
        "Use lower confidence only if the correct framing is genuinely unclear."
    )
    schema = Direction.model_json_schema()
    schema["properties"]["selected_subject_id"] = {"enum": [*subjects, None]}
    messages = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")}},
            {"type": "text", "text": prompt}]}]
    response = complete(messages, schema)
    result = Direction.model_validate_json(response["choices"][0]["message"]["content"])
    if result.selected_subject_id is not None and result.selected_subject_id not in subjects:
        raise ValueError("The director selected an ID outside the supplied boxes")
    return result


def direct(tracks, tmp, log_path, endpoint=None, model_name=MODEL_NAME):
    from .planner import plan

    preliminary_flags = {entry["shot_id"] for entry in plan(tracks)["entries"]
                         if entry["needs_review"]}
    pending = []
    for shot_id, shot in enumerate(tracks["shots"]):
        faces = shot["faces"]
        subjects = faces or shot["objects"]
        n = max(1, shot["proxy_samples"][1]-shot["proxy_samples"][0])
        speaking = {d["sample"] for d in faces if d["score"] >= ASD_THRESHOLD}
        if (len({d["id"] for d in subjects}) > 1 or len(speaking) < .25*n
                or shot_id in preliminary_flags):
            pending.append((shot_id, shot))
    tracks["director_summary"] = {"requested": len(pending), "classified": 0}
    if not pending:
        return
    capture = cv2.VideoCapture(str(tmp / "proxy.mp4"))
    try:
        proxy_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not proxy_count:
            raise RuntimeError("The director could not open the 25 fps proxy")
        with inference_backend(log_path, endpoint, model_name) as complete:
            for index, (shot_id, shot) in enumerate(pending, 1):
                jpeg, subjects, evidence = contact_sheet(capture, shot, proxy_count)
                try:
                    verdict = classify(complete, jpeg, subjects, evidence)
                except (URLError, TimeoutError, ValidationError, ValueError, KeyError, IndexError) as exc:
                    shot["direction_error"] = str(exc)
                    print(f"Director review required for shot {shot_id}: {exc}", flush=True)
                else:
                    shot["direction"] = verdict.model_dump()
                    shot["direction_subjects"] = subjects
                    tracks["director_summary"]["classified"] += 1
                if index % 5 == 0 or index == len(pending):
                    print(f"Director processed {index}/{len(pending)} shots", flush=True)
    finally:
        capture.release()
    if not tracks["director_summary"]["classified"]:
        raise RuntimeError("The VLM did not return any valid shot directions")
