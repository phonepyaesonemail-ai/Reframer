from fractions import Fraction
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from typing import Literal

from pipeline.media import read, save
from pipeline.render import crop_left


class Edit(BaseModel):
    action: Literal["approve", "crop", "split_stack", "blur_fit"]
    x: float = Field(default=.5, ge=0, le=1)


def create_app(plan_paths):
    app = FastAPI()
    lock = Lock()
    plans = {path.parent.name: path for path in plan_paths}

    def find(video, ident):
        if video not in plans:
            raise HTTPException(404, "Plan not found")
        path = plans[video]
        plan = read(path)
        entry = next((e for e in plan["entries"] if e["id"] == ident and e["needs_review"]), None)
        if entry is None:
            raise HTTPException(404, "Pending entry not found")
        return path, plan, entry

    @app.get("/", response_class=HTMLResponse)
    def index():
        return Path("ui/index.html").read_text(encoding="utf-8")

    @app.get("/queue")
    def queue():
        with lock:
            return [{"video": video, "id": entry["id"], "reason": entry["flag_reason"],
                     "start": round(entry["start"] / float(Fraction(plan["fps"])), 3)}
                    for video, path in plans.items() for plan in [read(path)]
                    for entry in plan["entries"] if entry["needs_review"]]

    @app.get("/preview/{video}/{ident}")
    def preview(video: str, ident: int):
        with lock:
            _, plan, entry = find(video, ident)
        capture = cv2.VideoCapture(plan["source"])
        images = []
        ow, oh = 640, round(640 * plan["height"] / plan["width"])
        scale = ow / plan["width"]
        try:
            for fraction in (.15, .5, .85):
                frame_number = round(entry["start"] + fraction*(entry["end"]-entry["start"]))
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
                ok, frame = capture.read()
                if not ok:
                    raise HTTPException(422, f"Cannot decode frame {frame_number}")
                image = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
                points = entry.get("keyframes", [])
                center = (np.interp(frame_number, [p[0] for p in points], [p[1] for p in points])
                          if points else entry["x"])
                x = crop_left(center, plan["width"], plan["crop_w"])
                top = plan["active_y"]
                cv2.rectangle(image, (round(x*scale), round(top*scale)),
                              (round((x+plan["crop_w"])*scale)-1,
                               round((top+plan["active_h"])*scale)-1), (90, 220, 250), 2)
                images.append(image)
        finally:
            capture.release()
        ok, jpeg = cv2.imencode(".jpg", np.hstack(images), [cv2.IMWRITE_JPEG_QUALITY, 78])
        if not ok:
            raise HTTPException(500, "Preview encoding failed")
        return Response(jpeg.tobytes(), media_type="image/jpeg",
                        headers={"Cache-Control": "no-store"})

    @app.post("/edit/{video}/{ident}")
    def edit(video: str, ident: int, change: Edit):
        with lock:
            path, plan, entry = find(video, ident)
            if change.action != "approve":
                entry.update(mode=change.action, x=change.x)
                entry.pop("keyframes", None)
            entry["needs_review"] = False
            save(path, plan)
        return {"saved": True}

    return app
