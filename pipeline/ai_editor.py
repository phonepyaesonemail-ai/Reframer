"""Translate shot-edit requests into validated operations on a disposable timeline."""
import base64
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import re
from threading import Timer
from typing import Literal, NamedTuple
from urllib.error import HTTPError, URLError

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .director import MODEL_NAME, local_server, request
from .editorial import merged_entry, set_sync, swap_panels
from .geometry import active_rect, clamp_pose, framing_boxes, panel_rect, pose, resolve_panel_frame, same_shot_camera, scaled_rect
from .planner import smooth_pan, solve_entry, subject_path, write_path
from .qc import apply_tags, measure, validate_split_stack
from .schemas import MAX_ZOOM
from .subjects import candidate_groups


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class TrackFraming(Strict):
    track_id: int = Field(ge=1)
    framing: Literal["steady_portrait","wider_action","lead_left","lead_right","center"]
    zoom: Literal["no_zoom","subtle","tight"]
    motion: Literal["static","follow"]


class ReframeTrack(TrackFraming):
    op: Literal["reframe_track"]


class NudgeCrop(Strict):
    op: Literal["nudge_crop"]
    dx: float = Field(ge=-.25,le=.25)
    dy: float = Field(ge=-.25,le=.25)
    dzoom: float = Field(ge=-.4,le=.4)
    panel: Literal["active","top","bottom"] = "active"


class SetLayout(Strict):
    op: Literal["set_layout"]
    mode: Literal["crop","blur_fit","split_stack"]
    force_override: bool = False


Sync = Literal["parallel_stretch","lip_sync_turn","condense_beat"]


class ReverseSplit(Strict):
    op: Literal["reverse_split_action"]
    action: Literal["merge_next","merge_prev","unmerge","swap_panels","set_sync"]
    sync: Sync | None = None
    top_track_id: int | None = Field(default=None,ge=1)


class SplitAndReframe(Strict):
    op: Literal["split_and_reframe"]
    at: Literal["playhead","midpoint"]
    first: TrackFraming | None
    second: TrackFraming | None


class HandoffClickTrack(Strict):
    op: Literal["handoff_click_track"]
    instruction: str = Field(min_length=1,max_length=160)


class AIEditPlan(Strict):
    operations: list[ReframeTrack | NudgeCrop | SetLayout | ReverseSplit | SplitAndReframe | HandoffClickTrack] = Field(max_length=4)
    assistant_reply: str = Field(min_length=1,max_length=200)
    clarification_choices: list[str] = Field(max_length=3)


class EditUnavailable(ValueError):
    """The request cannot be applied to the current evidence or timeline."""

    def __init__(self, message, choices=()):
        super().__init__(message)
        self.choices = choices


@dataclass(frozen=True)
class ZoomTo:
    scale: float
    panel: str = "active"


def requested_zoom(prompt):
    match = re.search(r"\b(?:zoom\s+to\s+(\d+(?:\.\d+)?)(?:\s*[x×])?|"
                      r"at\s+(\d+(?:\.\d+)?)\s*[x×])(?!\w|\.\d)",prompt,re.I)
    return float(match[1] or match[2]) if match else None


def fast_path(prompt):
    if zoom := re.fullmatch(
            r"(?:please\s+)?zoom\s+to\s+(\d+(?:\.\d+)?)\s*[x×]?"
            r"(?:\s+(?:on|for)\s+(?:the\s+)?(top|bottom)(?:\s+[ab])?(?:\s+panel)?)?[.!]?",
            prompt.strip(),re.I):
        return ZoomTo(float(zoom[1]),(zoom[2] or "active").lower())
    command = re.sub(r"[^\w\s-]", "", prompt.lower()).replace("-"," ").strip()
    command = " ".join(command.split())
    command = command.removeprefix("please ").removeprefix("make it ").removesuffix(" please")
    if command in {"blur fit","blurfit","crop","switch to crop","use blur fit"}:
        return SetLayout(op="set_layout",mode="crop" if command.endswith("crop") else "blur_fit")
    if command in {"swap panels","swap top and bottom","unmerge"}:
        return ReverseSplit(op="reverse_split_action",action="unmerge" if command=="unmerge" else "swap_panels")
    aliases = {"static":"make static","lock the camera":"lock camera","reset":"reset to ai",
               "reset to ai plan":"reset to ai","dont zoom so much":"zoom out","less zoom":"zoom out",
               "make smoother":"smooth motion","smoother":"smooth motion","smooth the pan":"smooth motion",
               "keep both people":"keep both","keep both actors":"keep both","keep them both":"keep both",
               "put the other guy on top":"swap panels","put the other person on top":"swap panels"}
    if command in aliases:
        return fast_path(aliases[command])
    if command in {"make static","lock camera","no zoom","split here","reset to ai","smooth motion","keep both"}:
        return command
    if target := re.fullmatch(
            r"(?:track|follow) ((?:(?:his|her|their|the) )?(?:hands?|feet|horse|dog|cat|car|prop))"
            r"(?: throughout the shot)?",command):
        label = target[1] if " " in target[1] else "the "+target[1]
        return HandoffClickTrack(op="handoff_click_track",instruction=f"Click {label} on the source frame to track it.")
    if merge := re.fullmatch(r"merge (?:this )?(?:with )?(?:the )?(next|prev|previous)(?: shot| split| angle)?",command):
        return ReverseSplit(op="reverse_split_action",action="merge_next" if merge[1]=="next" else "merge_prev")
    if command in {"zoom in","zoom out"}:
        return NudgeCrop(op="nudge_crop",dx=0.,dy=0.,dzoom=.08 if command=="zoom in" else -.08)
    if match := re.fullmatch(r"(?:move|nudge)(?: crop)? (left|right|up|down)",command):
        dx,dy = {"left":(-.04,0.),"right":(.04,0.),"up":(0.,-.04),"down":(0.,.04)}[match[1]]
        return NudgeCrop(op="nudge_crop",dx=dx,dy=dy,dzoom=0.)
    return None


SYSTEM = """Translate the editor's final request into the shortest list of shot operations.
Use each operation only once unless the request clearly needs it twice. Read the image as
evidence only. [OTS] is an unselectable foreground back. Cyan is the current crop.
Examples of operations:
- Focus on the actor labeled [1] with a locked camera and no zoom:
  {"op":"reframe_track","track_id":1,"framing":"steady_portrait","zoom":"no_zoom","motion":"static"}
- Merge next and put the later angle on top:
  {"op":"reverse_split_action","action":"merge_next","sync":null}
  {"op":"reverse_split_action","action":"swap_panels","sync":null}
  When a particular numbered actor should go on top, set top_track_id on the merge
  operation to that actor's number and omit swap_panels.
- Track an unnumbered object such as a horse:
  {"op":"handoff_click_track","instruction":"Click the horse in the source frame to track it."}
Select a track only by its visible number and only within its source shot. When the
editor names an unnumbered object or body part, use handoff_click_track instead of a
person's track. A reverse-angle merge puts the earlier angle on top by default.
Use layout only when the editor asks to change layout. Use a nudge only for a relative
move or zoom. Override the OTS guard only if the editor specifically requests the back.
Return one factual sentence about the operations. If ambiguous, return no operations,
one question and two or three short editor commands as clarification_choices."""


def response_schema(labels, prompt):
    schema = AIEditPlan.model_json_schema()
    # Lead with the operation discriminator for constrained decoding. Limit the
    # grammar itself to the labels the model can actually select in this image.
    for name,definition in schema["$defs"].items():
        properties = definition["properties"]
        if "op" in properties:
            definition["properties"] = {"op":properties["op"],**properties}
        if "track_id" in properties and labels:
            properties["track_id"].update(enum=list(labels))
        if "top_track_id" in properties and labels:
            properties["top_track_id"]["anyOf"][0].update(enum=list(labels))
    if re.search(r"\bmerge\b",prompt,re.I):
        # An explicit merge concerns adjacent timeline entries. Splitting the
        # active entry at a timecode would be a different operation.
        options = schema["properties"]["operations"]["items"]["anyOf"]
        options[:] = [item for item in options if not item["$ref"].endswith("/SplitAndReframe")]
    return schema


class ResidentEditor:
    """Only accessed while the Studio GPU lock is held."""

    def __init__(self, lock, ttl=300):
        self.lock, self.ttl = lock, ttl
        self.stack = ExitStack()
        self.server = self.timer = None
        self.generation = 0

    def close(self):
        self.generation += 1
        if self.timer:
            self.timer.cancel()
            self.timer = None
        self.server = None
        self.stack.close()

    def expire(self, generation):
        with self.lock:
            if generation == self.generation:
                self.close()

    def complete(self, work, image, context, prompt, labels, status=None):
        if self.timer:
            self.timer.cancel()
        self.generation += 1
        notify = status or (lambda _phase: None)
        resident = self.server is not None
        try:
            for attempt in range(2):
                if self.server is None:
                    notify("Restarting local AI Director…" if attempt else "Starting local AI Director…")
                    self.server = self.stack.enter_context(local_server(
                        Path(work)/"ai_editor.log",None,MODEL_NAME,image_tokens=448,startup_timeout=38))
                base,model = self.server
                notify("Thinking…")
                payload = {
                    "model":model,"temperature":0,"max_tokens":768,"cache_prompt":True,
                    "response_format":{"type":"json_schema","json_schema":{
                        "name":"AIEditPlan","strict":True,"schema":response_schema(labels,prompt)}},
                    "messages":[{"role":"system","content":SYSTEM},{"role":"user","content":[
                        {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+base64.b64encode(image).decode()}},
                        {"type":"text","text":context+"\nEditorial request: "+prompt}]}]}
                try:
                    result = request(base,"/v1/chat/completions",payload,timeout=45)
                except (URLError,ConnectionError,TimeoutError) as exc:
                    if isinstance(exc,HTTPError) and exc.code<500:
                        raise RuntimeError(f"Local AI Director rejected the request (HTTP {exc.code}).") from exc
                    self.close()
                    if not resident or attempt:
                        raise
                    continue
                try:
                    return AIEditPlan.model_validate_json(result["choices"][0]["message"]["content"])
                except (ValidationError,KeyError,IndexError):
                    if attempt:
                        raise
                    notify("Checking the proposed edit…")
                    context += " Return the smallest valid operation list, or ask one clarification."
        finally:
            if self.server:
                self.timer = Timer(self.ttl,self.expire,args=(self.generation,))
                self.timer.daemon = True
                self.timer.start()


class VisibleTrack(NamedTuple):
    shot_id: int
    key: tuple
    cast_id: str | None
    shirt: str | None
    x: float = .5
    y: float = .5


def shirt_color(image, face):
    """Read a conservative color cue from the torso immediately under a face."""
    x,y,right,bottom = face
    w,h = right-x,bottom-y
    left,right = max(0,x-w//4),min(image.shape[1],right+w//4)
    top,stop = max(0,bottom+h//3),min(image.shape[0],bottom+h*2)
    if stop-top<6 or right-left<6:
        return None
    hue,saturation,value = cv2.split(cv2.cvtColor(image[top:stop,left:right],cv2.COLOR_BGR2HSV))
    color = (saturation>=65)&(value>=55)
    red = color & ((hue<=11)|(hue>=169))
    blue = color & (hue>=98)&(hue<=127)
    green = color & (hue>=40)&(hue<=89)
    gray = (saturation<48)&(value>=65)&(value<=218)
    scores = {"red":red.mean(),"blue":blue.mean(),"green":green.mean(),"gray":gray.mean()}
    best = max(scores,key=scores.get)
    return best if scores[best]>=(.52 if best=="gray" else .24) else None


def requested_merge(prompt):
    match = re.search(r"\bmerge\b[^.!?]{0,45}?\b(next|following|previous|preceding)\s+(?:shot|angle)\b",prompt,re.I)
    if match:
        return "merge_next" if match[1].lower() in {"next","following"} else "merge_prev"
    return None


def story_frame(plan, rows, entry, frame, shots, read_frame, *, prompt="", panel=0):
    graph = plan.get("scene_graph",{})
    nodes = graph.get("nodes",[])
    sid = entry["shot_id"]
    cross = entry.get("split_kind")=="cross_shot"
    main_panel = "bottom_panel" if panel==1 else "top_panel"
    if cross:
        sid = entry[main_panel]["shot_id"]
    labels = {}
    next_id = 1

    def annotate(row, at, size, title, panel_key=None):
        nonlocal next_id
        source = row[panel_key] if panel_key else row
        shot_id = source["shot_id"]
        shot = shots[shot_id]
        native = resolve_panel_frame(row,panel_key,at) if panel_key else at
        image = cv2.resize(read_frame(native),size,interpolation=cv2.INTER_AREA)
        pixels = image.copy()
        x,y,w,h = scaled_rect(plan,source,*size)
        groups = candidate_groups(shot)
        node = nodes[shot_id] if shot_id<len(nodes) else {}
        drawn = []
        for subject in sorted(node.get("subjects",[]),key=lambda s:s["kind"]!="faces"):
            key = subject["kind"],subject["id"]
            blocked = subject["is_ots_occluder"]
            if not blocked and (not subject["front"] or key not in groups):
                continue
            track = groups.get(key) or [p for p in shot.get(key[0],[]) if p["id"]==key[1]]
            if not track:
                continue
            d = min(track,key=lambda p:abs(p["frame"]-native))
            if abs(d["frame"]-native)>max(4,.20*float(Fraction(plan["fps"]))):
                continue
            if not blocked and any(abs(d["x"]-center)<.045 for center in drawn):
                continue
            a,b = int(x+(d["x"]-d["w"]/2)*w),int(y+(d["y"]-d["h"]/2)*h)
            c,f = int(x+(d["x"]+d["w"]/2)*w),int(y+(d["y"]+d["h"]/2)*h)
            color = (140,140,140) if blocked else (50,245,255)
            if blocked:
                for left in range(a,c,10):
                    cv2.line(image,(left,b),(min(c,left+5),b),color,1)
                    cv2.line(image,(left,f),(min(c,left+5),f),color,1)
                for top in range(b,f,10):
                    cv2.line(image,(a,top),(a,min(f,top+5)),color,1)
                    cv2.line(image,(c,top),(c,min(f,top+5)),color,1)
                label = "[OTS]"
            else:
                drawn.append(d["x"])
                shirt = shirt_color(pixels,(a,b,c,f)) if key[0]=="faces" else None
                labels[next_id] = VisibleTrack(shot_id,key,subject.get("cast_id"),shirt,d["x"],d["y"])
                label = f"[{next_id}] "+(subject.get("cast_id") or "")
                next_id += 1
                cv2.rectangle(image,(a,b),(c,f),color,1)
            tx,ty = max(0,a),max(15,b-4)
            cv2.putText(image,label,(tx,ty),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),3,cv2.LINE_AA)
            cv2.putText(image,label,(tx,ty),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)
        if panel_key:
            boxes = [panel_rect(plan,source,native)]
        else:
            ox,oy,_,_ = active_rect(plan,source)
            boxes = [(ox+l,oy+t,cw,ch) for l,t,cw,ch in framing_boxes(plan,row,at)]
        for l,t,cw,ch in boxes:
            scale_x,scale_y = size[0]/plan["width"],size[1]/plan["height"]
            cv2.rectangle(image,(round(l*scale_x),round(t*scale_y)),
                          (round((l+cw)*scale_x)-1,round((t+ch)*scale_y)-1),(255,245,0),2)
        cv2.putText(image,title,(7,size[1]-8),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1,cv2.LINE_AA)
        return image

    main = annotate(entry,frame,(768,432),f"Current source shot {sid}",main_panel if cross else None)
    neighbor = None
    index = rows.index(entry)
    if cross:
        other = "bottom_panel" if main_panel=="top_panel" else "top_panel"
        neighbor = (entry,frame,other,"Bottom panel" if other=="bottom_panel" else "Top panel")
    else:
        direction = requested_merge(prompt)
        for delta in (-1,1) if direction=="merge_prev" else (1,-1):
            if not 0<=index+delta<len(rows):
                continue
            row = rows[index+delta]
            ids = sorted((sid,row["shot_id"]))
            adjacent = row["start"]==entry["end"]+1 if delta==1 else row["end"]+1==entry["start"]
            if adjacent and row.get("split_kind")!="cross_shot" and any(e["shots"]==ids for e in graph.get("edges",[])):
                neighbor = (row,(row["start"]+row["end"])//2,None,"Next angle" if delta==1 else "Previous angle")
                break
    camera = entry[main_panel]["box"] if cross else dict(zip(("x","y","zoom"),pose(entry,frame)))
    context = (f"Current shot {sid}, frame {frame}, layout {entry['mode']}. "
               f"Current camera x={camera['x']:.2f}, y={camera['y']:.2f}, zoom={camera['zoom']:.2f}.")
    shot = shots[sid]
    transcript = (shot.get("transcript") or next((e.get("transcript","") for e in rows
                  if e["shot_id"]==sid and e.get("transcript")),""))[:140]
    if transcript:
        context += f" Dialogue evidence only: {transcript!r}."
    if neighbor:
        row,at,panel,title = neighbor
        other_sid = (row[panel] if panel else row)["shot_id"]
        thumb = annotate(row,at,(288,162),f"{title}: source shot {other_sid}",panel)
        main = cv2.copyMakeBorder(main,0,0,0,288,cv2.BORDER_CONSTANT,value=(18,18,18))
        main[:162,768:] = thumb
        context += f" {title} is shot {other_sid}."
    if cross:
        context += f" Top is shot {entry['top_panel']['shot_id']}; bottom is shot {entry['bottom_panel']['shot_id']}."
    context += " Numbered tracks: "+(", ".join(
        f"[{n}] shot {ref.shot_id}, cast {ref.cast_id or 'unknown'}, x={ref.x:.2f}, y={ref.y:.2f}"
        +(f", {ref.shirt} shirt cue" if ref.shirt else "") for n,ref in labels.items()) or "none")+"."
    if focus := next((n for n,ref in labels.items()
                      if ref.shot_id==sid and list(ref.key)==entry.get("selected_track")),None):
        context += f" The current selected track is [{focus}]."
    return cv2.imencode(".jpg",main,[cv2.IMWRITE_JPEG_QUALITY,90])[1].tobytes(), context, labels


def trim(entry, start, end):
    result = {**entry,"start":start,"end":end}
    if start==entry["start"] and end==entry["end"]:
        return result
    if entry["mode"]=="split_stack" and entry.get("split_kind")!="cross_shot":
        for index,key in enumerate(("top_box","bottom_box")):
            if (entry.get(key) or {}).get("keyframes"):
                camera = trim({**same_shot_camera(entry,index),"mode":"crop"},start,end)
                result[key] = {**entry[key],"keyframes":camera["keyframes"],"interpolation":camera["interpolation"]}
    if entry.get("keyframes") and entry.get("interpolation")!="static":
        frames = np.arange(start,end+1)
        write_path(result,frames,np.array([pose(entry,int(frame)) for frame in frames]))
    return result


def next_id(rows):
    return 1+max(e["id"] for row in rows for e in [row,*(row.get("merged_from_entries") or [])])


def adjust_camera(entry, frame, action, panel, plan=None):
    camera = base = entry
    aspect = 9/16
    if entry["mode"]=="split_stack":
        index = {"top":0,"bottom":1,"active":panel}[action.panel if isinstance(action,(NudgeCrop,ZoomTo)) else "active"]
        side = ("top","bottom")[index]
        aspect = 9/8
        if entry.get("split_kind")=="cross_shot":
            camera = entry[side+"_panel"]
            base = camera["box"]
            frame = resolve_panel_frame(entry,side+"_panel",frame)
        else:
            camera = base = entry[side+"_box"]
    elif isinstance(action,ZoomTo) and action.panel!="active":
        raise EditUnavailable("Choose a split-stack to zoom an individual panel.")
    if entry["mode"]=="blur_fit":
        raise EditUnavailable("Switch to Crop before adjusting the camera.")
    timing = camera if camera.get("start") is not None else entry
    current = {**timing,**camera,**base,"keyframes":camera.get("keyframes",[]),
               "interpolation":camera.get("interpolation","static")}

    def position(x,y,zoom):
        if plan:
            return clamp_pose(plan,x,y,zoom,aspect,timing)
        return float(np.clip(x,0,1)),float(np.clip(y,0,1)),float(np.clip(zoom,1,MAX_ZOOM))

    if isinstance(action,ZoomTo):
        if not 1<=action.scale<=MAX_ZOOM:
            raise EditUnavailable("Zoom must be between 1.00x and 3.00x.")
        x,y,_ = pose(current,frame)
        new = dict(zip(("x","y","zoom"),position(x,y,action.scale)))
        if current["keyframes"] and current["interpolation"]!="static":
            t = (frame-timing["start"])/max(1,timing["end"]-timing["start"])
            keys = [p for p in camera["keyframes"] if abs(p["t_norm"]-t)>1e-8]
            camera["keyframes"] = sorted([*keys,{"t_norm":t,**new}],key=lambda p:p["t_norm"])
        else:
            base.update(new)
        target = f"the {('top','bottom')[index]} panel" if entry["mode"]=="split_stack" else "the crop"
        return f"Set {target} to {action.scale:.2f}x."
    if action=="make static" or action=="lock camera":
        base.update(zip(("x","y","zoom"),pose(current,frame)))
        camera.update(keyframes=[],interpolation="static")
        return "Locked the camera at the playhead."
    if action=="smooth motion":
        if not camera.get("keyframes") or camera.get("interpolation")=="static":
            raise EditUnavailable("The camera is already static.",["Track his hands","Nudge left"])
        frames = np.arange(timing["start"],timing["end"]+1)
        path = np.array([pose(current,int(f)) for f in frames])
        _,_,w,h = active_rect(plan,timing)
        half = np.minimum(1,h*aspect/w)/path[:,2]/2
        rate = float(Fraction(plan["fps"]))
        path[:,0] = smooth_pan(path[:,0],np.column_stack([half,1-half]),rate,.4,strength=2.)
        write_path(current,frames,path,preserve_motion=True)
        base.update({k:current[k] for k in ("x","y","zoom")})
        camera.update(keyframes=current["keyframes"],interpolation=current["interpolation"])
        return "Smoothed the horizontal camera motion across the shot."
    for p in (base,*camera.get("keyframes",[])):
        if action=="no zoom":
            p.update(zoom=1.,y=.5)
        else:
            p.update(zip(("x","y","zoom"),position(p.get("x",.5)+action.dx,
                     p.get("y",.5)+action.dy,p.get("zoom",1.)+action.dzoom)))
    return "Set the camera to 1× while preserving its horizontal path." if action=="no zoom" else "Adjusted the crop while preserving its keyframes."


def execute(plan, entry_id, frame, operations, shots, baseline, labels, prompt, panel=0):
    rows = deepcopy(plan["entries"])
    row = next(e for e in rows if e["id"]==entry_id)
    changed = set()
    restored = set()
    reply = ""
    merge_direction = requested_merge(prompt)
    shirts = re.findall(r"\b(red|green|blue|gr[ae]y)[ -]+(?:(?:plaid|checkered|striped)\s+)?shirt\b",prompt,re.I)
    shirts = [color.lower().replace("grey","gray") for color in shirts]
    top_shirt = len(shirts)==1 and re.search(r"\b(?:on|in|at)\s+(?:the\s+)?top\b",prompt,re.I)
    top_shot = None

    def replace(past, future):
        index = rows.index(past[0])
        rows[index:index+len(past)] = future
        changed.update(e["id"] for e in past+future)

    def reframe(entry, op, shirt=None, *, panel_camera=False):
        shot = shots[entry["shot_id"]]
        if shirt:
            matching = [n for n,ref in labels.items() if ref.shot_id==entry["shot_id"] and ref.shirt==shirt]
            if len(matching)!=1:
                raise EditUnavailable("Which visible subject should the crop follow?")
            op = op.model_copy(update={"track_id":matching[0]})
        ref = labels.get(op.track_id)
        if ref is None or ref.shot_id!=entry["shot_id"]:
            raise EditUnavailable("Choose a numbered subject visible in this source shot.")
        key = ref.key
        group = [d for d in candidate_groups(shot).get(key,[]) if entry["start"]<=d["frame"]<=entry["end"]]
        if not group:
            raise EditUnavailable("That subject has no tracked observations in this part of the shot.")
        entry.pop("two_shot_tracks",None)
        entry.pop("framing_state",None)
        entry.update(mode="crop",split_kind=None,selected_track=list(key),
                     gaze_direction={"lead_left":"left","lead_right":"right"}.get(op.framing,"center"))
        _,_,w,h = active_rect(plan,entry)
        zoom = {"no_zoom":1.,"subtle":1.12,"tight":1.28}[op.zoom]
        if re.search(r"\b(?:tight (?:static )?(?:portrait|crop)|tighten (?:the )?(?:crop|framing))\b",prompt,re.I):
            zoom = 1.28
        if op.framing=="wider_action" or re.search(r"\b(?:no zoom|without zoom(?:ing)?)\b",prompt,re.I):
            zoom = 1.
        explicit = requested_zoom(prompt)
        if explicit is not None:
            if not 1<=explicit<=MAX_ZOOM:
                raise EditUnavailable("Zoom must be between 1.00x and 3.00x.")
            zoom = explicit
        motion = "static" if re.search(r"\b(?:locked camera|lock (?:the )?camera|static|tripod)\b",prompt,re.I) else op.motion
        solve_entry(entry,shot,group,h*(9/8 if panel_camera else 9/16)/w,float(Fraction(plan["fps"])),plan["style"],
                    {"zoom":zoom,"max_zoom":MAX_ZOOM if explicit is not None else None,"follow_mode":motion,
                     "gaze_direction":entry["gaze_direction"],"center":op.framing=="center"})
        return f"Reframed on cast {ref.cast_id}." if ref.cast_id else f"Reframed on subject [{op.track_id}]."

    for op in operations:
        if op=="reset to ai":
            pieces = [b for b in baseline if b["start"]<=row["end"] and b["end"]>=row["start"]]
            first,last = row["start"],row["end"]
            if row.get("merged_from_entries"):
                last = row["merged_from_entries"][-1]["end"]
                pieces = [b for b in baseline if b["start"]<=last and b["end"]>=first]
            for b in pieces:
                if b.get("merged_from_entries"):
                    first = min(first,b["start"])
                    last = max(last,b["merged_from_entries"][-1]["end"])
            targets = [r for r in rows if r["start"]<=last and r["end"]>=first]
            if (not pieces or not targets or targets[0]["start"]<first or targets[-1]["end"]>last):
                raise EditUnavailable("Which complete shot span should I reset?")
            old_ids = {r["id"] for r in targets}
            available = {r["id"] for r in rows}-old_ids
            ident = next_id(rows)
            restored_rows = []
            for i,b in enumerate(pieces):
                piece = trim(deepcopy(b),max(b["start"],first),min(b["end"],last))
                if piece["id"] in available:
                    piece["id"] = ident+i
                restored_rows.append(piece)
            replace(targets,restored_rows)
            return rows, sorted(changed), "Restored the AI framing for this span."
        if isinstance(op,ReverseSplit):
            action = merge_direction if op.action.startswith("merge") and merge_direction else op.action
            if action.startswith("merge"):
                i = rows.index(row)
                j = i+(1 if action=="merge_next" else -1)
                if not 0<=j<len(rows):
                    raise EditUnavailable("There is no adjacent shot in that direction.")
                a,b = sorted((row,rows[j]),key=lambda e:e["start"])
                graph = plan.get("scene_graph",{})
                edge = next((e for e in graph.get("edges",[]) if e["shots"]==[a["shot_id"],b["shot_id"]]),None)
                if not edge or any(r.get("split_kind")=="cross_shot" for r in (a,b)):
                    raise EditUnavailable("Choose two sequential cuts with a verified reverse-angle pair.")
                row = merged_entry(a,b,edge,graph["nodes"],op.sync)
                top_ref = None
                if top_shirt:
                    matches = [ref for ref in labels.values()
                               if ref.shirt==shirts[0] and ref.shot_id in (a["shot_id"],b["shot_id"])]
                    if len(matches)!=1:
                        side = "next" if action=="merge_next" else "previous"
                        raise EditUnavailable("Which reverse angle should go on top?",[
                            f"Merge with the {side} shot and put the earlier shot on top",
                            f"Merge with the {side} shot and put the later shot on top"])
                    top_ref, = matches
                elif op.top_track_id is not None:
                    top_ref = labels.get(op.top_track_id)
                    if not top_ref or top_ref.shot_id not in (a["shot_id"],b["shot_id"]):
                        raise EditUnavailable("Choose a numbered subject from either reverse angle.")
                if top_ref:
                    top_shot = top_ref.shot_id
                    target = next((s for s in graph["nodes"][top_shot]["subjects"]
                                   if (s["kind"],s["id"])==top_ref.key and s["front"] and not s["is_ots_occluder"]),None)
                    if not target:
                        raise EditUnavailable("Choose a visible front-facing subject for the top panel.")
                    camera = row["top_panel" if top_shot==a["shot_id"] else "bottom_panel"]
                    camera["box"]["x"] = target["x"]
                    camera["cast_id"] = top_ref.cast_id
                validate_split_stack(row,plan,automatic=True)
                replace([a,b],[row])
                reply = "Merged the reverse angles into a split-stack."
            elif action=="unmerge":
                if not row.get("merged_from_entries"):
                    raise EditUnavailable("Select a merged reverse-angle split to unmerge it.")
                replace([row],row["merged_from_entries"])
                restored.update(e["id"] for e in row["merged_from_entries"])
                row = next(e for e in rows if e["start"]<=frame<=e["end"])
                reply = "Restored the two original sequential shots."
                continue
            elif action=="swap_panels" and row["mode"]=="split_stack":
                swap_panels(row)
                reply = "Swapped the top and bottom panels."
            elif action=="set_sync" and op.sync and row.get("split_kind")=="cross_shot":
                set_sync(row,op.sync)
                reply = "Updated the reverse-angle sync mode."
            else:
                raise EditUnavailable("Select a split-stack that supports this action.")
        elif isinstance(op,SetLayout):
            if row.get("split_kind")=="cross_shot" and op.mode!="split_stack":
                raise EditUnavailable("Unmerge the reverse angles before switching layout.")
            if op.mode=="split_stack" and row["mode"]!="split_stack":
                force = op.force_override and bool(re.search(
                    r"(?:include|use|show|put|override|bypass)\b[^.!?]{0,45}"
                    r"(?:\bots\b|foreground back|back of (?:the |his |her )?head)",prompt,re.I))
                node = (plan.get("scene_graph") or {}).get("nodes",[])
                subjects = node[row["shot_id"]]["subjects"] if row["shot_id"]<len(node) else []
                fronts = sorted((s for s in subjects if s["front"] and not s["is_ots_occluder"]),
                                key=lambda s:(s["kind"]!="faces",s["x"]))
                # Eliminate face/person double detections of the same actor.
                distinct = []
                for s in fronts+([s for s in subjects if s["is_ots_occluder"]] if force else []):
                    if all(abs(s["x"]-p["x"])>.10 for p in distinct):
                        distinct.append(s)
                if len(distinct)<2:
                    raise EditUnavailable("Choose two distinct subjects or merge the adjacent reverse angle.")
                a,b = sorted(distinct,key=lambda s:s["x"])[::len(distinct)-1]
                row.update(top_box=dict(x=a["x"],y=a["y"],zoom=1.4),
                           bottom_box=dict(x=b["x"],y=b["y"],zoom=1.4),
                           split_kind="same_shot",ots_override=force)
                validate_split_stack({**row,"mode":"split_stack"},plan,automatic=True)
            elif op.mode!="split_stack":
                row.update(split_kind=None,ots_override=False)
            row["mode"] = op.mode
            reply = f"Switched to {op.mode.replace('_',' ')}."
        elif isinstance(op,ReframeTrack):
            if row.get("split_kind")=="cross_shot":
                ref = labels.get(op.track_id)
                if len(shirts)==1:
                    refs = [r for r in labels.values() if r.shirt==shirts[0]]
                    if len(refs)==1:
                        ref, = refs
                panel_key = next((k for k in ("top_panel","bottom_panel") if ref and row[k]["shot_id"]==ref.shot_id),None)
                if not panel_key:
                    raise EditUnavailable("Which panel should I reframe?",["Swap panels","Unmerge"])
                camera = row[panel_key]
                framing = {**camera,**camera["box"]}
                reply = reframe(framing,op,shirts[0] if len(shirts)==1 else None,panel_camera=True)
                camera.update(box={k:framing[k] for k in ("x","y","zoom")},
                              keyframes=framing["keyframes"],interpolation=framing["interpolation"],
                              cast_id=ref.cast_id)
            elif row["mode"]=="split_stack":
                requested_panel = re.search(r"\b(top|bottom)\s+(?:[ab]\s+)?panel\b",prompt,re.I)
                index = int(requested_panel[1].lower()=="bottom") if requested_panel else panel
                key = ("top_box","bottom_box")[index]
                framing = same_shot_camera(row,index)
                reply = reframe(framing,op,shirts[0] if len(shirts)==1 else None,panel_camera=True)
                row[key] = {**row[key],**{k:framing[k] for k in ("x","y","zoom","keyframes","interpolation")}}
            else:
                reply = reframe(row,op,shirts[0] if len(shirts)==1 else None)
        elif op=="keep both":
            if row["mode"]=="split_stack":
                raise EditUnavailable("Both split panels are already visible.",["Swap panels","Unmerge"])
            shot = shots[row["shot_id"]] if row["shot_id"]<len(shots) else {}
            groups = candidate_groups(shot)
            faces = [(key,group) for key,group in groups.items() if key[0]=="faces" and
                     sum(row["start"]<=d["frame"]<=row["end"] for d in group)>=4]
            if len(faces)!=2:
                raise EditUnavailable("Which two subjects should stay visible?",["Merge next split","Merge prev split"])
            _,_,w,h = active_rect(plan,row)
            ratio,fps = h*9/16/w,float(Fraction(plan["fps"]))
            span = np.arange(row["start"],row["end"]+1)
            ((a,ag),(b,bg)) = faces
            ax,_,aw,_ = subject_path(shot,a,ag,span,fps)
            bx,_,bw,_ = subject_path(shot,b,bg,span,fps)
            footprint = np.maximum(ax[:,0]+aw/2,bx[:,0]+bw/2)-np.minimum(ax[:,0]-aw/2,bx[:,0]-bw/2)
            if np.max(footprint)>ratio*.97:
                raise EditUnavailable("Both subjects need more room than one portrait crop. Which layout should I preview?",
                                      ["Blur Fit","Show both people in a split stack"])
            row.update(mode="crop",selected_track=list(a),two_shot_tracks=[a[1],b[1]])
            solve_entry(row,shot,ag,ratio,fps,plan["style"],{"zoom":1.})
            reply = "Kept both people in one full-bleed crop."
        elif op=="split here" or isinstance(op,SplitAndReframe):
            cut = (row["start"]+row["end"]+1)//2 if isinstance(op,SplitAndReframe) and op.at=="midpoint" else frame
            if not row["start"]<cut<=row["end"] or row.get("split_kind")=="cross_shot":
                raise EditUnavailable("Move the playhead inside an individual shot before splitting.")
            a,b = trim(row,row["start"],cut-1),trim(row,cut,row["end"])
            b.update(id=next_id(rows),real_cut=False)
            if isinstance(op,SplitAndReframe):
                colors = shirts if len(shirts)==2 else (None,None)
                for piece,framing,color in zip((a,b),(op.first,op.second),colors):
                    if framing:
                        reframe(piece,framing,color)
            for piece in (a,b):
                piece.update(source="manual_ui",approved=False,framing_rationale="Preserve the framing selected in the AI Shot Editor.")
            replace([row],[a,b])
            row = a if frame<cut else b
            reply = "Split the shot and preserved independent framing on each half."
        else:
            reply = adjust_camera(row,frame,op,panel,plan)
        row.update(source="manual_ui",approved=False,framing_rationale="Preserve the framing selected in the AI Shot Editor.")
        changed.add(row["id"])
        restored.discard(row["id"])

    for e in rows:
        if e["id"] not in changed or e["id"] in restored:
            continue
        validate_split_stack(e,plan)
        if (shots and e.get("split_kind")!="cross_shot"
                and e["shot_id"]<len(shots) and e["end"]<=shots[e["shot_id"]]["end"]):
            measure(e,shots[e["shot_id"]],plan)
        else:
            apply_tags(e,e.get("qc_flags",[]))
    if row.get("split_kind")=="cross_shot" and any(
            isinstance(op,ReverseSplit) and op.action.startswith("merge") for op in operations):
        order = re.search(r"\b(next|later|earlier|previous) (?:angle|shot) on top\b",prompt,re.I)
        if order and not top_shirt:
            later = order[1].lower() in {"next","later"}
            if later != (row["top_panel"]["start"]>row["bottom_panel"]["start"]):
                swap_panels(row)
        elif top_shot is not None and row["top_panel"]["shot_id"]!=top_shot:
            swap_panels(row)
        reply = f"Merged the reverse angles with source shot {row['top_panel']['shot_id']} on top."
    return rows, sorted(changed), reply
