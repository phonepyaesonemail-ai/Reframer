"""Translate shot-edit requests into validated operations on a disposable timeline."""
import base64
from contextlib import ExitStack
from copy import deepcopy
from fractions import Fraction
from pathlib import Path
import re
from threading import Timer
from typing import Literal, NamedTuple

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .director import MODEL_NAME, local_server, request
from .editorial import merged_entry, set_sync, swap_panels
from .geometry import active_rect, framing_boxes, panel_rect, pose, resolve_panel_frame, scaled_rect
from .planner import solve_entry, write_path
from .qc import apply_tags, measure, validate_split_stack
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


def fast_path(prompt):
    command = re.sub(r"[^\w\s]", "", prompt.lower()).strip()
    command = " ".join(command.split())
    command = command.removeprefix("please ").removeprefix("make it ")
    if command in {"blur fit","blurfit","crop"}:
        return SetLayout(op="set_layout",mode="crop" if command=="crop" else "blur_fit")
    if command in {"swap panels","swap top and bottom","unmerge"}:
        return ReverseSplit(op="reverse_split_action",action="unmerge" if command=="unmerge" else "swap_panels")
    if command in {"make static","lock camera","no zoom","split here","reset to ai"}:
        return command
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

    def complete(self, work, image, context, prompt, labels):
        if self.timer:
            self.timer.cancel()
        self.generation += 1
        try:
            if self.server is None:
                self.server = self.stack.enter_context(local_server(
                    Path(work)/"ai_editor.log",None,MODEL_NAME,image_tokens=448))
            base,model = self.server
            result = request(base,"/v1/chat/completions",{
                "model":model,"temperature":0,"max_tokens":768,"cache_prompt":True,
                "response_format":{"type":"json_schema","json_schema":{
                    "name":"AIEditPlan","strict":True,"schema":response_schema(labels,prompt)}},
                "messages":[{"role":"system","content":SYSTEM},{"role":"user","content":[
                    {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+base64.b64encode(image).decode()}},
                    {"type":"text","text":context+"\nEditorial request: "+prompt}]}]})
            return AIEditPlan.model_validate_json(result["choices"][0]["message"]["content"])
        except Exception:
            self.close()
            raise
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
                labels[next_id] = VisibleTrack(shot_id,key,subject.get("cast_id"),shirt)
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
    context = f"Current shot {sid}, frame {frame}, layout {entry['mode']}."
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
        f"[{n}] shot {ref.shot_id}, cast {ref.cast_id or 'unknown'}"
        +(f", {ref.shirt} shirt cue" if ref.shirt else "") for n,ref in labels.items()) or "none")+"."
    if focus := next((n for n,ref in labels.items()
                      if ref.shot_id==sid and list(ref.key)==entry.get("selected_track")),None):
        context += f" The current selected track is [{focus}]."
    return cv2.imencode(".jpg",main,[cv2.IMWRITE_JPEG_QUALITY,90])[1].tobytes(), context, labels


def trim(entry, start, end):
    result = {**entry,"start":start,"end":end}
    if start==entry["start"] and end==entry["end"]:
        return result
    if entry.get("keyframes") and entry.get("interpolation")!="static":
        frames = np.arange(start,end+1)
        write_path(result,frames,np.array([pose(entry,int(frame)) for frame in frames]))
    return result


def next_id(rows):
    return 1+max(e["id"] for row in rows for e in [row,*(row.get("merged_from_entries") or [])])


def adjust_camera(entry, frame, action, panel):
    camera = entry
    if entry["mode"]=="split_stack":
        index = {"top":0,"bottom":1,"active":panel}[action.panel if isinstance(action,NudgeCrop) else "active"]
        side = ("top","bottom")[index]
        if entry.get("split_kind")=="cross_shot":
            camera = entry[side+"_panel"]
            frame = resolve_panel_frame(entry,side+"_panel",frame)
        else:
            camera = entry[side+"_box"]
    if entry["mode"]=="blur_fit":
        raise EditUnavailable("Switch to Crop before adjusting the camera.")
    base = camera.get("box",camera)
    if action=="make static" or action=="lock camera":
        current = pose({**camera,**base},frame)
        base.update(zip(("x","y","zoom"),current))
        if "start" in camera:
            camera.update(keyframes=[],interpolation="static")
        return "Locked the camera at the playhead."
    for p in (base,*camera.get("keyframes",[])):
        if action=="no zoom":
            p.update(zoom=1.,y=.5)
        else:
            p.update(x=max(0.,min(1.,p.get("x",.5)+action.dx)),
                     y=max(0.,min(1.,p.get("y",.5)+action.dy)),
                     zoom=max(1.,min(1.4,p.get("zoom",1.)+action.dzoom)))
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

    def reframe(entry, op, shirt=None):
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
        if op.framing=="wider_action" or re.search(r"\bno zoom\b",prompt,re.I):
            zoom = 1.
        motion = "static" if re.search(r"\b(?:locked camera|lock camera|make static)\b",prompt,re.I) else op.motion
        solve_entry(entry,shot,group,h*9/16/w,float(Fraction(plan["fps"])),plan["style"],
                    {"zoom":zoom,"follow_mode":motion,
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
            elif op.mode!="split_stack":
                row.update(split_kind=None,ots_override=False)
            row["mode"] = op.mode
            reply = f"Switched to {op.mode.replace('_',' ')}."
        elif isinstance(op,ReframeTrack):
            if row.get("split_kind")=="cross_shot":
                raise EditUnavailable("Unmerge the reverse-angle split before reframing a source track.")
            reply = reframe(row,op,shirts[0] if len(shirts)==1 else None)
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
            reply = adjust_camera(row,frame,op,panel)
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
