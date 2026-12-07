"""Versioned JSON contracts shared by the engine and Studio."""
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, TypeAdapter, field_validator, model_validator

from .media import read

VERSION = 6
Unit = Annotated[float, Field(ge=0, le=1)]
Frame = Annotated[int, Field(ge=0)]
Rect = Annotated[tuple[Frame, Frame, Annotated[int, Field(gt=0)], Annotated[int, Field(gt=0)]],
                 BeforeValidator(lambda value: tuple(value) if isinstance(value,list) else value)]
Style = Literal["cinema_balanced","dynamic_action","dialogue_tight","documentary_steady"]


class Contract(BaseModel):
    model_config = ConfigDict(strict=True, extra="allow", allow_inf_nan=False)


class VideoGeometry(Contract):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    active_x: Frame = 0
    active_y: Frame = 0
    active_w: int | None = Field(default=None, gt=0)
    active_h: int = Field(gt=0)
    crop_w: int = Field(gt=0)
    fps: str
    source: str
    first: Frame
    frames: int = Field(gt=0)
    audio: bool
    vfr_normalized: bool = False
    source_fps_raw: str | None = None

    @field_validator("fps")
    @classmethod
    def positive_rate(cls, value):
        try:
            if Fraction(value)>0:
                return value
        except (ValueError,ZeroDivisionError):
            pass
        raise ValueError("fps must be a positive rational value")

    @model_validator(mode="after")
    def active_bounds(self):
        if self.active_x+(self.active_w or self.width)>self.width or self.active_y+self.active_h>self.height:
            raise ValueError("Active rectangle lies outside the source video")
        return self


class Detection(Contract):
    id: int
    sample: Frame
    frame: Frame
    x: float
    y: float
    w: float = Field(ge=0)
    h: float = Field(ge=0)
    confidence: Unit


class FaceDet(Detection):
    score: Unit
    cast_id: str | None = None


class ObjectDet(Detection):
    class_id: int
    score: float


class PoseSignal(Contract):
    frame: Frame
    eye_x: Unit
    eye_y: Unit
    facing: Literal["left","center","right"]
    face_visible: bool


class SaliencySample(Contract):
    sample: Frame
    energy: list[float]
    peaks: list[Unit] = Field(default_factory=list)


class TextRegion(Contract):
    frame: Frame | None = None
    x: Unit
    y: Unit
    w: Unit
    h: Unit
    text: str = ""

    @model_validator(mode="before")
    @classmethod
    def legacy_edges(cls,value):
        if isinstance(value,list) and len(value)==4:
            x,y,right,bottom = value
            return {"x":x,"y":y,"w":max(0.,right-x),"h":max(0.,bottom-y)}
        return value


class SpeakerSpan(Contract):
    start: Frame
    end: Frame
    speaker: str
    confidence: Unit | None = None


class Direction(Contract):
    model_config = ConfigDict(strict=True, extra="forbid")
    shot_intent: Literal["dialogue_speaker","silent_reaction","action_focus",
                         "group_wide","establishing_wide","title_or_text"]
    selected_track_id: int | None = None
    gaze_direction: Literal["left","center","right"]
    layout: Literal["crop","blur_fit"]
    confidence: Unit
    reason: str = Field(min_length=1,max_length=200)


class PointSample(Contract):
    frame: Frame
    x: Unit
    y: Unit
    visibility: Unit


class PointTrack(Contract):
    subject: list[str | int] = Field(min_length=2,max_length=2)
    samples: list[PointSample]


class NarrativeContext(Contract):
    scene_id: Frame = 0
    transcript: str = ""
    audio_speakers: list[SpeakerSpan] = Field(default_factory=list)
    scene_lead: str | None = None


class ShotRecord(NarrativeContext):
    shot_id: Frame
    start: Frame
    end: Frame
    transition_in: Literal["none","hard","gradual"] = "hard"
    active_rect: Rect | None = None
    proxy_samples: tuple[Frame,Frame] | None = None
    faces: list[FaceDet] = Field(default_factory=list)
    objects: list[ObjectDet] = Field(default_factory=list)
    pose: list[PoseSignal] = Field(default_factory=list)
    saliency: list[SaliencySample] = Field(default_factory=list)
    text_regions: list[TextRegion] = Field(default_factory=list)
    direction: Direction | None = None
    point_track: PointTrack | None = None

    @model_validator(mode="after")
    def ordered(self):
        if self.end<self.start:
            raise ValueError("Shot ends before it starts")
        return self


class TracksDocument(VideoGeometry):
    schema_version: Literal[6] = VERSION
    version: Literal[6] = VERSION
    shots: list[ShotRecord]

    @model_validator(mode="after")
    def contiguous_shots(self):
        first = self.first
        for i,shot in enumerate(self.shots):
            if shot.start!=first or shot.shot_id!=i:
                raise ValueError("Shot IDs and frame ranges must be contiguous")
            first = shot.end+1
        if first!=self.first+self.frames:
            raise ValueError("Shots must cover the analyzed source span")
        return self


class SplitBox(Contract):
    x: Unit = .5
    y: Unit = .5
    zoom: float = Field(default=1.,ge=1,le=1.4)


class Keyframe(SplitBox):
    t_norm: Unit


class PlanEntry(SplitBox):
    id: Frame
    shot_id: Frame
    start: Frame
    end: Frame
    mode: Literal["crop","blur_fit","split_stack"]
    source: str = "ai"
    interpolation: Literal["static","linear","ease_in_out"] = "static"
    keyframes: list[Keyframe] = Field(default_factory=list)
    top_box: SplitBox | None = None
    bottom_box: SplitBox | None = None
    active_rect: Rect | None = None
    approved: bool = False
    needs_review: bool = False

    @model_validator(mode="after")
    def valid_entry(self):
        if self.end<self.start:
            raise ValueError("Shot ends before it starts")
        times = [point.t_norm for point in self.keyframes]
        if times!=sorted(set(times)):
            raise ValueError("Keyframe times must be unique and strictly increasing")
        if self.mode=="split_stack" and (self.source!="manual_ui" or not self.top_box or not self.bottom_box):
            raise ValueError("Split-stack requires two boxes and must be created manually in Studio")
        return self


class ReframePlan(VideoGeometry):
    schema_version: Literal[6] = VERSION
    version: int = VERSION
    style: Style = "cinema_balanced"
    entries: list[PlanEntry]

    @model_validator(mode="after")
    def timeline(self):
        cursor,ids = self.first,set()
        for entry in self.entries:
            if entry.id in ids or entry.start<cursor or entry.end>=self.first+self.frames:
                raise ValueError("Timeline IDs must be unique and source spans ordered and disjoint")
            ids.add(entry.id)
            cursor = entry.end+1
        return self


class QCReport(Contract):
    schema_version: Literal[6] = VERSION
    breakdown: dict[str,int]
    flagged_shots: Frame
    flagged_entries: Frame
    entries: list[dict]
    crop_subject_coverage: Unit | None = None
    crop_empty_space: Unit | None = None


class RunReport(Contract):
    schema_version: Literal[6] = VERSION
    source: str
    first: Frame
    frames: Frame
    shots: Frame
    entries: Frame
    flagged_shots: Frame
    flagged_entries: Frame
    timings: dict[str,float]


def normalized_rect(value):
    return tuple(value) if value is not None else None


def tracks_contract(data):
    shots = [{**s,"shot_id":i,"active_rect":normalized_rect(s.get("active_rect")),
              "proxy_samples":normalized_rect(s.get("proxy_samples"))} for i,s in enumerate(data["shots"])]
    return TracksDocument.model_validate({**data,"version":VERSION,"schema_version":VERSION,"shots":shots})


def load_tracks(work_dir):
    for version in (6,5,3):
        path = Path(work_dir)/f"tracks_v{version}.json"
        if path.is_file():
            return tracks_contract(read(path)).model_dump(mode="json",exclude_none=True)
    return None


def plan_contract(data):
    entries = [{**e,"active_rect":normalized_rect(e.get("active_rect"))} for e in data["entries"]]
    return ReframePlan.model_validate({**data,"entries":entries})


EntryList = TypeAdapter(list[PlanEntry])
