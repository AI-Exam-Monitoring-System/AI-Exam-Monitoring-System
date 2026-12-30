from typing import Literal
from pydantic import BaseModel, Field

ObjectLabel = Literal["person", "phone", "book", "earphone"]
Direction = Literal["forward", "left", "right", "down"]
GazeDirection = Literal["screen", "left", "right", "down"]
Box = tuple[float, float, float, float]
Point = tuple[float, float]

class Detection(BaseModel):
    label: ObjectLabel
    conf: float = Field(ge=0, le=1)
    box: Box

class Face(BaseModel):
    conf: float = Field(ge=0, le=1)
    box: Box

class Head(BaseModel):
    label: Direction
    conf: float = Field(ge=0, le=1)

class Gaze(BaseModel):
    label: GazeDirection
    conf: float = Field(ge=0, le=1)

class FrameResult(BaseModel):
    student_id: str = Field(min_length=1)
    time: float = Field(ge=0)
    objects: list[Detection] = Field(default_factory=list)
    faces: list[Face] = Field(default_factory=list)
    landmarks: list[Point] = Field(default_factory=list)
    head: Head | None = None
    gaze: Gaze | None = None
