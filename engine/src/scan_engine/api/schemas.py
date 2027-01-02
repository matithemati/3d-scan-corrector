"""Everything that crosses the process boundary. TypeScript types are generated from these."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..geometry.deform import Change, Reach, Region, Side


class ApiModel(BaseModel):
    # Fields with defaults are always sent, so the generated types mark them as present.
    model_config = ConfigDict(extra="forbid", json_schema_serialization_defaults_required=True)


class Health(ApiModel):
    status: Literal["ok"] = "ok"
    version: str
    python: str
    platform: str


# ---- scans ---------------------------------------------------------------------------------------

Role = Literal["body", "face"]
# Everything that can be shown. "before" is the body scan as it went into the merge, as sharp around the
# head as the merged model; "refined" is the merged model with the corrections that are switched on;
# "export" is the last exported file at life size.
Model = Literal["body", "face", "merged", "before", "rebuilt", "refined", "export"]
Axis = Literal["+x", "-x", "+y", "-y", "+z", "-z"]
Unit = Literal["mm", "cm", "m", "in"]
Encoding = Literal["binary", "ascii"]
Size = tuple[float, float, float]


class ScanSettings(ApiModel):
    """How the raw file is turned into a clean scan. Detected on import, then up to the user."""

    up: Axis
    facing: Axis
    unit: Unit
    correction: float = Field(default=1.0, gt=0.001, lt=1000)  # extra scale to match the real height
    remove_floor: bool = True
    remove_islands: bool = True

    @model_validator(mode="after")
    def _right_angle(self) -> ScanSettings:
        if self.up[1] == self.facing[1]:
            raise ValueError("The up and facing directions must be at a right angle")
        return self


class Diagnostics(ApiModel):
    """Findings on the raw file, before any cleaning."""

    encoding: Encoding
    triangles: int
    raw_vertices: int
    welded_vertices: int
    size: Size  # in file units
    degenerate_faces: int
    duplicate_faces: int
    boundary_edges: int
    boundary_loops: int
    non_manifold_edges: int
    inconsistent_edges: int
    components: int
    small_components: int
    inside_out: bool
    watertight: bool
    # Slow checks, filled in by a separate job.
    self_intersecting_faces: int | None = None
    non_manifold_vertices: int | None = None


class Detected(ApiModel):
    settings: ScanSettings
    orientation_from: Literal["face", "shape", "assumed"]
    unit_clear: bool


class CleanScan(ApiModel):
    """The scan after applying the settings, in millimetres."""

    triangles: int
    vertices: int
    size: Size  # width, height, depth
    median_edge: float
    floor_found: bool
    floor_removed: bool
    islands_removed: int
    boundary_loops: int
    watertight: bool


class Scan(ApiModel):
    role: Role
    revision: str  # changes whenever the clean mesh does
    source_name: str
    settings: ScanSettings
    detected: Detected
    diagnostics: Diagnostics
    clean: CleanScan


# ---- merged model ---------------------------------------------------------------------------------

Point = tuple[float, float, float]
_Number = Annotated[float, Field(ge=-1e5, le=1e5, allow_inf_nan=False)]
Finite = tuple[_Number, _Number, _Number]
PinName = Literal["eye_right", "eye_left", "nose", "chin", "mouth_right", "mouth_left"]


class Pin(ApiModel):
    """The same spot on both cleaned scans, in millimetres."""

    name: PinName
    face: Point
    body: Point


class MergeSettings(ApiModel):
    seam_offset_mm: float = Field(default=0.0, ge=-15, le=10)  # positive takes in more of the face scan
    pins: list[Pin] | None = Field(default=None, max_length=6)  # None finds the face automatically


class MergedModel(ApiModel):
    revision: str
    # The scans it was made from. If theirs have changed since, it is out of date.
    body_revision: str
    face_revision: str
    settings: MergeSettings
    fit_mm: float  # median distance between the two faces after lining them up
    fit_most_mm: float
    face_scale: float
    seam_step_mm: float  # typical height difference the blend had to bridge
    seam: list[Point]  # closed line
    head: Point  # centre of the head, for close-up views
    triangles: int
    size: Size
    holes_filled: int
    crossings_fixed: int


# ---- hair and shoes -------------------------------------------------------------------------------


Source = Literal["scan", "local", "meshy"]  # as scanned, made on this computer, or made by Meshy


class RebuildSettings(ApiModel):
    hair: float = Field(default=1.0, ge=0, le=2)  # how strongly the strands stand out; 0 leaves it as scanned
    hair_from: Literal["local", "meshy"] = "local"
    shoes: Source = "local"
    hands: Source = "scan"

    @field_validator("shoes", mode="before")
    @classmethod
    def _was_a_switch(cls, value: object) -> object:
        """Projects of older versions."""
        return {True: "local", False: "scan"}.get(value, value) if isinstance(value, bool) else value

    @property
    def sends(self) -> bool:
        """Whether pictures go to Meshy."""
        return "meshy" in (self.shoes, self.hands) or (self.hair > 0 and self.hair_from == "meshy")

    @property
    def any_but_hands(self) -> bool:
        return self.hair > 0 or self.shoes != "scan"

    def needs_photos(self, close_ups: set[Subject]) -> bool:
        """Whether photos of the whole person are needed, given what there are photos of on their own."""
        return (
            self.hair > 0
            or (self.shoes != "scan" and "shoes" not in close_ups)
            or (self.hands == "meshy" and "hands" not in close_ups)
        )

    @property
    def any(self) -> bool:
        return self.any_but_hands or self.hands != "scan"


class Rebuilt(ApiModel):
    """The merged model with hair, shoes and hands made anew. Corrections are applied on top of it."""

    merged_revision: str
    revision: str
    settings: RebuildSettings
    photos: list[str]  # that were used
    hair_seen: float | None  # share of the hair that a photo shows; None if it was left as scanned
    hands: list[Literal["left", "right"]] = []  # that were made anew
    credits: int = 0  # that Meshy charged for it
    triangles: int
    size: Size


# ---- export ---------------------------------------------------------------------------------------


class ExportSettings(ApiModel):
    height_mm: float | None = Field(default=None, ge=10, le=5000)  # None keeps life size
    triangles: int | None = Field(default=None, ge=10_000)  # None keeps all
    face_detail: float = Field(default=0.0, ge=0, le=1)  # deepens facial features so they survive shrinking
    format: Literal["stl", "obj", "glb"] = "stl"
    encoding: Encoding = "binary"  # of an STL
    # STL and OBJ files don't say which unit they use; slicers assume millimetres. GLB is always in metres
    # with Y up.
    unit: Unit = "mm"
    up: Literal["y", "z"] = "z"
    textured: bool = False  # with the colours of the photos; not in an STL
    texture_px: Literal[2048, 4096, 8192] = 4096

    @model_validator(mode="after")
    def _can_hold_colours(self) -> ExportSettings:
        if self.textured and self.format == "stl":
            raise ValueError("An STL file can't hold colours")
        return self


class ExportedModel(ApiModel):
    revision: str
    merged_revision: str  # revision of the model it was made from, refined or not
    settings: ExportSettings
    path: str
    others: list[str] = []  # files that belong to it: an OBJ keeps its material and image separately
    file_bytes: int  # of all files together
    triangles: int
    size_mm: Size  # width, height, depth of the person
    scale: float  # 0.1 is a tenth of life size
    deviation_mm: float  # in the exported size: 99% of the surface moved less than this by simplifying


# ---- photos --------------------------------------------------------------------------------------

Angle = Literal[
    "front",
    "left_three_quarter",
    "right_three_quarter",
    "left_profile",
    "right_profile",
    "back",
]
Framing = Literal["close_up", "upper_body", "full_body"]


FaceRegion = Literal["forehead", "brows", "eyes", "nose", "cheeks", "mouth", "jaw", "chin"]


MeasureKind = Literal["right", "up", "wider", "taller", "outline"]


class Measure(ApiModel):
    """How the photo differs from the model. Right and up are as seen in the photo; a positive outline
    means that the person reaches further out in the photo."""

    kind: MeasureKind
    mm: float
    unsure_mm: float  # smaller differences than about twice this mean nothing


class Difference(ApiModel):
    region: FaceRegion
    expression: bool  # follows the expression, which is kept as scanned
    measures: list[Measure]


class PhotoPin(ApiModel):
    """The same spot on the model (millimetres) and in the photo (pixels)."""

    model: tuple[float, float, float]
    photo: tuple[float, float]


class PhotoCamera(ApiModel):
    """Where the photo was taken from, in the space of the model."""

    eye: tuple[float, float, float]
    target: tuple[float, float, float]
    up: tuple[float, float, float]
    focal_px: float


class PhotoMatch(ApiModel):
    merged_revision: str  # revision of the model it was measured against, refined or not
    angle: Angle  # the tag it was made with
    lens_35mm: float | None  # chosen by the user
    pins: list[PhotoPin]
    head: PhotoCamera
    body: PhotoCamera | None  # people stand differently, so the body gets its own; None if out of sight
    head_box: tuple[float, float, float, float]  # part of the photo to show for the head
    landmark_mm: float | None
    outline_mm: float | None
    sure: bool
    px_per_mm: float  # at the head
    differences: list[Difference]


Subject = Literal["person", "hands", "shoes"]


class PhotoTags(ApiModel):
    angle: Angle
    framing: Framing
    side: Literal["left", "right", "both"] = "both"  # which hands or shoes a close-up of them shows


class Photo(ApiModel):
    id: str
    source_name: str
    width: int
    height: int
    tags: PhotoTags
    confirmed: bool  # detected with confidence, or set by the user
    face_px: int
    focal_35mm: float | None
    of: Subject = "person"  # photos of nothing but hands or shoes are never matched with the whole model
    match: PhotoMatch | None = None


# ---- refinement ----------------------------------------------------------------------------------

Language = Literal["pl", "en"]
ClaudeModel = Literal["claude-sonnet-5-6", "claude-opus-5-6"]
Outcome = Literal[
    "kept",
    "too_small",  # not worth doing
    "contradicted",  # the measurements say the opposite
    "worse",  # made the measurements worse
    "not_better",  # undone after comparing before and after
    "unchecked",  # undone because the comparison couldn't be made
    "impossible",
    "too_far",
]
Verdict = Literal["before", "after", "same"]


class PencilStroke(ApiModel):
    """Marks everything within `radius` of these places on the surface. Where a stroke went around a place,
    they also fill it."""

    points: list[Finite] = Field(min_length=1, max_length=6000)
    radius: float = Field(ge=2, le=40)


class MarkedArea(ApiModel):
    strokes: list[PencilStroke] = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def _not_endless(self) -> MarkedArea:
        if sum(len(s.points) for s in self.strokes) > 8000:
            raise ValueError("Too much is marked at once")
        return self


class Fix(ApiModel):
    """One correction with everything needed to repeat it."""

    id: str
    region: Region
    change: Change
    side: Side
    reach: Reach
    photo: str | None  # the photo that shows it best
    confidence: Literal["low", "medium", "high"]
    reason: str  # Claude's words
    asked_mm: float
    mm: float  # as decided by measuring
    on: bool
    outcome: Outcome
    measured: bool  # the photos themselves confirm the direction
    user_mm: float | None = None  # set by the user instead of `mm`
    points: list[Point] = []
    moves: list[Point] = []
    radius: float = 12.0
    area: MarkedArea | None = None  # nothing outside it moves; on the model before any change


class RegionScore(ApiModel):
    region: str
    score: int  # 0 to 10
    note: str


class RefinePass(ApiModel):
    number: int
    model: str
    scores: list[RegionScore]  # before the pass
    fixes: list[Fix]
    error_before: float  # how far the measurements are off beyond their uncertainty; 0 is as good as it gets
    error_after: float | None  # None if there was nothing to try
    verdict: Verdict | None  # which Claude found closer to the photos, not knowing which was which
    verdict_reason: str
    dollars: float
    marked: bool = False  # only about a place that the user marked
    wish: str = ""  # what the user wrote about it


class Touch(ApiModel):
    """A change the user made by hand, with everything needed to repeat it. Applied after all corrections."""

    id: str = Field(pattern=r"^[\w-]{1,40}$")
    tool: Literal["smooth", "raise", "lower", "move"]
    points: list[Finite] = Field(min_length=1, max_length=400)  # the path on the surface
    ways: list[Finite] = Field(default=[], max_length=400)  # which way each point goes; not for smoothing
    radius: float = Field(ge=2, le=40)
    amount: float = Field(gt=0, le=12)  # mm; for smoothing the share of the bumps to remove, up to 1
    on: bool = True

    @model_validator(mode="after")
    def _directions(self) -> Touch:
        if len(self.ways) != (0 if self.tool == "smooth" else len(self.points)):
            raise ValueError("A stroke needs a direction at each point, and smoothing needs none")
        return self


class Refinement(ApiModel):
    merged_revision: str
    base_revision: str | None = None  # of the rebuilt model it starts from; None starts from the merged one
    revision: str | None  # None while no correction is switched on; then the model it starts from is current
    passes: list[RefinePass]
    stopped: str  # why the last run ended
    dollars: float  # spent on all runs
    touches: list[Touch] = []  # in the order they were made


# ---- texture --------------------------------------------------------------------------------------


class Texture(ApiModel):
    """The colours of the photos on the model."""

    revision: str
    model_revision: str  # revision of the model it was made for, refined or not
    photos: list[str]  # that were used
    filled: float  # share of the surface that no photo shows


class KeyStatus(ApiModel):
    saved: bool


class SaveKeyRequest(ApiModel):
    key: str


class TestKeyRequest(ApiModel):
    model: ClaudeModel


class MeshyBalance(ApiModel):
    credits: int


class Estimate(ApiModel):
    photos: int  # how many can take part
    usual_dollars: float
    most_dollars: float


# ---- project and jobs ----------------------------------------------------------------------------


class Project(ApiModel):
    name: str
    path: str
    body: Scan | None = None
    face: Scan | None = None
    merged: MergedModel | None = None
    rebuilt: Rebuilt | None = None
    refined: Refinement | None = None
    texture: Texture | None = None
    exported: ExportedModel | None = None
    photos: list[Photo] = []


class OpenProjectRequest(ApiModel):
    path: str
    create: bool = False


class ImportScanRequest(ApiModel):
    kind: Literal["import_scan"]
    role: Role
    path: str
    weld_tolerance_mm: float = Field(default=0.01, ge=0, le=5)


class PrepareScanRequest(ApiModel):
    kind: Literal["prepare_scan"]
    role: Role
    settings: ScanSettings


class CheckScanRequest(ApiModel):
    kind: Literal["check_scan"]
    role: Role


class MergeRequest(ApiModel):
    kind: Literal["merge"]
    settings: MergeSettings


class ExportRequest(ApiModel):
    kind: Literal["export"]
    path: str
    settings: ExportSettings


class ImportPhotosRequest(ApiModel):
    kind: Literal["import_photos"]
    paths: list[str] = Field(min_length=1, max_length=50)
    of: Subject = "person"


class MatchPhotosRequest(ApiModel):
    kind: Literal["match_photos"]
    photo: str | None = None  # None matches every photo that has no up-to-date match
    lens_35mm: float | None = Field(default=None, ge=8, le=400)
    pins: list[PhotoPin] = Field(default=[], max_length=12)

    @model_validator(mode="after")
    def _one_photo(self) -> MatchPhotosRequest:
        if self.photo is None and (self.pins or self.lens_35mm):
            raise ValueError("Pins and a lens belong to one photo")
        if self.pins and len(self.pins) < 4:
            raise ValueError("Place at least 4 pins")
        return self


class RefineRequest(ApiModel):
    kind: Literal["refine"]
    model: ClaudeModel
    passes: int = Field(ge=1, le=5)
    fallback: bool  # let another Claude model answer if the chosen one declines
    most_dollars: float = Field(gt=0, le=100)  # what the user agreed to; no request may exceed it
    language: Language = "en"  # that Claude explains its corrections in
    area: MarkedArea | None = None  # on the current model; only this place is looked at and corrected
    wish: str = Field(default="", max_length=300)  # what the user says is wrong there

    @model_validator(mode="after")
    def _once(self) -> RefineRequest:
        if self.area and self.passes > 1:
            raise ValueError("A marked area is corrected in one pass")
        if self.wish and not self.area:
            raise ValueError("What is wrong belongs to a marked area")
        return self


class EvenRequest(ApiModel):
    """Evens out a place that the user marked, on this computer."""

    kind: Literal["even"]
    area: MarkedArea  # on the current model


class FixSetting(ApiModel):
    on: bool
    mm: float | None = Field(default=None, ge=0.1, le=15)  # None is the amount that was measured


class AdjustRequest(ApiModel):
    """Changes what is applied to the merged model. Anything not mentioned stays as it is."""

    kind: Literal["adjust"]
    fixes: dict[str, FixSetting] = Field(default={}, max_length=400)
    touches: list[Touch] | None = Field(default=None, max_length=500)  # all of them, in order


class RebuildRequest(ApiModel):
    """Makes hair, shoes and hands anew. With all switched off, they are as scanned again."""

    kind: Literal["rebuild"]
    settings: RebuildSettings
    may_send: bool = False  # the user agreed to send pictures to Meshy and to pay for it, this time


class PaintRequest(ApiModel):
    kind: Literal["paint"]
    photos: list[str] | None = Field(default=None, min_length=1, max_length=50)  # None uses all that fit well


JobRequest = Annotated[
    ImportScanRequest
    | PrepareScanRequest
    | CheckScanRequest
    | MergeRequest
    | ExportRequest
    | ImportPhotosRequest
    | MatchPhotosRequest
    | RefineRequest
    | EvenRequest
    | AdjustRequest
    | RebuildRequest
    | PaintRequest,
    Field(discriminator="kind"),
]
JobState = Literal["queued", "running", "succeeded", "failed", "cancelled"]


class JobStatus(ApiModel):
    id: str
    kind: str
    state: JobState
    progress: float = Field(default=0.0, ge=0, le=1)
    message: str = ""
    notes: list[str] = []  # partial problems, such as one photo out of five that couldn't be read
    error: str | None = None
