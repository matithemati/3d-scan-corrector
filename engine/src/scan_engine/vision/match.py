"""Matches one photo with the model: finds the camera, then measures where the two differ."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ..api.schemas import Angle, Difference, FaceRegion, Measure, MeasureKind
from .camera import (
    FOCAL_UNSURE,
    RIGID,
    STYLES,
    Evidence,
    Fit,
    Pairs,
    Pose,
    Vec,
    fit_pose,
    focal_px,
    landmarks_on,
    look,
    looking,
    match_outline,
    outline_of,
)
from .detect import BACKGROUND, FACE_SKIN, HAIR, head_box, largest, segment, steady_landmarks
from .render import Renderer

YAW: dict[Angle, float] = {
    "front": 0,
    "left_three_quarter": 45,
    "right_three_quarter": -45,
    "left_profile": 90,
    "right_profile": -90,
    "back": 180,
}
UNSTEADY = 0.012  # landmarks jumping by more than this share of the face are useless
OUTLINE_FLOOR_MM = 0.6  # what remains when a scan is compared with a picture of itself
LANDMARK_FLOOR_MM = 0.8  # skin and clay don't look the same to the detector, whatever the light

# Landmarks that describe each part of the face.
REGIONS: dict[FaceRegion, list[int]] = {
    "forehead": [10, 151, 9, 8, 109, 338, 67, 297, 69, 299, 108, 337],
    "brows": [46, 52, 53, 55, 63, 65, 66, 70, 105, 107, 276, 282, 283, 285, 293, 295, 296, 300, 334, 336],
    "eyes": [33, 133, 362, 263, 130, 359, 243, 463],
    "nose": [1, 2, 4, 5, 6, 19, 45, 48, 64, 94, 97, 98, 115, 168, 195, 197, 220, 275, 278, 294, 326, 327]
    + [344, 440],
    "cheeks": [50, 280, 205, 425, 187, 411, 123, 352, 117, 346, 116, 345, 93, 323, 132, 361],
    "mouth": [0, 13, 14, 17, 37, 39, 40, 61, 84, 91, 146, 181, 185, 267, 269, 270, 291, 314, 321, 375, 405]
    + [409],
    "jaw": [58, 172, 136, 150, 288, 397, 365, 379],
    "chin": [152, 175, 199, 200, 171, 396],
}
# Here the detector's points sit on the edge of the face, where they mean little. The outline is measured.
OUTLINE_ONLY: set[FaceRegion] = {"forehead", "cheeks", "jaw"}
# These follow the expression, which stays as it was scanned.
EXPRESSION: set[FaceRegion] = {"cheeks", "mouth"}


KINDS: tuple[MeasureKind, ...] = ("right", "up", "wider", "taller", "outline")


class MatchError(ValueError):
    """This photo can't be matched. The message is shown to the user."""


@dataclass(slots=True)
class Model:
    """The merged model with everything the matching needs to know about it."""

    rays: Renderer
    landmarks: Vec  # (478, 3), nan where unknown
    head: Vec
    neck: Vec


@dataclass(slots=True)
class PhotoEvidence:
    head: Evidence
    spread: Vec | None  # per landmark, pixels
    body: Evidence | None
    person: NDArray[np.bool_]  # whole photo
    face_at: Vec
    face_tall: float


@dataclass(slots=True)
class PhotoFit:
    head: Fit
    body: Pose | None
    evidence: PhotoEvidence
    differences: list[Difference]
    sure: bool


def neck_of(vertices: Vec, head: Vec, face_height: float) -> Vec:
    """The point the head turns on: the middle of the neck, a little below the chin."""
    v = vertices - (head - [0, 0.85 * face_height, 0])
    near = (np.abs(v[:, 1]) < 10) & (np.hypot(v[:, 0], v[:, 2]) < 0.7 * face_height)
    if near.sum() < 50:
        return np.asarray(head - [0, 0.85 * face_height, 0.1 * face_height])
    lo, hi = np.percentile(vertices[near], [2, 98], axis=0)
    return np.asarray((lo + hi) / 2)


def _around(points: Vec, width: int, height: int) -> tuple[int, int, int, int]:
    middle, r = points.mean(axis=0), max(40.0, 0.9 * float(np.ptp(points, axis=0).max()))
    x0, y0 = np.maximum(middle - r, 0).astype(int)
    x1, y1 = np.minimum(middle + r, [width, height]).astype(int)
    return int(x0), int(y0), int(x1), int(y1)


def read_photo(rgb: NDArray[np.uint8], pins: Vec | None = None) -> PhotoEvidence:
    """`pins` are pixels; with them a photo can be used even if no face is found in it."""
    h, w = rgb.shape[:2]
    everything = segment(rgb)
    person = everything[..., BACKGROUND] < 0.5
    box = head_box(everything)
    if box is not None:
        crop = (max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3]))
        x0, y0, x1, y1 = crop
        labels = segment(rgb[y0:y1, x0:x1]).argmax(axis=-1)  # a closer look
        skin = largest(labels == FACE_SKIN)
        if skin.sum() > 200:
            person[y0:y1, x0:x1] = labels != BACKGROUND
            return gather(person, skin, crop, steady_landmarks(rgb, crop), labels == HAIR)
    if pins is None:
        raise MatchError("No face was found in this photo.")
    none = np.zeros((0, 2))
    tall = max(1.0, float(np.ptp(pins, axis=0).max()))
    return PhotoEvidence(
        Evidence(_around(pins, w, h), None, none, none), None, None, person, pins.mean(axis=0), tall
    )


def gather(
    person: NDArray[np.bool_],
    skin: NDArray[np.bool_],
    crop: tuple[int, int, int, int],
    landmarks: tuple[Vec, Vec] | None,
    hair: NDArray[np.bool_] | None = None,
) -> PhotoEvidence:
    """Turn masks into outlines. `person` covers the whole photo, `skin` only the crop around the head."""
    from scipy.ndimage import binary_dilation

    h, w = person.shape
    x0, y0, x1, y1 = crop
    inside = person[y0:y1, x0:x1]
    rows, columns = np.nonzero(skin)
    # Hair is never the same twice, so only skin that borders on the background counts.
    bare = binary_dilation(skin, iterations=2) & ~binary_dilation(inside & ~skin, iterations=3)
    outline, normals = outline_of(inside, bare)
    if landmarks and np.median(landmarks[1][RIGID]) > UNSTEADY * np.ptp(rows):
        landmarks = None  # they jump around, so the detector is guessing

    strands = None
    if hair is not None:
        high = np.zeros_like(hair)
        high[: round(float(np.percentile(rows, 60)))] = True  # above the ears; a ponytail swings
        near = binary_dilation(largest(hair), iterations=2) & ~binary_dilation(skin, iterations=3)
        line, out = outline_of(inside, near & high)
        strands = line + np.array([x0, y0]), out

    body = None
    below = np.zeros_like(person)
    below[min(h - 1, y0 + rows.max() + round(0.15 * np.ptp(rows))) :] = True
    inner = np.zeros_like(person)
    inner[3:-3, 3:-3] = True  # the edge of the photo is not an outline
    line, out = outline_of(person, below & inner)
    if len(line) > 200:
        every = max(1, len(line) // 1500)
        ys, xs = np.nonzero(person)
        # Some room around the person, or a model that sticks out would seem to end at the edge.
        room = round(0.15 * np.ptp(ys))
        area = (int(xs.min()) - room, y0, int(xs.max()) + room, int(ys.max()) + room)
        soles = float(ys.max() + 1) if ys.max() < h - 4 else None
        body = Evidence(area, None, line[::every], out[::every], soles=soles)
    return PhotoEvidence(
        head=Evidence(
            crop, landmarks[0] if landmarks else None, outline + np.array([x0, y0]), normals, strands
        ),
        spread=landmarks[1] if landmarks else None,
        body=body,
        person=person,
        face_at=np.array([columns.mean() + x0, rows.mean() + y0]),
        face_tall=float(np.ptp(rows)),
    )


def _starts(angle: Angle) -> list[float]:
    middle = YAW[angle]
    turn = 15 if angle == "front" else 20
    return [middle, middle - turn, middle + turn]


def match_photo(
    model: Model,
    rgb: NDArray[np.uint8],
    angle: Angle,
    focal_35mm: float | None,
    pins: tuple[Vec, Vec] | None = None,
) -> PhotoFit:
    """`pins` are points on the model and the same spots in the photo, set by the user."""
    if angle == "back" and pins is None:
        raise MatchError("Photos from behind can only be matched by placing pins.")
    return match_evidence(model, read_photo(rgb, pins[1] if pins else None), angle, focal_35mm, pins)


def match_evidence(
    model: Model,
    seen: PhotoEvidence,
    angle: Angle,
    focal_35mm: float | None,
    pins: tuple[Vec, Vec] | None = None,
) -> PhotoFit:
    h, w = seen.person.shape
    focal = focal_px(w, h, focal_35mm)
    unsure = 0.02 if focal_35mm else FOCAL_UNSURE
    marks = Pairs(pins[0], pins[1], weight=3.0) if pins else None

    # Pins say more about the angle than the tag, which may be what went wrong.
    expected = None if pins else YAW[angle]
    scale = seen.face_tall / 185
    if pins:
        scale = float(np.linalg.norm(np.ptp(pins[1], axis=0)) / np.linalg.norm(np.ptp(pins[0], axis=0)))

    def run(yaw: float, f: float, slack: float) -> Fit | None:
        turn = looking(yaw)
        # The skin one sees is centred between the middle of the head and the front of the face.
        skin = 0.6 * (np.nanmean(model.landmarks, axis=0) - model.head)
        start = Pose(model.head, turn, seen.face_at - scale * (turn @ skin)[:2], scale, f, w, h)
        return fit_pose(model.rays, start, seen.head, f, slack, expected, marks)

    starts = range(-180, 180, 45) if pins else _starts(angle)
    fits = [fit for yaw in starts if (fit := run(yaw, focal, unsure))]
    if not fits:
        raise MatchError("There is not enough of the face to line this photo up.")
    best = min(fits, key=lambda f: f.cost)

    def polish(pose: Pose, f: float, slack: float, evidence: Evidence = seen.head) -> Fit | None:
        careful = len(STYLES)
        return fit_pose(
            model.rays, pose, evidence, f, slack, expected, marks, rounds=8, reach=15, styles=careful
        )

    best = polish(best.pose, focal, unsure) or best

    # Refit with other plausible lenses, and without the hint from the hair. What changes with such
    # choices is not a finding about the person.
    others = []
    for share in (0.88, 1.13) if not focal_35mm else (0.98, 1.02):
        again = replace(best.pose, focal=best.pose.focal * share)
        others.append(polish(again, again.focal, 0.005))
    if seen.head.hair is not None:
        others.append(polish(best.pose, focal, unsure, replace(seen.head, hair=None)))
    differences = compare(model, seen, best.pose, [fit.pose for fit in others if fit])
    body = _fit_body(model, seen, best.pose)
    sure = (
        (best.landmark_mm is None or best.landmark_mm < 2.5)
        and (best.outline_mm is None or best.outline_mm < 1.8)
        and (
            best.landmark_mm is not None or (best.covered > 0.8 and abs(YAW[angle]) == 90) or pins is not None
        )
    )
    return PhotoFit(best, body, seen, differences, sure)


def _fit_body(model: Model, seen: PhotoEvidence, head: Pose) -> Pose | None:
    """People hold their head differently from one day to the next, so the body turns about the neck."""
    if seen.body is None:
        return None
    depth = float((model.neck - head.pivot) @ head.turn[2]) + head.distance
    at = head.project(model.neck[None])[0]
    away = head.turn[2]
    yaw = float(np.degrees(np.arctan2(-away[0], -away[2])))
    best: Fit | None = None
    turns = [(head.turn, 40.0)]
    for pitch in (0, 12, 24):
        a = np.radians(pitch)
        tilt = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        turns.append((tilt @ looking(yaw), 150.0))
    for turn, reach in turns:
        start = Pose(model.neck, turn, at, head.focal / depth, head.focal, head.width, head.height)
        fit = fit_pose(model.rays, start, seen.body, head.focal, 0.01, yaw, hinge=True, reach=reach)
        if fit and (best is None or fit.cost < best.cost):
            best = fit
    return best.pose if best else None


@dataclass(slots=True)
class Trace:
    """Where on the model a region was measured, to foresee what a change of the model does to the result."""

    marks: list[int]  # landmarks
    places: Vec  # (n, 2) their millimetres to the right and up in the photo
    edge: Vec  # (m, 3) points of the model on its outline
    out: Vec  # (m, 3) direction away from the head, across the line of sight
    off: Vec  # (m,) how much further out the photo reaches
    clearest: NDArray[np.bool_]  # the part of the outline that the measurement speaks of

    def effect(self, pose: Pose, landmarks: Vec, move: Callable[[Vec], Vec]) -> Vec:
        """Change of the five measurements when `move` shifts the surface. Zero where there is none."""
        row = np.zeros(5)
        if self.marks:
            shift = move(landmarks[self.marks]) @ np.stack([pose.turn[0], -pose.turn[1]], axis=1)
            row[:2] = np.median(shift, axis=0)
            size = np.maximum((self.places**2).sum(axis=0), 1e-9)
            row[2:4] = (shift * self.places).sum(axis=0) / size * np.ptp(self.places, axis=0)
        if self.clearest.any():
            here = self.clearest
            row[4] = np.median(np.einsum("ij,ij->i", move(self.edge[here]), self.out[here]))
        return -row  # the measurements say how far the photo is ahead of the model


def _measure(
    model: Model, seen: PhotoEvidence, pose: Pose, traces: dict[FaceRegion, Trace] | None = None
) -> dict[FaceRegion, tuple[Vec, Vec]]:
    """Right, up, wider, taller and outline for each region, and how much they depend on the light.
    Nan where the photo doesn't show it."""
    none = np.zeros((0, 3))
    from scipy.spatial import cKDTree

    view = look(model.rays, pose, seen.head.crop)
    out: dict[FaceRegion, tuple[Vec, Vec]] = {}
    lit = landmarks_on(view, len(STYLES)) if seen.head.landmarks is not None else []
    if seen.head.landmarks is not None and len(lit) > 1:
        shown = np.stack(lit) / pose.scale * [1, -1]  # millimetres, for each light
        off = seen.head.landmarks / pose.scale * [1, -1] - shown
        points = model.landmarks
        # Landmarks on the far side of a turned head are guesses.
        facing = np.nan_to_num(points - model.head) @ pose.turn[2] < 0
        for region, numbers in REGIONS.items():
            index = [i for i in numbers if facing[i] and np.isfinite(points[i, 0])]
            if region in OUTLINE_ONLY or len(index) < max(4, 0.6 * len(numbers)):
                continue
            d, p = off[:, index], shown[:, index]
            p = p - p.mean(axis=1, keepdims=True)
            slope = (d * p).sum(axis=1) / np.maximum((p**2).sum(axis=1), 1e-9)
            wide = slope * np.ptp(p, axis=1)
            wide[:, np.ptp(p, axis=1).mean(axis=0) < 12] = np.nan  # too small to tell
            if region == "chin":
                wide[:] = np.nan  # its points have no visible edge to hold on to
            rows = np.column_stack([np.median(d, axis=1), wide, np.full(len(lit), np.nan)])
            out[region] = rows.mean(axis=0), rows.std(axis=0, ddof=1)
            if traces is not None:
                traces[region] = Trace(index, p.mean(axis=0), none, none, none[:, 0], np.zeros(0, bool))

    m = match_outline(view, seen.head.outline, seen.head.normals, 20.0)
    names = list(REGIONS)
    numbers_of = [(i, k) for k, name in enumerate(names) for i in REGIONS[name]]
    known = [(i, k) for i, k in numbers_of if np.isfinite(model.landmarks[i, 0])]
    if len(m.index) and known:
        gap, near = cKDTree(model.landmarks[[i for i, _ in known]]).query(m.points)
        which = np.array([k for _, k in known])[near]
        for k, name in enumerate(names):
            here = (which == k) & (gap < 12)  # further away is neck, ear or hair
            if here.sum() * 1.0 / pose.scale < 8:  # less than 8 mm of outline
                continue
            row, spread = out.setdefault(name, (np.full(5, np.nan), np.full(5, np.nan)))
            row[4], nearby = _clearest(seen.head.outline[m.index[here]] / pose.scale, m.off_mm[here])
            spread[4] = 0.0
            if traces is not None:
                trace = traces.setdefault(name, Trace([], none[:, :2], none, none, none[:, 0], nearby))
                across = seen.head.normals[m.index[here]] @ pose.turn[:2]
                trace.edge, trace.out, trace.off = m.points[here], across, m.off_mm[here]
                trace.clearest = nearby
    return out


def _clearest(places: Vec, off: Vec) -> tuple[float, NDArray[np.bool_]]:
    """The largest difference that holds over about a centimetre, and where. A longer nose only shows at
    its tip."""
    from scipy.spatial import cKDTree

    near = cKDTree(places).query_ball_point(places, 5.0)
    typical = np.array([np.median(off[i]) for i in near])
    # A few points on their own are a wrong match. At the end of an outline there are half as many as inside.
    count = np.array([len(i) for i in near])
    most = int(np.argmax(np.where(count >= count.max() / 2, np.abs(typical), -1.0)))
    there = np.zeros(len(off), bool)
    there[near[most]] = True
    return float(typical[most]), there


def compare(model: Model, seen: PhotoEvidence, pose: Pose, others: list[Pose]) -> list[Difference]:
    main = _measure(model, seen, pose)
    rest = [_measure(model, seen, p) for p in others]
    found = []
    for region in REGIONS:
        if region not in main:
            continue
        row, light = main[region]
        lens = np.zeros(5)
        for r in rest:
            if region in r:
                lens = np.fmax(lens, np.abs(r[region][0] - row))
        blur = np.full(5, max(0.5 / pose.scale, OUTLINE_FLOOR_MM))
        if seen.spread is not None:
            jump = float(np.median(seen.spread[REGIONS[region]])) / pose.scale
            # On a turned face the detector guesses more, since it knows mostly frontal ones.
            sideways = 1 / max(0.3, float(np.hypot(pose.turn[2][1], pose.turn[2][2])))
            blur[:4] = max(blur[0], jump, LANDMARK_FLOOR_MM * sideways)
        unsure = np.sqrt(np.nan_to_num(lens) ** 2 + np.nan_to_num(light) ** 2 + blur**2)
        measures = [
            Measure(kind=kind, mm=round(float(v), 2), unsure_mm=round(float(u), 2))
            for kind, v, u in zip(KINDS, row, unsure, strict=True)
            if np.isfinite(v)
        ]
        found.append(Difference(region=region, expression=region in EXPRESSION, measures=measures))
    return found


def remeasure(
    model: Model, fit: PhotoFit, before: list[Difference], traces: dict[FaceRegion, Trace] | None = None
) -> list[Difference]:
    """The same measurements after the shape of the model has changed. The camera stays where it was, and so
    does the uncertainty, which comes from the photo and the camera."""
    now = _measure(model, fit.evidence, fit.head.pose, traces)
    unsure = {(d.region, m.kind): m.unsure_mm for d in before for m in d.measures}
    found = []
    for region, (row, _) in now.items():
        measures = [
            Measure(kind=kind, mm=round(float(v), 2), unsure_mm=unsure[region, kind])
            for kind, v in zip(KINDS, row, strict=True)
            if np.isfinite(v) and (region, kind) in unsure
        ]
        if measures:
            found.append(Difference(region=region, expression=region in EXPRESSION, measures=measures))
    return found


def draw_outlines(model: Model, fit: PhotoFit, path: Path, which: Literal[0, 1]) -> None:
    """Outline of the person (green) and of the model (red) on a transparent picture for the overlay.
    0 is the head, cut to its part of the photo; 1 is the whole photo with the camera of the body."""
    from PIL import Image
    from scipy.ndimage import binary_dilation, zoom

    seen = fit.evidence
    pose = fit.head.pose if which == 0 or fit.body is None else fit.body
    crop = seen.head.crop if which == 0 else (0, 0, pose.width, pose.height)
    view = look(model.rays, pose, crop, longest=1600)
    size = view.hit.mask.shape
    x0, y0, x1, y1 = crop
    person = seen.person[y0:y1, x0:x1].astype(np.float32)
    person = zoom(person, (size[0] / person.shape[0], size[1] / person.shape[1]), order=1)
    picture = np.zeros((*size, 4), np.uint8)
    for inside, colour in ((person > 0.5, (70, 220, 110, 255)), (view.hit.mask, (255, 70, 60, 255))):
        everywhere = np.ones_like(inside)
        points, _ = outline_of(inside, everywhere)
        line = np.zeros_like(inside)
        px = points.astype(int)
        line[px[:, 1], px[:, 0]] = True
        picture[binary_dilation(line)] = colour
    Image.fromarray(picture).save(path)
