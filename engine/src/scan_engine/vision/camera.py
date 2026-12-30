"""Finds where a photo was taken from, by lining the model up with the person in it.

Only the head is used. It is rigid, while arms, hair and clothes are never the same twice. Two kinds of
evidence are combined:

- Landmarks. The detector is run on the photo and on a render from the current camera, and the two results
  are compared. It misplaces points on a turned head, but it does so in both pictures alike.
- The outline of the bare skin against the background, which also works for a profile without landmarks.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from .render import STUDIO, Camera, Hit, Lights, Renderer, shade_clay

Vec = NDArray[np.float64]

PHONE_35MM = 26.0  # main camera of nearly every phone, assumed when the photo doesn't say
FOCAL_UNSURE = 0.12  # how far off that may be, as a share
FILM_DIAGONAL = 43.27
HAIR_WEIGHT = 0.4
CLOTHES = 12.0  # clothes and arms are this many times further off than bare skin

# Landmarks over bone, which a smile hardly moves: nose bridge, inner and outer eye corners, brows, forehead.
RIGID = np.array(
    [168, 6, 197, 195, 5, 4, 1, 133, 362, 33, 263, 130, 359, 243, 463, 70, 63, 105, 66, 107]
    + [300, 293, 334, 296, 336, 9, 8, 151, 10, 109, 338, 98, 327, 2]
)


def focal_px(width: int, height: int, focal_35mm: float | None) -> float:
    return (focal_35mm or PHONE_35MM) / FILM_DIAGONAL * float(np.hypot(width, height))


def _rotation(w: Vec) -> Vec:
    from scipy.spatial.transform import Rotation

    return np.asarray(Rotation.from_rotvec(w).as_matrix())


@dataclass(slots=True)
class Pose:
    """A camera described by what it does to the head, so that each number can be corrected on its own."""

    pivot: Vec  # centre of the head, world
    turn: Vec  # 3x3, world to camera (x right, y down, z away)
    at: Vec  # pixel where the centre of the head appears
    scale: float  # pixels per millimetre at the head
    focal: float  # pixels
    width: int
    height: int

    @property
    def distance(self) -> float:
        return self.focal / self.scale

    def moved(self, step: Vec) -> Pose:
        """Step: rotation (3, radians), position (2, tenths of a metre), log scale, log focal."""
        return replace(
            self,
            turn=_rotation(step[:3]) @ self.turn,
            at=self.at + step[3:5] * 100 * self.scale,
            scale=self.scale * float(np.exp(step[5])),
            focal=self.focal * float(np.exp(step[6])),
        )

    def project(self, points: Vec) -> Vec:
        middle = np.array([self.width, self.height]) / 2
        p = (points - self.pivot) @ self.turn.T
        z = p[:, 2] + self.distance
        shift = (self.at - middle) / self.scale
        return np.asarray(middle + self.focal * (p[:, :2] + shift) / z[:, None])

    def camera(self) -> Camera:
        middle = np.array([self.width, self.height]) / 2
        offset = np.array([*((self.at - middle) / self.scale), self.distance])
        eye = self.pivot - self.turn.T @ offset
        right, down, away = self.turn
        up = (-float(down[0]), -float(down[1]), -float(down[2]))
        return Camera(eye, eye + away * self.distance, self.width, self.height, focal_px=self.focal, up=up)


def pose_of(camera: Camera, pivot: Vec) -> Pose:
    """The other way round: from a camera that shows the whole photo."""
    assert camera.focal_px is not None and camera.centre is None
    turn = np.stack(camera.basis())
    depth = float((pivot - camera.eye) @ turn[2])
    at = camera.project(pivot[None])[0]
    return Pose(pivot, turn, at, camera.focal_px / depth, camera.focal_px, camera.width, camera.height)


def looking(yaw_deg: float) -> Vec:
    """World to camera for a level camera. Yaw 0 sees the face, 90 sees the person's left side."""
    a = np.radians(yaw_deg)
    away = -np.array([np.sin(a), 0.0, np.cos(a)])
    down = np.array([0.0, -1.0, 0.0])
    return np.stack([np.cross(down, away), down, away])


# How far photos usually stray from level and from the angle in their tag, in degrees.
USUAL_TILT, USUAL_ROLL, USUAL_YAW = 30.0, 12.0, 25.0
USUAL_SIZE = 0.15  # and how far the size of the head is from the first guess, as a share


def strays(pose: Pose, yaw_deg: float | None, scale: float) -> Vec:
    """How unusual a pose is: tilt, roll, turn away from the expected angle, and size. An outline alone can
    be matched from absurd directions, or by a giant's eyebrow, so these decide where it doesn't."""
    away, right = pose.turn[2], pose.turn[0]
    tilt = np.degrees(np.arcsin(np.clip(-away[1], -1, 1)))
    roll = np.degrees(np.arcsin(np.clip(right[1], -1, 1)))
    yaw = 0.0
    if yaw_deg is not None:
        yaw = (np.degrees(np.arctan2(-away[0], -away[2])) - yaw_deg + 180) % 360 - 180
    size = np.log(pose.scale / scale)
    return np.array([tilt / USUAL_TILT, roll / USUAL_ROLL, yaw / USUAL_YAW, size / USUAL_SIZE])


@dataclass(slots=True)
class Evidence:
    """What was found in the photo, in photo pixels."""

    crop: tuple[int, int, int, int]
    landmarks: Vec | None  # (478, 2)
    outline: Vec  # (N, 2) edge of the skin against the background
    normals: Vec  # (N, 2) pointing out of the person
    hair: tuple[Vec, Vec] | None = None  # its outline: a hint, as hair changes from day to day
    soles: float | None = None  # lowest row of the person, where the photo shows the feet


def outline_of(inside: NDArray[np.bool_], allowed: NDArray[np.bool_]) -> tuple[Vec, Vec]:
    """Edge pixels of a mask and their outward directions, where `allowed` holds."""
    from scipy.ndimage import binary_erosion, gaussian_filter

    edge = inside & ~binary_erosion(inside, border_value=1) & allowed
    soft = gaussian_filter(inside.astype(np.float32), 2.0)
    gy, gx = np.gradient(soft)
    y, x = np.nonzero(edge)
    n = -np.column_stack([gx[y, x], gy[y, x]]).astype(np.float64)
    size = np.linalg.norm(n, axis=1)
    ok = size > 1e-4
    return np.column_stack([x, y])[ok] + 0.5, n[ok] / size[ok, None]


@dataclass(slots=True)
class Fit:
    pose: Pose
    landmark_mm: float | None  # typical distance between landmarks in the photo and in the render
    outline_mm: float | None
    covered: float  # share of the photo's outline that has a counterpart on the model
    cost: float


@dataclass(slots=True)
class Pairs:
    """Points on the model and the pixels where the photo shows them."""

    points: Vec
    target: Vec
    normals: Vec | None = None  # set where only the distance across a line counts
    weight: float = 1.0


def _tamed(mm: Vec, loose: float = 1.0) -> Vec:
    """Beyond about a millimetre (times `loose`), an error counts by its size instead of its square.
    A nose that really is longer then stays visible, instead of pulling the whole head towards it."""
    mm = mm / loose
    return np.asarray(np.sign(mm) * np.sqrt(2 * (np.sqrt(1 + mm**2) - 1)))


def solve(
    pose: Pose,
    pairs: list[Pairs],
    focal: float,
    unsure: float,
    yaw: float | None,
    scale: float,
    pull: float,
    hinge: bool = False,
) -> Pose:
    """The pose that best brings the points onto their targets. A hinge may only turn, not move."""
    from scipy.optimize import least_squares

    free = np.array([0, 1, 2] if hinge else range(7))
    loose = CLOTHES if hinge else 1.0

    def full(x: Vec) -> Vec:
        step = np.zeros(7)
        step[free] = x
        return step

    def residuals(x: Vec) -> Vec:
        step = full(x)
        now = pose.moved(step)
        out = []
        for p in pairs:
            d = (now.project(p.points) - p.target) / now.scale  # millimetres at the pivot
            if p.normals is None:
                size = np.linalg.norm(d, axis=1)
                r = (d * (_tamed(size, loose) / np.maximum(size, 1e-9))[:, None]).ravel()
            else:
                r = _tamed(np.einsum("ij,ij->i", d, p.normals), loose)
            out.append(r * p.weight / np.sqrt(len(p.points)))
        # Weak pulls: the focal length is mostly unknown, and nothing should run away in one step.
        out.append(np.array([4.0 * np.log(now.focal / focal) / unsure]))
        out.append(0.3 * step[:6])
        out.append(pull * strays(now, yaw, scale))
        return np.concatenate(out)

    found = least_squares(residuals, np.zeros(len(free)), max_nfev=30)
    return pose.moved(full(found.x))


@dataclass(slots=True)
class View:
    """The model as seen from a pose, cut to the same part of the image as the evidence."""

    pose: Pose
    camera: Camera
    hit: Hit
    step: float  # photo pixels per rendered pixel
    corner: Vec

    def surface(self, pixels: Vec) -> Vec:
        """World points under photo pixels, nan where the model isn't."""
        px = np.floor((pixels - self.corner) / self.step).astype(int)
        ok = ((px >= 0) & (px < [self.camera.width, self.camera.height])).all(axis=1)
        x, y = np.where(ok[:, None], px, 0).T
        return np.where((ok & self.hit.mask[y, x])[:, None], self.hit.points[y, x], np.nan).astype(float)

    def aim(self, points: Vec, shown: Vec, seen: Vec) -> Vec:
        """Where points must go so that what is shown lands on what was seen. Points are read off whole
        pixels, so their own projection is a fraction of a pixel away from where they were shown."""
        return np.asarray(seen - (shown - self.pose.project(points)))


def look(rays: Renderer, pose: Pose, crop: tuple[int, int, int, int], longest: int = 512) -> View:
    x0, y0, x1, y1 = crop
    step = max(x1 - x0, y1 - y0) / longest
    camera = pose.camera().window(crop, step)
    return View(pose, camera, rays.cast(camera), step, np.array([x0, y0], dtype=float))


# The detector places points a few millimetres differently when only the light on the clay changes. The
# light in a photo is unknown, so careful measurements use the average of these, and their spread.
STYLES: list[tuple[Lights, float, int]] = [
    (STUDIO, 0.12, 255),
    ([((0.45, 0.55, 0.70), 0.72), ((-0.70, 0.10, 0.70), 0.26)], 0.12, 255),
    ([((0.0, 0.9, 0.5), 0.8)], 0.25, 160),
    ([((0.0, 0.1, 1.0), 0.8)], 0.15, 90),
]


def landmarks_on(view: View, styles: int = 1) -> list[Vec]:
    """Landmarks of the model as the detector sees them from here, in photo pixels, for each light."""
    from .detect import steady_landmarks

    found = []
    for lights, ambient, background in STYLES[:styles]:
        seen = steady_landmarks(shade_clay(view.hit, view.camera, background, lights, ambient))
        if seen is not None:
            found.append(seen[0] * view.step + view.corner)
    return found


@dataclass(slots=True)
class OutlineMatch:
    index: NDArray[np.int64]  # which outline points of the photo have a counterpart
    points: Vec
    shown: Vec
    off_mm: Vec  # positive where the photo reaches further out than the model


def match_outline(view: View, outline: Vec, normals: Vec, reach_mm: float) -> OutlineMatch:
    from scipy.spatial import cKDTree

    edge, normal = outline_of(view.hit.mask, np.ones_like(view.hit.mask))
    shown = edge * view.step + view.corner
    px = np.floor(edge).astype(int)
    points = view.hit.points[px[:, 1], px[:, 0]].astype(np.float64)
    if not len(edge) or not len(outline):
        none = np.zeros((0, 3))
        return OutlineMatch(np.zeros(0, np.int64), none, none[:, :2], none[:, 0])
    # Matching in place and direction keeps the two sides of a thin part apart.
    scale = view.pose.scale
    bend = 15.0 * scale
    tree = cKDTree(np.column_stack([shown, normal * bend]))
    gap, near = tree.query(np.column_stack([outline, normals * bend]))
    index = np.nonzero(gap < reach_mm * scale)[0]
    near = near[index]
    off = np.einsum("ij,ij->i", outline[index] - shown[near], normals[index]) / scale
    return OutlineMatch(index, points[near], shown[near], off)


def fit_pose(
    rays: Renderer,
    start: Pose,
    seen: Evidence,
    focal: float,
    unsure: float,
    yaw: float | None,
    pins: Pairs | None = None,
    hinge: bool = False,
    rounds: int = 14,
    reach: float = 40.0,
    styles: int = 1,
) -> Fit | None:
    """Line the model up with the photo, starting from a rough guess. None if there is nothing to compare."""
    pose = start
    best: Fit | None = None
    # Landmarks and pins settle the direction themselves; an outline alone needs the help.
    pull = 0.8 if seen.landmarks is None and pins is None else 0.15
    loose = CLOTHES if hinge else 1.0
    for i in range(rounds):
        view = look(rays, pose, seen.crop)
        pairs: list[Pairs] = []
        landmark_mm = outline_mm = None
        covered, cost = 0.0, 0.0
        lit = landmarks_on(view, styles) if seen.landmarks is not None else []
        if seen.landmarks is not None and lit:
            shown = np.mean(lit, axis=0)
            points = view.surface(shown)
            use = RIGID[np.isfinite(points[RIGID, 0])]
            if len(use) >= 6:
                pairs.append(Pairs(points[use], view.aim(points[use], shown[use], seen.landmarks[use])))
                off = np.linalg.norm(seen.landmarks[use] - shown[use], axis=1)
                landmark_mm = float(np.median(off) / pose.scale)
                cost += landmark_mm
        elif seen.landmarks is not None:
            cost += 10.0  # a face in the photo, but none on the model from here
        if len(seen.outline):
            m = match_outline(view, seen.outline, seen.normals, max(12.0 * min(loose, 6.0), reach * 0.7**i))
            covered = len(m.index) / len(seen.outline)
            if len(m.index) > 20:
                outline_mm = float(np.median(np.abs(m.off_mm)))
                target = view.aim(m.points, m.shown, seen.outline[m.index])
                pairs.append(Pairs(m.points, target, seen.normals[m.index]))
                cost += float(np.minimum(np.abs(m.off_mm) / loose, 3.0).mean())
            cost += 5.0 * (1 - covered)
        if seen.soles is not None and view.hit.mask.any():
            rows = np.nonzero(view.hit.mask.any(axis=1))[0]
            low = rows[-1]
            under = view.hit.points[low][view.hit.mask[low]].astype(float).mean(axis=0, keepdims=True)
            target = np.array([[0.0, seen.soles]])
            pairs.append(Pairs(under, target, np.array([[0.0, 1.0]])))
            cost += min(3.0, abs(float(pose.project(under)[0, 1]) - seen.soles) / pose.scale / loose)
        if seen.hair is not None and len(seen.hair[0]) > 50:
            line, out = seen.hair
            m = match_outline(view, line, out, 15.0)
            if len(m.index) > 20:
                target = view.aim(m.points, m.shown, line[m.index])
                pairs.append(Pairs(m.points, target, out[m.index], HAIR_WEIGHT))
                far = np.full(len(line), 3.0)
                far[m.index] = np.minimum(np.abs(m.off_mm), 3.0)
                cost += HAIR_WEIGHT * float(far.mean())
        if pins is not None:
            pairs.append(pins)
            cost += float(np.linalg.norm(pose.project(pins.points) - pins.target, axis=1).mean()) / pose.scale
        if not pairs:
            break
        cost += pull * float(np.linalg.norm(strays(pose, yaw, start.scale)))
        if best is None or cost < best.cost:
            best = Fit(pose, landmark_mm, outline_mm, covered, cost)
        elif i > 7 and cost > best.cost + 0.02:
            break
        pose = solve(pose, pairs, focal, unsure, yaw, start.scale, pull, hinge)
    return best
