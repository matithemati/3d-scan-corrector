"""A place that the user marked with the pencil, and how the photos show it.

On the head the camera of the head is used. Anywhere else it is the one of the body, which is less exact,
because nobody stands the same way twice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ..api.schemas import MarkedArea, PencilStroke
from ..geometry.deform import Area, Frame, Mask
from ..geometry.mesh import Mesh, Vec
from ..vision.camera import Pose, View, look, match_outline, outline_of

if TYPE_CHECKING:
    from ..vision.render import Renderer
    from .refine import Seen

Box = tuple[int, int, int, int]
MOST_VIEWS = 4
HEAD_MM = 170.0  # around the centre of the head its own camera is the better one
LEAST_SIDE_MM = 130.0  # of a picture, so that it still shows what the place belongs to
LEAST_SEEN = 0.3  # share of the place that a photo has to show
VIEW_PX = 784


@dataclass(slots=True)
class MarkedView:
    """Where one photo shows the place."""

    pose: Pose
    crop: Box
    of_head: bool


@dataclass(slots=True)
class Marked:
    area: MarkedArea  # on the model before any change
    inside: NDArray[np.bool_]  # which points of the model are marked
    views: list[MarkedView]  # one for each photo that takes part
    wish: str = ""

    def line(self, view: View, faces: NDArray[np.int32]) -> NDArray[np.bool_]:
        """Pixels of the line around the place, as far as it is in sight."""
        from scipy.ndimage import binary_dilation, binary_erosion

        face = view.hit.face
        here = view.hit.mask & self.inside[faces[np.maximum(face, 0)]].all(axis=-1)
        return np.asarray(binary_dilation(here, iterations=2) & ~binary_erosion(here, border_value=1))


def area_of(marked: MarkedArea) -> Area:
    points = np.concatenate([np.array(s.points, float) for s in marked.strokes])
    return Area(
        points, np.repeat([s.radius for s in marked.strokes], [len(s.points) for s in marked.strokes])
    )


def unmoved(before: Mesh, now: Mesh, points: Vec) -> Vec:
    """Where places on the current model were before any change."""
    from scipy.spatial import cKDTree

    low, high = points.min(axis=0) - 30, points.max(axis=0) + 30
    near = np.flatnonzero(((now.vertices > low) & (now.vertices < high)).all(axis=1))
    if not len(near):
        return points
    k = near[cKDTree(now.vertices[near]).query(points, workers=-1)[1]]
    return np.asarray(points + before.vertices[k] - now.vertices[k])


def on_original(frame: Frame, now: Mesh, drawn: MarkedArea) -> tuple[MarkedArea, NDArray[np.bool_]]:
    """The marked place on the model before any change, and its points. Raises `DeformError` if the pencil
    missed the model."""
    assert frame.mesh is not None
    strokes = []
    for s in drawn.strokes:
        points = unmoved(frame.mesh, now, np.array(s.points, float))
        tenths = [(round(float(x), 1), round(float(y), 1), round(float(z), 1)) for x, y, z in points]
        strokes.append(PencilStroke(points=tenths, radius=s.radius))
    area = MarkedArea(strokes=strokes)
    inside = np.zeros(len(frame.mesh.vertices), bool)
    inside[Mask(frame, area_of(area)).inside] = True
    return area, inside


def showing(
    now: Mesh, rays: Renderer, photos: list[Seen], head: Vec, inside: NDArray[np.bool_]
) -> list[tuple[Seen, MarkedView]]:
    """The photos that show the place, the clearest ones first."""
    points = now.vertices[inside]
    points = points[:: max(1, len(points) // 500)]
    of_head = bool(np.median(np.linalg.norm(points - head, axis=1)) < HEAD_MM)
    found = []
    for seen in photos:
        pose = seen.fit.head.pose if of_head else seen.fit.body
        if pose is None:
            continue
        height, width = seen.rgb.shape[:2]
        px = pose.project(points)
        in_photo = ((px >= 0) & (px < [width, height])).all(axis=1)
        if in_photo.mean() < LEAST_SEEN:
            continue
        low, high = px[in_photo].min(axis=0), px[in_photo].max(axis=0)
        side = max(LEAST_SIDE_MM * pose.scale, 1.8 * float((high - low).max())) / 2
        x, y = (low + high) / 2
        crop = (
            max(0, round(x - side)),
            max(0, round(y - side)),
            min(width, round(x + side)),
            min(height, round(y + side)),
        )
        view = look(rays, pose, crop)
        # What is hidden behind something else, or faces away, is not shown.
        shown = np.linalg.norm(np.nan_to_num(view.surface(px) - points, nan=1e6), axis=1) < 6
        share = float((shown & in_photo).mean())
        if share >= LEAST_SEEN:
            found.append((share * np.sqrt(pose.scale), seen, MarkedView(pose, crop, of_head)))
    found.sort(key=lambda f: -f[0])
    return [(seen, view) for _, seen, view in found[:MOST_VIEWS]]


def outline_in(
    seen: Seen, marked: MarkedView, rays: Renderer, mesh: Mesh, inside: NDArray[np.bool_]
) -> tuple[Vec, Vec]:
    """Points of the model on its outline within the place, and how far each is from the photo's outline."""
    x0, y0, x1, y1 = marked.crop
    person = seen.fit.evidence.person[y0:y1, x0:x1]
    allowed = np.zeros_like(person)
    allowed[3:-3, 3:-3] = True  # the edge of the picture is not an outline
    line, normals = outline_of(person, allowed)
    view = look(rays, marked.pose, marked.crop, VIEW_PX)
    m = match_outline(view, line + [x0, y0], normals, 15.0 if marked.of_head else 25.0)
    if not len(m.index):
        return np.zeros((0, 3)), np.zeros((0, 3))
    from scipy.spatial import cKDTree

    nearest = cKDTree(mesh.vertices[inside]).query(m.points)[0]
    edges = np.linalg.norm(np.diff(mesh.triangles[inside[mesh.faces].all(axis=1)], axis=1), axis=2)
    here = nearest < max(2.0, float(np.median(edges)) if len(edges) else 2.0)
    across = normals[m.index[here]] @ marked.pose.turn[:2]
    return m.points[here], m.off_mm[here, None] * across
