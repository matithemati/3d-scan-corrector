"""Gives the model the colours of the photos.

Every point of the surface looks up its colour in the photos that show it. Three things need care:

- Photos differ in light. Where two of them show the same spot, they say how much, and it is evened out.
- The model is never exactly where the person was. Near an edge, a photo may show what lies behind, so it
  counts for little there. Soft colours are blended widely and fine detail comes from the best photo alone,
  because two pictures of one eye a millimetre apart would show two eyes.
- No photo shows everything. The rest is filled from its surroundings and reported.

Colours are blended as amounts of light, not as the numbers in the file.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..geometry.align import vertex_normals
from ..geometry.mesh import Mesh, Vec
from ..geometry.prepare import view_proxy
from .camera import Pose
from .detect import BACKGROUND, BODY_SKIN, CLOTHES, FACE_SKIN, head_box, largest, segment
from .render import Renderer

Image = NDArray[np.float32]

SOFT_MM = 14.0  # colours change with the light over larger distances than this, detail over smaller ones
EDGE_MM = 3.0  # how far the model may be from where the person was; clothes are further off
CLOTH_MM = 12.0
FILL_TRIANGLES = 120_000
PAINTED_MM = 3.0  # how far the surface may be from a point that has its colour already
TURNED_MM = 1.5  # a surface that faces another way counts as this much further off
LEAST = 0.02  # with less evidence than this, a colour counts as filled


ELBOW_MM = 190.0  # above the wrist; from here up the photos are believed
HAND_REACH_MM = 260.0  # arms hang differently in each photo, but not that much


class PaintError(ValueError):
    """The model can't be coloured. The message is shown to the user."""


def to_light(rgb: NDArray[np.uint8]) -> Image:
    c = np.arange(256, dtype=np.float32) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)[rgb]


def to_srgb(light: NDArray[np.floating]) -> NDArray[np.uint8]:
    c = np.clip(light, 0, 1)
    out = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055)
    return np.asarray(255 * out + 0.5, dtype=np.uint8)


def _ramp(x: Vec, low: float, high: float) -> Vec:
    t = np.clip((x - low) / (high - low), 0, 1)
    return np.asarray(t * t * (3 - 2 * t))


def classes(rgb: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """What each pixel shows, looking closer at the person and closer still at the head."""
    everything = segment(rgb)
    out = everything.argmax(axis=-1)
    h, w = out.shape
    ys, xs = np.nonzero(out != BACKGROUND)
    boxes = []
    if len(ys) > 100:
        # The network sees 256 pixels across, so a standing person is looked at in overlapping squares.
        x0, x1 = np.percentile(xs, [0.5, 99.5])
        y0, y1 = np.percentile(ys, [0.5, 99.5])
        side = max(1.25 * (x1 - x0), 0.3 * (y1 - y0))
        count = max(1, int(np.ceil((y1 - y0) / (0.6 * side))))
        for y in np.linspace(y0 + 0.4 * side, max(y1 - 0.4 * side, y0 + 0.4 * side), count):
            boxes.append(((x0 + x1) / 2 - side / 2, y - side / 2, (x0 + x1) / 2 + side / 2, y + side / 2))
    votes = 0.5 * everything
    for box in boxes:
        a, b, c, d = max(0, int(box[0])), max(0, int(box[1])), min(w, int(box[2])), min(h, int(box[3]))
        votes[b:d, a:c] += segment(rgb[b:d, a:c])
    out = votes.argmax(axis=-1)
    head = head_box(everything)
    if head is not None:
        a, b, c, d = max(0, head[0]), max(0, head[1]), min(w, head[2]), min(h, head[3])
        closer = segment(rgb[b:d, a:c])
        out[b:d, a:c] = closer.argmax(axis=-1)
        votes[b:d, a:c] = closer
    certain = votes.max(axis=-1) / np.maximum(votes.sum(axis=-1), 1e-6) > 0.9
    return _by_colour(rgb, np.asarray(out, dtype=np.uint8), certain)


def _by_colour(
    rgb: NDArray[np.uint8], labels: NDArray[np.uint8], certain: NDArray[np.bool_]
) -> NDArray[np.uint8]:
    """Corrects the edge of the person: the network sees little, but colours tell person and room apart."""
    import cv2
    from scipy.ndimage import distance_transform_edt

    person = labels != BACKGROUND
    if person.sum() < 1000:
        return labels
    person = largest(person)
    rows = np.nonzero(person.any(axis=1))[0]
    size = min(1.0, 900 / np.ptp(rows))
    h, w = labels.shape
    small = (max(1, round(w * size)), max(1, round(h * size)))
    picture = cv2.resize(rgb, small, interpolation=cv2.INTER_AREA)
    inside = cv2.resize(person.astype(np.uint8), small, interpolation=cv2.INTER_NEAREST) > 0
    reach = 0.02 * np.ptp(rows) * size
    within, outside = distance_transform_edt(inside), distance_transform_edt(~inside)
    guess = np.where(inside, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    trusted = cv2.resize(certain.astype(np.uint8), small, interpolation=cv2.INTER_NEAREST) > 0
    guess[inside & trusted & (within > 2)] = cv2.GC_FGD
    guess[outside > reach] = cv2.GC_BGD
    cv2.setRNGSeed(0)
    whole = (0, 0, *small)  # not used, as the mask says it all
    cv2.grabCut(picture, guess, whole, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    found = largest((guess == cv2.GC_FGD) | (guess == cv2.GC_PR_FGD))
    soft = cv2.resize(found.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
    near = distance_transform_edt(~person, return_distances=False, return_indices=True)
    return np.where(soft, labels[near[0], near[1]], BACKGROUND).astype(np.uint8)


@dataclass(slots=True)
class Shot:
    """One photo with the cameras found for it."""

    light: Image  # (h, w, 3)
    labels: NDArray[np.uint8]  # (h, w)
    head: Pose
    body: Pose | None
    trust: float = 1.0


@dataclass(slots=True)
class _Look:
    """One camera's view of the model: how deep the surface lies, nearest within a few millimetres."""

    pose: Pose
    x0: int
    y0: int
    near: Image
    far_near: Image  # the same with a wider reach


def _look(rays: Renderer, pose: Pose, reach: tuple[float, float], bounds: Vec) -> _Look:
    from scipy.ndimage import minimum_filter

    spots = pose.project(bounds)
    x0, y0 = np.maximum(np.floor(spots.min(axis=0)) - 4, 0).astype(int)
    x1, y1 = np.minimum(np.ceil(spots.max(axis=0)) + 4, [pose.width, pose.height]).astype(int)
    if x1 <= x0 or y1 <= y0:
        empty = np.full((1, 1), np.inf, np.float32)
        return _Look(pose, 0, 0, empty, empty)
    camera = pose.camera().window((x0, y0, x1, y1))
    depth = rays.cast(camera).depth
    a, b = (
        np.asarray(minimum_filter(depth, 2 * max(1, round(r * pose.scale)) + 1), np.float32) for r in reach
    )
    return _Look(pose, int(x0), int(y0), a, b)


def _seen_by(look: _Look, points: Vec, normals: Vec, slack: float) -> tuple[Vec, Vec]:
    """Where a camera sees each point in its photo, and how well, 0 to 1."""
    pose = look.pose
    camera = pose.camera()
    at = pose.project(points)
    toward = camera.eye - points
    facing = np.einsum("ij,ij->i", normals, toward) / np.linalg.norm(toward, axis=1)
    depth = (points - camera.eye) @ pose.turn[2]
    x = np.clip(at[:, 0].astype(int) - look.x0, 0, look.near.shape[1] - 1)
    y = np.clip(at[:, 1].astype(int) - look.y0, 0, look.near.shape[0] - 1)
    slope = np.sqrt(np.maximum(1 - facing**2, 0)) / np.maximum(facing, 0.12)
    clear = np.zeros(len(points))
    for front, reach in ((look.near, slack / 3), (look.far_near, slack)):
        behind = depth - front[y, x] - 1.6 * reach * slope
        clear += 0.5 * (1 - _ramp(behind, 3, 9))
    return at, _ramp(facing, 0.08, 0.65) * clear**2


def _corners(mesh: Mesh) -> Vec:
    lo, hi = mesh.bounds
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def sight(rays: Renderer, pose: Pose, slack: float, mesh: Mesh) -> Callable[[Vec, Vec], tuple[Vec, Vec]]:
    """A function that says for points and normals where one camera sees them, and how well."""
    look = _look(rays, pose, (slack / 2, slack), _corners(mesh))
    return lambda points, normals: _seen_by(look, points, normals, slack)


@dataclass(slots=True)
class Painted:
    """Points that already have a colour, such as those of the rebuilt shoes.

    Where `sure` is below 0 the photos decide, however close a painted point is.
    """

    points: Vec
    normals: Vec
    light: Vec
    sure: Vec

    def plus(self, other: Painted) -> Painted:
        return Painted(
            np.concatenate([self.points, other.points]),
            np.concatenate([self.normals, other.normals]),
            np.concatenate([self.light, other.light]),
            np.concatenate([self.sure, other.sure]),
        )


@dataclass(slots=True)
class Arm:
    """The lower part of an arm. Photos show it elsewhere, or with the sleeve rolled up."""

    points: Vec
    normals: Vec
    high: Vec  # mm above the wrist


def take_hands_out(shots: list[Shot], middles: Vec) -> Vec | None:
    """The colour of the hands in the photos. Their pixels are no longer used then. None without any skin."""
    from scipy.ndimage import binary_dilation

    seen, face = [], []
    for shot in shots:
        body = shot.body or shot.head
        h, w = shot.labels.shape
        y, x = np.mgrid[0:h, 0:w]
        mine = np.zeros((h, w), bool)
        for at in body.project(middles):
            mine |= np.hypot(x - at[0], y - at[1]) < HAND_REACH_MM * body.scale
        mine &= shot.labels == BODY_SKIN
        face.append(shot.light[shot.labels == FACE_SKIN])
        if mine.sum() > 100:
            light = shot.light[mine]
            bright = light.mean(axis=1)
            # Neither the shadow between the fingers nor a glint.
            seen.append(light[(bright >= np.quantile(bright, 0.4)) & (bright <= np.quantile(bright, 0.9))])
            shot.labels[binary_dilation(mine, iterations=3)] = BACKGROUND
    pixels = np.concatenate(seen or face)
    return np.median(pixels, axis=0).astype(np.float64) if len(pixels) else None


class Painter:
    """Colours any point on or near the surface of one model."""

    def __init__(
        self,
        mesh: Mesh,
        rays: Renderer,
        shots: list[Shot],
        head: Vec,
        neck: Vec,
        progress: Callable[[float, str], None] = lambda *_: None,
        painted: Painted | None = None,
        arms: list[Arm] | None = None,
    ) -> None:
        if not shots:
            raise PaintError("At least one photo has to match the model well.")
        self._head, self._neck = head, neck
        self._shots = shots
        corners = _corners(mesh)
        self._looks = []
        self._layers = []
        for i, s in enumerate(shots):
            progress(0.5 * i / len(shots), "Reading colours from the photos")
            near = _look(rays, s.head, (EDGE_MM / 2, EDGE_MM), corners)
            far = _look(rays, s.body, (CLOTH_MM / 3, CLOTH_MM), corners) if s.body else None
            self._looks.append((near, far))
            self._layers.append(_layers(s))
        self._even = np.zeros((len(shots), 4, 3))
        progress(0.55, "Evening out the light")
        v, f = view_proxy(mesh, FILL_TRIANGLES)
        rough = Mesh(v.astype(np.float64), f.astype(np.int32))
        normals = vertex_normals(rough)
        self._even, colours, kinds = self._balance(rough.vertices, normals)
        if len(colours):
            # Light also changes from place to place, such as the glow of a wooden floor. Clothes are evened
            # out by their material; a face isn't, because its reds and shadows are part of it.
            for shot, layers, even in zip(shots, self._layers, self._even, strict=True):
                _even_clothes(shot, layers, even[0], colours[kinds == CLOTHES])
            self._even = self._balance(rough.vertices, normals)[0]
        progress(0.7, "Filling what no photo shows")
        colour, sure, detail = self._gather(rough.vertices, normals)
        self._fill = _spread_out(rough, np.log(colour * detail + 1e-3), sure)
        from scipy.spatial import cKDTree

        # Fingers and arms lie close to other parts, so points must face the same way to be neighbours.
        self._tree = cKDTree(np.hstack([rough.vertices, 15 * normals]))
        self._painted = painted
        self._painted_tree = (
            cKDTree(np.hstack([painted.points, TURNED_MM * painted.normals])) if painted else None
        )
        self._arms = []
        for arm in arms or []:
            upper = np.flatnonzero(arm.high > ELBOW_MM)
            if not len(upper):
                continue
            colour, sure, _ = self._gather(arm.points[upper], arm.normals[upper])
            if (sure > 0.25).sum() < 50:
                continue
            # What the arm wears near the elbow, where the photos agree with the scan.
            wears = np.median(np.log(colour[sure > 0.25] + 1e-3), axis=0)
            self._arms.append((cKDTree(np.hstack([arm.points, TURNED_MM * arm.normals])), arm, wears))

    def _sleeves(self, points: Vec, normals: Vec, soft: Vec) -> Vec:
        """Corrects log colours on the lower arms, in place, where they can't be those of the arm.

        Returns how much of each was replaced.
        """
        changed = np.zeros(len(points))
        for tree, arm, wears in self._arms:
            low, high = arm.points.min(axis=0) - 5, arm.points.max(axis=0) + 5
            near = np.flatnonzero(((points > low) & (points < high)).all(axis=1))
            gap, which = tree.query(
                np.hstack([points[near], TURNED_MM * normals[near]]), distance_upper_bound=6.0, workers=-1
            )
            found = np.isfinite(gap)
            near = near[found]
            off = np.abs(soft[near] - wears).max(axis=1)
            share = _ramp(off, 0.5, 1.0) * (1 - _ramp(arm.high[which[found]], ELBOW_MM - 20, ELBOW_MM + 20))
            soft[near] += share[:, None] * (wears - soft[near])
            changed[near] = np.maximum(changed[near], share)
        return changed

    @property
    def sharpest(self) -> float:
        """Pixels per millimetre in the photo that shows the head best."""
        return max(s.head.scale for s in self._shots)

    def paint(self, points: Vec, normals: Vec) -> tuple[NDArray[np.uint8], Vec]:
        """sRGB colours, and how well the photos show each point, 0 to 1. At 0 the colour was filled in."""
        out = np.empty((len(points), 3), np.uint8)
        known = np.empty(len(points))
        for i in range(0, len(points), 1_000_000):
            p, n = points[i : i + 1_000_000], normals[i : i + 1_000_000]
            colour, sure, detail = self._gather(p, n)
            have = _ramp(sure, 0.0, 0.25)[:, None]
            rest = np.flatnonzero(have[:, 0] < 1)
            gap, which = self._tree.query(np.hstack([p[rest], 15 * n[rest]]), k=4, workers=-1)
            share = 1 / (gap + 0.5)
            fill = np.einsum("ij,ijk->ik", share / share.sum(axis=1, keepdims=True), self._fill[which])
            mixed = np.log(colour + 1e-3)
            mixed[rest] += (1 - have[rest]) * (fill - mixed[rest])
            kept = 1 - self._sleeves(p, n, mixed)
            mixed = np.exp(mixed) - 1e-3
            out[i : i + 1_000_000] = to_srgb(mixed * detail ** (have * kept[:, None]))
            known[i : i + 1_000_000] = np.minimum(sure / 0.25, 1) * kept
        if self._painted and self._painted_tree:
            near = np.flatnonzero(points[:, 1] < self._painted.points[:, 1].max() + 5)
            gap, which = self._painted_tree.query(
                np.hstack([points[near], TURNED_MM * normals[near]]),
                distance_upper_bound=PAINTED_MM,
                workers=-1,
            )
            found = np.isfinite(gap)
            found[found] = self._painted.sure[which[found]] >= 0
            out[near[found]] = to_srgb(self._painted.light[which[found]])
            known[near[found]] = self._painted.sure[which[found]]
        return out, known

    def _see(self, i: int, points: Vec, normals: Vec) -> tuple[Vec, Vec, Vec, float, NDArray[np.uint8]]:
        """What one photo says: weight, soft colour, detail, sharpness and kind of each point."""
        from scipy.ndimage import map_coordinates

        shot, (near, far), layers = self._shots[i], self._looks[i], self._layers[i]
        # The head and the body have their own cameras, which agree about the neck.
        axis = self._head - self._neck
        along = (points - self._neck) @ axis / (axis @ axis)
        above = _ramp(along, -0.25, 0.25) if far else np.ones(len(points))
        spot = np.zeros((len(points), 2))
        weight = np.zeros(len(points))
        for look, part, slack in ((near, above, EDGE_MM), (far, 1 - above, CLOTH_MM)):
            if look is None:
                continue
            use = part > 0
            at, how_well = _seen_by(look, points[use], normals[use], slack)
            spot[use] += part[use, None] * at
            weight[use] += part[use] * how_well
        h, w = shot.labels.shape
        inside = (spot[:, 0] > 1) & (spot[:, 1] > 1) & (spot[:, 0] < w - 2) & (spot[:, 1] < h - 2)
        place = np.where(inside, spot.T - 0.5, 0)[::-1]
        margin = np.where(above > 0.5, EDGE_MM, CLOTH_MM / 2) * shot.head.scale
        rim = map_coordinates(layers.rim, place, order=1)
        weight *= inside * _ramp(rim / margin, 0.15, 1.0) * shot.trust
        soft = np.stack([map_coordinates(layers.soft[..., c], place, order=1) for c in range(3)], axis=1)
        fine = np.stack([map_coordinates(layers.detail[..., c], place, order=1) for c in range(3)], axis=1)
        kind = shot.labels[np.rint(place[0]).astype(int), np.rint(place[1]).astype(int)]
        return weight, soft, fine, shot.head.scale, kind

    def _gather(self, points: Vec, normals: Vec) -> tuple[Vec, Vec, Vec]:
        """Soft colour, how much evidence there is for it, and detail to multiply it with."""
        seen = [self._see(i, points, normals) for i in range(len(self._shots))]
        weights = _agreed(seen)
        soft = np.zeros((len(points), 3))
        for i, s in enumerate(seen):
            light = np.exp(self._even[i, 0] + normals @ self._even[i, 1:])
            soft += weights[i][:, None] * np.log(s[1] * light + 1e-3)
        total = np.maximum(weights.sum(axis=0), 1e-9)
        # Sharper photos win, and the blend is narrow.
        best: Vec = (weights * np.array([[s[3]] for s in seen])) ** 6
        best /= np.maximum(best.sum(axis=0), 1e-30)
        detail = np.zeros((len(points), 3))
        for i, s in enumerate(seen):
            detail += best[i][:, None] * np.log(s[2])
        return np.exp(soft / total[:, None]) - 1e-3, weights.max(axis=0), np.exp(detail)

    def _balance(self, points: Vec, normals: Vec) -> tuple[Vec, Vec, NDArray[np.integer]]:
        """What to add to each photo, as logarithms: per colour, and by where the surface faces. Also the
        colours of the materials found, and what they belong to.

        Skin, a jacket or hair has one colour wherever it is seen, so what changes with the direction or
        between the photos is the light. Neither does a spot change its colour from one photo to another.
        """
        n = len(self._shots)
        seen = [self._see(i, points, normals) for i in range(n)]
        which, where = np.nonzero(np.stack([(s[0] > 0.15) & (s[4] != BACKGROUND) for s in seen]))
        if len(where) < 200:
            return np.zeros((n, 4, 3)), np.zeros((0, 3)), np.zeros(0, int)
        rng = np.random.default_rng(0)
        pick = rng.permutation(len(where))[:12_000]
        which, where = which[pick], where[pick]
        weight: Vec = np.stack([s[0] for s in seen])[which, where]
        value = np.log(np.stack([s[1] for s in seen])[which, where] + 1e-3)
        kind = np.stack([s[4] for s in seen])[which, where]
        kind = np.where(kind == BODY_SKIN, FACE_SKIN, kind)
        facing = normals[where]
        material = _materials(value, kind)
        count = int(material.max()) + 1
        rows = np.zeros((len(where), count + 4 * n))
        rows[np.arange(len(rows)), material] = 1
        rows[np.arange(len(rows)), count + 4 * which] = -1
        for axis in range(3):
            rows[np.arange(len(rows)), count + 4 * which + 1 + axis] = -facing[:, axis]
        # The same spot in two photos. This ties them together even if one is so dark that its jacket
        # seems to be of another material.
        both = self._shared(seen, normals, count)
        rows = np.vstack([rows, both[0]])
        weight = np.r_[weight, both[1]]
        value = np.vstack([value, both[2]])
        # Without a reason, nothing changes. On average the photos stay as bright as they are.
        calm = np.r_[np.full(count, 1e-6), np.tile([0.002, 0.02, 0.02, 0.02], n)] * weight.sum()
        out, found = np.zeros((n, 4, 3)), np.zeros((count, 3))
        for c in range(3):
            x = np.zeros(rows.shape[1])
            for _ in range(12):
                miss = np.abs(rows @ x - value[:, c])
                k = weight / np.maximum(miss / 0.15, 1)  # folds and prints aren't light
                x = np.linalg.solve((rows * k[:, None]).T @ rows + np.diag(calm), rows.T @ (k * value[:, c]))
            out[:, :, c] = x[count:].reshape(n, 4)
            found[:, c] = x[:count]
        kinds = np.zeros(count, int)
        kinds[material] = kind
        small = np.bincount(material) < 0.05 * np.bincount(kind)[kinds]
        kinds[small] = BACKGROUND  # a button, or a shoe taken for clothes
        return np.clip(out, -1.2, 1.2), found, kinds

    def _shared(
        self, seen: list[tuple[Vec, Vec, Vec, float, NDArray[np.uint8]]], normals: Vec, count: int
    ) -> tuple[Vec, Vec, Vec]:
        """Conditions for spots that two photos show: what separates them there is only the light."""
        n, rng = len(seen), np.random.default_rng(1)
        rows, weights, values = [np.zeros((0, count + 4 * n))], [np.zeros(0)], [np.zeros((0, 3))]
        for i in range(n):
            for j in range(i + 1, n):
                a, b = seen[i], seen[j]
                at = np.flatnonzero((np.minimum(a[0], b[0]) > 0.05) & (a[4] == b[4]) & (a[4] != BACKGROUND))
                at = rng.permutation(at)[:3000]
                row = np.zeros((len(at), count + 4 * n))
                for photo, sign in ((i, -1.0), (j, 1.0)):
                    row[:, count + 4 * photo] = sign
                    row[:, count + 4 * photo + 1 : count + 4 * photo + 4] = sign * normals[at]
                rows.append(row)
                weights.append(2 * np.sqrt(a[0][at] * b[0][at]))
                values.append(np.log(a[1][at] + 1e-3) - np.log(b[1][at] + 1e-3))
        return np.vstack(rows), np.concatenate(weights), np.vstack(values)


def _materials(colours: Vec, kinds: NDArray[np.integer]) -> NDArray[np.int64]:
    """Groups colours that pass into one another without a gap, such as a jacket in light and in shade."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    space = np.hstack([colours, 100.0 * kinds[:, None]])
    tree = cKDTree(space)
    # Soft pictures mix colours along every border. Such mixtures are rare, so only crowded places link up.
    crowd = tree.query_ball_point(space, 0.2, return_length=True)
    dense = crowd > np.maximum(5, 0.02 * np.bincount(kinds)[kinds])
    pairs = tree.query_pairs(0.2, output_type="ndarray")
    pairs = pairs[dense[pairs].all(axis=1)]
    links = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(space), len(space)))
    _, group = connected_components(links, directed=False)
    if not dense.any():
        return np.zeros(len(space), np.int64)
    nearest = np.flatnonzero(dense)[cKDTree(space[dense]).query(space)[1]]
    return np.asarray(np.unique(group[nearest], return_inverse=True)[1].ravel(), np.int64)


def _agreed(seen: list[tuple[Vec, Vec, Vec, float, NDArray[np.uint8]]]) -> Vec:
    """Weights of the photos at each point. Arms are never held the same way twice, so a hand can land on
    trousers. Bare skin on the body counts only where no other photo shows clothes."""
    weights = np.stack([s[0] for s in seen])
    kinds = np.stack([s[4] for s in seen])
    dressed = np.where(kinds == CLOTHES, weights, 0).max(axis=0)
    return np.asarray(np.where((kinds == BODY_SKIN) & (dressed > 0.03), 0.02 * weights, weights))


@dataclass(slots=True)
class _Layers:
    soft: Image  # the photo without detail, from the person only, in even light
    detail: Image  # what the photo has beyond that, as a factor
    rim: Image  # pixels to the edge of the person


def _layers(shot: Shot) -> _Layers:
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    person = shot.labels != BACKGROUND
    rim = np.asarray(distance_transform_edt(np.pad(person, 1)), np.float32)[1:-1, 1:-1]
    inner = (rim > 2).astype(np.float32)
    size = SOFT_MM * shot.head.scale / 2
    total = gaussian_filter(inner, size)
    soft = np.stack([gaussian_filter(shot.light[..., c] * inner, size) for c in range(3)], axis=-1)
    soft /= np.maximum(total, 1e-4)[..., None]
    detail = np.clip((shot.light + 0.004) / (soft + 0.004), 0.05, 8)
    return _Layers(soft, detail, rim)


def _even_clothes(shot: Shot, layers: _Layers, offset: Vec, materials: Vec) -> None:
    """Brings the soft colours of clothes closer to those of their material."""
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree

    here = shot.labels == CLOTHES
    if not here.any() or not len(materials):
        return
    ys, xs = np.nonzero(here)
    box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
    here = here[box]
    value = np.log(layers.soft[box] + 1e-3)
    gap = np.zeros((*here.shape, 3), np.float32)
    seen = value[here] + offset
    aim = materials[cKDTree(materials).query(seen, workers=-1)[1]]
    brighter = (aim - seen).mean(axis=1, keepdims=True)
    gap[here] = np.clip(0.4 * brighter + 0.95 * (aim - seen - brighter), -1.2, 1.2)
    # A gentle change, so that a border between two materials stays one.
    size = SOFT_MM * shot.head.scale / 2
    total = np.maximum(gaussian_filter(here.astype(np.float32), size), 1e-3)
    for c in range(3):
        value[..., c] += np.where(here, gaussian_filter(gap[..., c], size) / total, 0)
    layers.soft[box] = np.exp(value) - 1e-3


def _spread_out(mesh: Mesh, values: Vec, sure: Vec) -> Vec:
    """Values that follow the known ones and pass smoothly through the rest of the surface."""
    import cholespy
    from scipy.sparse import coo_matrix, diags

    n = len(mesh.vertices)
    i, j = mesh.faces.ravel(), np.roll(mesh.faces, -1, axis=1).ravel()
    links = coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    links.data[:] = 1.0
    known = sure > LEAST
    if not known.any():
        raise PaintError("The photos show nothing of the model.")
    middle = np.median(values[known], axis=0)
    hold = np.where(known, 5 * np.minimum(sure, 1), 0) + 1e-6
    system = diags(np.asarray(links.sum(axis=1)).ravel() + hold) - links
    aim = np.where(known[:, None], values, middle)
    entries = system.tocoo()
    solver = cholespy.CholeskySolverD(
        n,
        entries.row.astype(np.int32),
        entries.col.astype(np.int32),
        entries.data.astype(np.float64),
        cholespy.MatrixType.COO,
    )
    found = np.zeros((n, 3))
    solver.solve(np.ascontiguousarray(hold[:, None] * aim), found)
    return found


__all__ = ["PaintError", "Painter", "Shot", "classes", "to_light", "to_srgb"]
