"""Photos of nothing but shoes or hands, which the user adds on their own.

They show far more than a photo of the whole person, but not where the camera was. A shoe is set apart from
the floor, and the camera is found from its outline: the shoe of the scan gives the shape and the size. A hand
is recognised by its joints.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ..geometry.hand import FINGERS, ORDINARY_MM, RADII
from ..geometry.mesh import Vec
from ..geometry.shoe import Shoe, Stand, closed, skin, soften
from .camera import Pose, focal_px, looking
from .render import Renderer
from .shoes import Glimpse, hull_of, outside, ring

Picture = NDArray[np.uint8]
Mask = NDArray[np.bool_]
Side = Literal["left", "right", "both"]

LONGEST = 1800  # pixels; more shows nothing that the new parts could hold
ROUGH = 640  # enough for finding what stands out
DARKEST = 1.5  # how much darker a shadow makes the ground, as a logarithm


def smaller(rgb: Picture, longest: int = LONGEST) -> Picture:
    import cv2

    k = longest / max(rgb.shape[:2])
    if k >= 1:
        return rgb
    size = round(rgb.shape[1] * k), round(rgb.shape[0] * k)
    return np.asarray(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), np.uint8)


# ---- shoes


@dataclass(slots=True)
class ShoePhoto:
    picture: Picture
    focal: float  # pixels
    side: Side | None  # which shoe it is; None if nobody knows
    number: int


def things(rgb: Picture) -> tuple[list[Mask], Mask]:
    """What stands out from the ground: the largest thing, and a second one of about its size. Also where
    legs and trousers are, which go on beyond the picture."""
    import cv2
    from scipy.ndimage import binary_fill_holes, binary_opening

    small = smaller(rgb, ROUGH)
    h, w = small.shape[:2]
    soft = cv2.GaussianBlur(small, (0, 0), 1.2)
    light = np.log((soft.astype(float) / 255) ** 2.2 + 0.006)
    bright = light.mean(axis=2)
    hue = np.stack([light[..., 0] - light[..., 1], light[..., 1] - light[..., 2]], axis=-1)
    y, x = np.mgrid[:h, :w] / max(h, w)
    frame = max(4, round(0.05 * min(h, w)))
    edge = np.ones((h, w), bool)
    edge[frame:-frame, frame:-frame] = False
    # The ground changes slowly from place to place. A leg or a wall at the edge is not part of it.
    terms = np.stack([np.ones_like(x), x, y, x * y, x * x, y * y], axis=-1)
    what = np.concatenate([1.5 * hue, 0.6 * bright[..., None]], axis=-1)
    use, off = edge, np.zeros_like(what)
    for _ in range(6):
        off = what - terms @ np.linalg.lstsq(terms[use], what[use], rcond=None)[0]
        far = np.linalg.norm(off, axis=2)
        use = edge & (far < max(2.5 * float(np.median(far[use])), 0.05))
    # A shadow makes the ground darker and leaves its hue, so hue tells the ground from everything else.
    low, high = np.percentile(bright[use], [2, 98])
    terms = np.concatenate([terms, np.clip(bright, low, high)[..., None]], axis=-1)
    off = hue - terms @ np.linalg.lstsq(terms[use], hue[use], rcond=None)[0]
    spread = np.linalg.inv(np.cov(off[use].T) + 0.02**2 * np.eye(2))
    odd = np.sqrt(np.einsum("hwi,ij,hwj->hw", off, spread, off))
    odd /= 1 + np.clip((low - bright) / 1.2, 0, 3)  # hue says little in the dark
    odd = np.hypot(odd, np.clip(bright - high, 0, None) / 0.06)
    odd = np.hypot(odd, np.clip(low - bright - DARKEST, 0, None) / 0.1)
    odd = cv2.GaussianBlur(odd, (0, 0), 1.0)
    guess = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    guess[odd > 3.5] = cv2.GC_PR_FGD
    guess[(odd > 7) & ~use] = cv2.GC_FGD
    guess[odd < 2] = cv2.GC_BGD
    if (guess == cv2.GC_FGD).mean() < 0.005:
        return [], np.zeros(rgb.shape[:2], bool)
    cv2.setRNGSeed(0)
    back, fore = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(small.copy(), guess, (0, 0, 1, 1), back, fore, 5, cv2.GC_INIT_WITH_MASK)
    good = (guess == cv2.GC_FGD) | (guess == cv2.GC_PR_FGD)
    even = max(1, round(0.006 * max(h, w)))
    good = binary_opening(binary_fill_holes(good), iterations=even)
    cloth = _legs(small, good)
    if cloth.any():
        good = binary_opening(good & ~cloth, iterations=even)
    pieces = _largest(good, 0.004 * h * w)

    def full(mask: Mask) -> Mask:
        large = cv2.resize(mask.astype(np.float32), rgb.shape[1::-1], interpolation=cv2.INTER_CUBIC)
        return np.asarray(large > 0.5)

    return [full(p) for p in pieces], full(cloth)


def _largest(mask: Mask, least: float) -> list[Mask]:
    from scipy.ndimage import label

    piece, count = label(mask)
    if not count:
        return []
    size = np.bincount(piece.ravel())
    size[0] = 0
    order = np.argsort(-size)[:2]
    return [np.asarray(piece == i) for i in order if size[i] > max(least, 0.4 * size[order[0]])]


def _legs(rgb: Picture, good: Mask) -> Mask:
    """What is joined to the edge of the picture and looks the same all along."""
    import cv2
    from scipy.ndimage import binary_dilation, binary_opening, label

    h, w = good.shape
    band = max(6, h // 40)
    out = np.zeros((h, w), bool)
    pieces, count = label(good)
    rim = np.ones((h, w), bool)
    rim[band:-band, band:-band] = False
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (0, 0), 1.0), cv2.COLOR_RGB2LAB).astype(float) * [0.6, 1, 1]
    for i in range(1, count + 1):
        mine = pieces == i
        start = mine & rim
        if start.sum() < 2 * band * band:
            continue
        # Skin and cloth may both show, and light changes along a leg, so it grows step by step.
        leg = start
        for _ in range(60):
            near = binary_dilation(leg, iterations=band) & mine & ~leg
            if not near.any():
                break
            here = binary_dilation(near, iterations=2 * band) & leg
            middle = np.median(lab[here], axis=0)
            usual = float(np.median(np.linalg.norm(lab[here] - middle, axis=1)))
            new = near & (np.linalg.norm(lab - middle, axis=2) < max(9.0, 3 * usual))
            if new.sum() < 0.15 * near.sum():
                break
            leg = leg | new
        out |= binary_opening(leg, iterations=2) | start
    return out


@dataclass(slots=True)
class _Edge:
    """The outline of a thing, and which shoes it has to be made of."""

    line: Vec  # where it ends; not where trousers begin
    hull: Vec
    beyond: Vec | None  # distance from it and the trousers that may hide some of it
    from_leg: Vec | None  # distance from the trousers alone, negative inside
    shoes: list[int]


def _edges(pieces: list[Mask], cloth: Mask, shoes: list[list[int]]) -> list[_Edge]:
    import cv2
    from scipy.ndimage import distance_transform_edt as away_from

    out = []
    clear = away_from(~cloth) if cloth.any() else None
    h, w = cloth.shape
    for piece, mine in zip(pieces, shoes, strict=True):
        found = cv2.findContours(piece.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        line = np.asarray(max(found, key=len)[:, 0], float)
        hull = hull_of(line)
        if clear is None:
            out.append(_Edge(ring(hull, 160), hull, None, None, mine))
            continue
        x, y = line.astype(int).T
        free = (clear[y, x] > 0.015 * max(h, w)) & ((line > 3) & (line < [w - 4, h - 4])).all(axis=1)
        line = line[free]
        some = line[:: max(1, len(line) // 240)]
        out.append(_Edge(some, hull, away_from(~(piece | cloth)), clear - away_from(cloth), mine))
    return out


def _turned(yaw: float, tilt: float, roll: float) -> Vec:
    """World to camera. Yaw 0 looks at the toe, a tilt of 90 degrees from straight above."""
    right, down, away = looking(float(np.degrees(yaw)))
    away, down = np.cos(tilt) * away + np.sin(tilt) * down, np.cos(tilt) * down - np.sin(tilt) * away
    right, down = np.cos(roll) * right + np.sin(roll) * down, np.cos(roll) * down - np.sin(roll) * right
    return np.stack([right, down, away])


@dataclass(slots=True)
class _Scene:
    """Shoes on the floor in front of a camera. The first one is where its own axes are."""

    shoe: Shoe
    lefts: list[bool]
    focal: float
    width: int
    height: int
    points: Vec

    def pose(self, p: Vec) -> Pose:
        middle = np.array([0, 40.0, self.shoe.length / 2])
        turn = _turned(p[0], p[1], p[2])
        return Pose(middle, turn, p[3:5].copy(), float(np.exp(p[5])), self.focal, self.width, self.height)

    def stands(self, p: Vec) -> list[Stand]:
        out = [Stand(0, 0, 0, self.lefts[0])]
        if len(self.lefts) > 1:
            out.append(Stand(p[6], p[7], p[8], self.lefts[1]))
        return out

    def seen(self, p: Vec) -> list[Vec]:
        pose = self.pose(p)
        return [pose.project(s.place(self.points)) for s in self.stands(p)]

    def start(self, yaw: float, tilt: float, hull: Vec) -> Vec:
        p = np.array([yaw, tilt, 0, self.width / 2, self.height / 2, 0, 0, 0, 0], float)
        if len(self.lefts) > 1:
            beside = 1.25 * float((self.shoe.outer + self.shoe.inner).max())
            p[6] = -beside if self.lefts[0] else beside
        else:
            p = p[:6]
        p[5] = np.log(self.focal / 1500)
        for _ in range(4):
            here = np.concatenate(self.seen(p))
            p[5] += np.log(np.linalg.norm(np.ptp(hull, axis=0)) / np.linalg.norm(np.ptp(here, axis=0)))
            here = np.concatenate(self.seen(p))
            p[3:5] += (hull.min(axis=0) + hull.max(axis=0) - here.min(axis=0) - here.max(axis=0)) / 2
        return p

    def solve(self, start: Vec, edges: list[_Edge], rounds: int) -> tuple[Vec, float]:
        from scipy.ndimage import map_coordinates
        from scipy.optimize import least_squares

        scale = float(np.exp(start[5]))
        aside = start[6:7].copy()
        ankle = np.array([[0, 110.0, 0.25 * self.shoe.length]])
        toe = np.array([[0, 35.0, 0.93 * self.shoe.length]])

        def miss(p: Vec) -> Vec:
            seen, pose, stands = self.seen(p), self.pose(p), self.stands(p)
            high = np.degrees(p[1])
            usual = [np.degrees(p[2]) / 12, max(0.0, -high) / 4, max(0.0, high - 90) / 4]
            if len(p) > 6:
                usual += [(p[6] - aside[0]) / 60, p[7] / 60, p[8] / 0.3]
                usual.append(max(0.0, 0.76 * abs(aside[0]) - abs(p[6])) / 4)  # one can't stand in the other
            out = [np.array(usual)]
            for e in edges:
                hull = hull_of(np.concatenate([seen[i] for i in e.shoes]))
                far = outside(hull, e.line) / scale
                around = ring(hull, 120)
                if e.beyond is None:
                    over = outside(e.hull, around) / scale
                else:
                    over = map_coordinates(e.beyond, around[:, ::-1].T, order=1, mode="nearest") / scale
                if e.from_leg is not None:
                    # A leg stands above the heel and never hides the toe. Else the two could be mistaken.
                    for spot, sign in ((ankle, 1), (toe, -1)):
                        at = pose.project(np.concatenate([stands[i].place(spot) for i in e.shoes]))
                        gap = map_coordinates(e.from_leg, at[:, ::-1].T, order=1, mode="nearest") / scale
                        out.append(soften(np.maximum(sign * gap, 0) / 8, 2.0))
                out.append(soften(far, 5.0) * 8 / np.sqrt(len(far)))
                out.append(soften(over, 8.0) * 8 / np.sqrt(len(over)))
            return np.concatenate(out)

        if rounds == 0:
            return start, float(0.5 * (miss(start) ** 2).sum())
        sizes = [0.1, 0.1, 0.05, 20 * scale, 20 * scale, 0.05, 20, 20, 0.1][: len(start)]
        found = least_squares(miss, start, x_scale=sizes, diff_step=1e-4, max_nfev=rounds)
        return found.x, float(found.cost)


MOST_MISS_MM = 5.0
LEAST_SHOWN = 0.85  # of the shoe that should show has to stand out from the ground
UNLIKELY = 60.0  # an unknown side is taken for the outer one, unless the inner one fits about 1 mm better


def shoe_in(photo: ShoePhoto, shoe: Shoe) -> Glimpse | None:
    """Where the camera was, and which pixels show which shoe. None if no shoe can be made out."""
    pieces, cloth = things(photo.picture)
    if not pieces:
        return None
    if photo.side in ("left", "right"):
        tries = [([pieces[0]], [photo.side == "left"], [[0]])]
    else:
        tries = [([pieces[0]], [True], [[0]]), ([pieces[0]], [False], [[0]])]
        if len(pieces) > 1:
            tries = [(pieces, [True, False], [[0], [1]]), (pieces, [True, False], [[1], [0]])]
        elif photo.side == "both":
            tries = [([pieces[0]], [True, False], [[0, 1]])]
        else:
            tries.append(([pieces[0]], [True, False], [[0, 1]]))
    h, w = photo.picture.shape[:2]
    rough = shoe.surface(*np.meshgrid(np.linspace(0, 1, 14) ** 0.8, np.linspace(0, 1, 15), indexing="ij"))
    fine = shoe.surface(*np.meshgrid(np.linspace(0, 1, 40) ** 0.7, np.linspace(0, 1, 31), indexing="ij"))
    found: list[tuple[float, _Scene, Vec, list[Mask], list[_Edge]]] = []
    for masks, lefts, mine in tries:
        edges = _edges(masks, cloth, mine)
        if min(len(e.line) for e in edges) < 20:
            return None
        scene = _Scene(shoe, lefts, photo.focal, w, h, rough.reshape(-1, 3))
        hull = hull_of(np.concatenate([e.hull for e in edges]))
        starts = [
            scene.solve(scene.start(yaw, tilt, hull), edges, 0)
            for yaw in np.radians(np.arange(0, 360, 24))
            for tilt in np.radians([8, 30, 55, 80])
        ]
        starts.sort(key=lambda s: s[1])
        better = sorted((scene.solve(p, edges, 8) for p, _ in starts[:10]), key=lambda s: s[1])
        scene.points = fine.reshape(-1, 3)
        p, cost = min((scene.solve(p, edges, 25) for p, _ in better[:3]), key=lambda s: s[1])
        if len(lefts) == 1 and photo.side is None and not _shows_outside(scene.pose(p), lefts[0]):
            cost += UNLIKELY
        if len(lefts) == 2 and photo.side is None and len(pieces) == 1:
            cost = 3 * cost + UNLIKELY  # it has more freedom
        found.append((cost, scene, p, masks, edges))
    _, scene, p, masks, edges = min(found, key=lambda f: f[0])
    return _glimpse(photo, scene, p, masks, cloth, edges)


def _shows_outside(pose: Pose, left: bool) -> bool:
    return bool((pose.camera().eye[0] > 0) == left)


def _glimpse(
    photo: ShoePhoto, scene: _Scene, p: Vec, pieces: list[Mask], cloth: Mask, edges: list[_Edge]
) -> Glimpse | None:
    from scipy.ndimage import distance_transform_edt as away_from

    pose, stands = scene.pose(p), scene.stands(p)
    seen = scene.seen(p)
    misses = []
    for e in edges:
        far = np.abs(outside(hull_of(np.concatenate([seen[i] for i in e.shoes])), e.line)) / pose.scale
        misses.append(float(np.median(far)))
    if max(misses) > MOST_MISS_MM:
        return None
    # Where two shoes touch or hide each other, the nearer one is what shows.
    h, w = photo.picture.shape[:2]
    step = max(1.0, max(h, w) / 500)
    camera = pose.camera().window((0, 0, w, h), step)
    grid = skin(scene.shoe, 5.0)
    depth = [
        np.where(hit.mask, np.linalg.norm(np.nan_to_num(hit.points) - camera.eye, axis=2), np.inf)
        for hit in (Renderer(closed(grid.points, s)).cast(camera) for s in stands)
    ]
    rows = np.minimum((np.arange(h) / step).astype(int), camera.height - 1)
    columns = np.minimum((np.arange(w) / step).astype(int), camera.width - 1)
    parts = []
    for i in range(len(stands)):
        shape = np.isfinite(depth[i])
        beyond = away_from(~shape) * step / pose.scale
        mine = beyond < 9
        for j in range(len(stands)):
            if j != i:
                other = np.isfinite(depth[j])
                mine &= ~(other & (depth[j] < depth[i]))
                mine &= shape | other | (beyond < away_from(~other) * step / pose.scale)
        piece = next(m for m, e in zip(pieces, edges, strict=True) if i in e.shoes)
        part = piece & mine[np.ix_(rows, columns)]
        wanted = shape & ~np.any([np.isfinite(d) & (d < depth[i]) for d in depth], axis=0)
        wanted_here = wanted[np.ix_(rows, columns)] & ~cloth
        if part.sum() < 2000 or (wanted_here & piece).sum() < LEAST_SHOWN * wanted_here.sum():
            return None
        parts.append(part)
    turns = [
        np.vstack([s.place(np.eye(3)) - s.place(np.zeros((1, 3))), s.place(np.zeros((1, 3)))]) for s in stands
    ]
    empty = np.zeros((h, w), bool)
    return Glimpse(
        (0, 0, w, h), pose, photo.picture, empty, photo.number, np.zeros((1, 1)), parts, list(scene.lefts),
        turns, misses * (len(stands) if len(misses) == 1 else 1), own=True,
    )  # fmt: skip


def side_of(glimpse: Glimpse) -> Side:
    return "both" if len(glimpse.left) > 1 else "left" if glimpse.left[0] else "right"


# ---- hands


@dataclass(slots=True)
class HandPhoto:
    """One hand in a close-up."""

    left: bool
    picture: Picture
    points: Vec  # (21, 2)
    mask: Mask
    of_back: bool

    @property
    def size(self) -> float:
        return float(np.linalg.norm(np.ptp(self.points, axis=0)))

    @property
    def stretched(self) -> float:
        """How open the hand is: 1 if every finger points straight away from the wrist."""
        p = self.points
        shares = []
        for name, (a, b, c, d) in FINGERS.items():
            if name == "thumb":
                continue
            way = np.linalg.norm(np.diff(p[[0, a, b, c, d]], axis=0), axis=1).sum()
            shares.append(float(np.linalg.norm(p[d] - p[0]) / way))
        palm = np.linalg.norm(p[9] - p[0])
        fingers = np.linalg.norm(p[12] - p[9]) / max(float(palm), 1e-6)
        return float(min(shares)) * float(np.clip(fingers / 0.75, 0, 1))


def hands_in(rgb: Picture, side: Side = "both") -> list[HandPhoto]:
    """`side` corrects the detector, which at times takes a left hand for a right one."""
    from .borrow import hand_mask
    from .detect import detect_hands

    rgb = smaller(rgb)
    found = [h for h in detect_hands(rgb) if h.score > 0.5]
    found.sort(key=lambda h: -float(np.ptp(h.points, axis=0).max()))
    if side != "both":
        found = found[:1]
    out = []
    for h in found:
        p = h.points
        left = h.left if side == "both" else side == "left"
        a, b = p[5] - p[0], p[17] - p[0]
        out.append(HandPhoto(left, rgb, p, hand_mask(rgb, p), bool((a[0] * b[1] - a[1] * b[0] < 0) == left)))
    return out


OPEN = 0.9


def thickness(photos: list[HandPhoto]) -> dict[str, float]:
    """How thick the fingers are next to an ordinary hand of the same length. Only open hands show it."""
    from scipy.ndimage import map_coordinates

    seen: dict[str, list[float]] = {name: [] for name in FINGERS}
    for photo in photos:
        if photo.stretched < OPEN:
            continue
        p = photo.points
        length = float(np.linalg.norm(np.diff(p[[0, 9, 10, 11, 12]], axis=0), axis=1).sum())
        for name, numbers in FINGERS.items():
            for (a, b), usual in zip(pairwise(p[list(numbers)]), RADII[name][1::2], strict=True):
                way = (b - a) / max(float(np.linalg.norm(b - a)), 1e-6)
                side = np.array([-way[1], way[0]])
                ordinary = 2 * 1.05 * usual / ORDINARY_MM * length
                at = np.linspace(-1.5, 1.5, 241) * ordinary
                for share in (0.4, 0.5, 0.6):
                    line = a + share * (b - a) + at[:, None] * side
                    on = map_coordinates(photo.mask.astype(float), line[:, ::-1].T, order=1) > 0.5
                    if not on[120]:
                        continue
                    before, after = np.flatnonzero(~on[:120]), np.flatnonzero(~on[121:])
                    if len(before) and len(after):  # else it touches the next finger
                        wide = (at[121 + after[0]] - at[before[-1]]) / ordinary
                        if 0.6 < wide < 1.4:
                            seen[name].append(float(wide))
    known = {name: float(np.median(v)) for name, v in seen.items() if len(v) >= 3}
    return {name: float(np.clip(v, 0.8, 1.25)) for name, v in known.items()}


def _spot(light: Vec, at: Vec, radius: float) -> Vec:
    """The usual colour around a place."""
    y, x = np.mgrid[: light.shape[0], : light.shape[1]]
    near = np.hypot(x + 0.5 - at[0], y + 0.5 - at[1]) < max(radius, 1.5)
    return np.asarray(np.median(light[near], axis=0))


def nail_colour(photos: list[HandPhoto]) -> Vec | None:
    """What the colour of the skin has to be multiplied with for painted nails. None if they are bare."""
    from .paint import to_light

    shares = []
    for photo in photos:
        if not photo.of_back or photo.stretched < OPEN:
            continue
        light, p = np.asarray(to_light(photo.picture), float), photo.points
        for name, (_, b, c, d) in FINGERS.items():
            if name == "thumb":  # it is mostly seen from the side
                continue
            bone = float(np.linalg.norm(p[d] - p[c]))
            nail = _spot(light, p[c] + 0.8 * (p[d] - p[c]), 0.13 * bone)
            shares.append(nail / (_spot(light, (p[b] + p[c]) / 2, 0.2 * bone) + 1e-4))
    if len(shares) < 3:
        return None
    nail = np.asarray(np.median(shares, axis=0))
    # Bare nails differ a little from skin. Only a clear difference in hue or a dark colour is polish.
    step = np.log(nail / nail.mean())
    bare = np.log(np.array([1.12, 1.08, 1.1]) / 1.1)
    painted = float(np.abs(step - bare).max()) > 0.3 or float(nail.mean()) < 0.5 or float(nail.mean()) > 2.2
    alike = float(np.median(np.abs(np.log(np.array(shares) / nail)))) < 0.25
    return np.clip(nail, 0.02, 4) if painted and alike else None


def views_of(photos: list[HandPhoto], left: bool) -> list[HandPhoto]:
    """The best photo of a hand, and one of its other side if the hand is held alike there."""
    mine = [h for h in photos if h.left == left and h.size > 150]
    mine.sort(key=lambda h: -h.size * h.stretched**2)
    if not mine:
        return []
    best = mine[0]
    for other in mine[1:]:
        if other.of_back != best.of_back and _alike(best.points, other.points * [-1, 1]):
            return [best, other]
    return [best]


def _alike(a: Vec, b: Vec) -> bool:
    """Whether the joints lie alike, apart from place, size and a turn in the picture."""
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    u, s, v = np.linalg.svd(b.T @ a)
    flip = np.diag([1, np.sign(np.linalg.det(u @ v))])
    k = float((s * np.diag(flip)).sum() / (b**2).sum())
    miss = np.linalg.norm(k * b @ u @ flip @ v - a, axis=1)
    return float(miss.mean()) < 0.07 * float(np.linalg.norm(np.ptp(a, axis=0)))


__all__ = ["HandPhoto", "ShoePhoto", "focal_px", "hands_in", "nail_colour", "shoe_in", "side_of", "things"]
__all__ += ["smaller", "thickness", "views_of"]
