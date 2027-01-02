"""Rebuilds the shoes from the photos.

A scanner sees shoes as lumps that melt into the floor. Photos show what they are made of, but people never
stand twice in the same way, so each shoe is found in each photo on its own. Everything the photos show is
then brought onto one common shoe, because the left one is the mirror image of the right one, and what one
photo hides another one shows. From there come the line where the sole ends, the parts the shoe is sewn from
and its colours.

The parts become relief: what is sewn on nearer to the toe or the sole usually lies on top of the rest.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ..geometry.mesh import Mesh, Vec
from ..geometry.repair import crossing_faces
from ..geometry.shoe import SOLE_SHARE, STATIONS, Shoe, ShoeError, Skin, Stand, closed, find_shoes, skin
from ..geometry.shoe import soften as _soft
from .camera import Pose
from .detect import BACKGROUND, CLOTHES

Mask = NDArray[np.bool_]

STEP_MM = 0.8  # distance of points on the new shoe
TROUSERS_MM2 = 2500.0  # dark patches smaller than this belong to the shoe
OVERLAY_MM, CORD_MM, SEAM_MM, FINE_MM = 0.9, 0.8, 0.7, 0.35
KINDS = 7  # colours to tell apart
BENDS = 5  # how freely one view is bent to meet the others


@dataclass(slots=True)
class Glimpse:
    """The shoes in one photo. Everything is in pixels of the box."""

    box: tuple[int, int, int, int]
    pose: Pose
    picture: NDArray[np.uint8]
    cloth: Mask
    photo: int  # its number
    odd: Vec  # how little each pixel looks like the floor
    parts: list[Mask]
    left: list[bool]
    turns: list[Vec] = field(default_factory=list)  # (4, 3): axes of the shoe in the world, and its origin
    miss: list[float] = field(default_factory=list)  # typical distance of the outlines in mm
    own: bool = False  # from a photo of nothing but shoes

    def project(self, i: int, points: Vec) -> Vec:
        world = points.reshape(-1, 3) @ self.turns[i][:3] + self.turns[i][3]
        return (self.pose.project(world) - self.box[:2]).reshape(*points.shape[:-1], 2)


@dataclass(slots=True)
class Worn:
    """The rebuilt shoe, and where the scan's feet stand."""

    shoe: Shoe
    stands: list[Stand]
    skin: Skin
    relief: Vec  # (rows, columns) in mm along the normals
    colour: Vec  # (rows, columns, 3), amounts of light
    sure: Vec  # (rows, columns), 0 where no photo shows the shoe
    glimpses: list[Glimpse]

    @property
    def points(self) -> Vec:
        return self.skin.points + self.relief[..., None] * self.skin.normals

    def colours(self, names: list[str], shapes: list[tuple[int, ...]]) -> dict[str, NDArray[np.generic]]:
        """What is needed to colour both shoes, and under each photo's name the pixels that show them."""
        points = np.concatenate([t.place(self.points.reshape(-1, 3)) for t in self.stands])
        zero = [t.place(np.zeros((1, 3))) for t in self.stands]
        flat = self.skin.normals.reshape(-1, 3)
        normals = np.concatenate([t.place(flat) - o for t, o in zip(self.stands, zero, strict=True)])
        out: dict[str, NDArray[np.generic]] = {
            "points": points.astype(np.float32),
            "normals": normals.astype(np.float32),
            "light": np.tile(self.colour.reshape(-1, 3), (2, 1)).astype(np.float32),
            "sure": np.tile(self.sure.ravel(), 2).astype(np.float32),
        }
        for g in self.glimpses:
            if g.own:
                continue
            shown = np.zeros(shapes[g.photo][:2], bool)
            x0, y0, x1, y1 = g.box
            shown[y0:y1, x0:x1] = np.any(g.parts, axis=0)
            out[names[g.photo]] = np.packbits(shown)
        return out


def rebuild(
    mesh: Mesh,
    photos: list[tuple[NDArray[np.uint8], NDArray[np.uint8], Pose] | None],
    progress: Callable[[float, str], None] = lambda *_: None,
    look_closer: Callable[[Shoe], list[Glimpse]] = lambda _: [],
) -> Worn:
    """`photos` are the pictures, what each pixel shows, and the camera found for the body, if any.
    `look_closer` finds the shoes in the photos that show nothing else."""
    progress(0.0, "Finding the shoes")
    shoe, stands = find_shoes(mesh)
    progress(0.05, "Finding the shoes in the photos")
    glimpses = look_closer(shoe)
    for i, photo in enumerate(photos):
        progress(0.3 + 0.4 * i / max(len(photos), 1), "Finding the shoes in the photos")
        glimpse = _glimpse(i, *photo, shoe, stands) if photo else None
        if glimpse and _place(glimpse, shoe, stands):
            glimpses.append(glimpse)
    if not glimpses:
        raise ShoeError("No photo shows both shoes clearly enough to rebuild them.")
    progress(0.75, "Rebuilding the shoes")
    # Where the sole ends changes the shape a little, and with it where everything lies.
    for _ in range(2):
        colour, sure = _unfold(skin(shoe, 1.6), glimpses)
        shoe.sole = _sole_line(shoe, skin(shoe, 1.6), colour, sure)
    grid = skin(shoe, STEP_MM)
    colour, sure = _unfold(grid, glimpses)
    relief = settled(grid, _relief(grid, colour, sure), stands[0])
    return Worn(shoe, stands, grid, relief, _complete(colour, sure), sure, glimpses)


# ---- finding the shoes in a photo


def _glimpse(
    number: int,
    rgb: NDArray[np.uint8],
    labels: NDArray[np.uint8],
    pose: Pose,
    shoe: Shoe,
    stands: list[Stand],
) -> Glimpse | None:
    """The part of a photo around the feet, with what is trousers and what is shoe."""
    import cv2
    from scipy.ndimage import binary_opening, label
    from scipy.ndimage import distance_transform_edt as away_from

    s = pose.scale
    toes = np.array([t.place(np.array([[0, 30, 0.9 * shoe.length]]))[0] for t in stands])
    spots = pose.project(np.vstack([toes, [[t.x, 60, t.z] for t in stands]]))
    lo = np.maximum(spots.min(axis=0) - 230 * s, 0).astype(int)
    hi = np.minimum(spots.max(axis=0) + 200 * s, [rgb.shape[1], rgb.shape[0]]).astype(int)
    if (hi - lo < 200 * s).any():
        return None
    window = slice(lo[1], hi[1]), slice(lo[0], hi[0])
    picture, labels = rgb[window], labels[window]
    person = labels != BACKGROUND
    lab = cv2.cvtColor(picture, cv2.COLOR_RGB2LAB).astype(float)
    shin = (labels == CLOTHES) & (np.arange(len(labels))[:, None] < 0.3 * len(labels))
    if shin.sum() < 200:
        return None
    cloth_colour = np.median(lab[shin], axis=0)
    apart = np.sqrt((((lab - cloth_colour) / [1.6, 1, 1]) ** 2).sum(axis=2))
    trousers = apart < max(14.0, 3 * float(np.median(apart[shin])))

    # A shadow makes the floor darker and leaves its hue, so hue tells the floor from everything else.
    legs = person | trousers
    beyond = away_from(~legs)
    far = beyond > min(150 * s, float(np.percentile(beyond, 60)))
    if far.sum() < 1000:
        return None
    soft = cv2.GaussianBlur(picture, (0, 0), max(0.6, 0.8 * s)).astype(float)
    light = np.log((soft / 255) ** 2.2 + 0.004)
    bright = light.mean(axis=2)
    hue = np.stack([light[..., 0] - light[..., 1], light[..., 1] - light[..., 2]], axis=-1)
    low, high = np.percentile(bright[far], [2, 98])
    y, x = np.mgrid[: len(labels), : labels.shape[1]] / max(labels.shape)
    one = np.ones_like(bright)
    terms = np.stack([one, np.clip(bright, low, high), x, y, x * y, x * x, y * y], axis=-1)
    off = hue - terms @ np.linalg.lstsq(terms[far], hue[far], rcond=None)[0]
    spread = np.linalg.inv(np.cov(off[far].T) + 0.02**2 * np.eye(2))
    odd = np.sqrt(np.einsum("hwi,ij,hwj->hw", off, spread, off))
    odd /= 1 + np.clip((low - bright) / 1.2, 0, 3)  # hue says little in the dark
    odd = np.hypot(odd, np.clip(bright - high, 0, None) / 0.06)

    r = max(1, round(2 * s))
    dark, _ = label(binary_opening(trousers & (odd > 2)))
    size = np.bincount(dark.ravel())
    size[0] = 0
    cloth = cv2.dilate((size > TROUSERS_MM2 * s * s)[dark].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    piece, _ = label(binary_opening((odd > 6) & ~cloth & (beyond < 200 * s), iterations=r))
    size = np.bincount(piece.ravel())
    size[0] = 0
    # A shoe is close to a trouser leg.
    touching = np.bincount(piece[away_from(~cloth) < 8 * s], minlength=len(size)) > 0
    size[~touching] = 0
    order = [i for i in np.argsort(-size)[:2] if size[i] > 400 * s * s]
    if len(order) < 2:
        return None
    parts = [piece == i for i in order]

    # Which one is which: the camera knows roughly where each foot should be.
    middle = np.array([np.argwhere(p).mean(axis=0)[::-1] for p in parts])
    want = pose.project(toes) - lo
    want += middle.mean(axis=0) - want.mean(axis=0)
    straight = np.linalg.norm(middle - want, axis=1).sum()
    crossed = np.linalg.norm(middle - want[::-1], axis=1).sum()
    left = [True, False] if straight <= crossed else [False, True]
    box = (int(lo[0]), int(lo[1]), int(hi[0]), int(hi[1]))
    return Glimpse(box, pose, picture, cloth, number, odd, parts, left)


def _border(mask: Mask) -> Vec:
    import cv2

    found = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    return np.asarray(max(found, key=len)[:, 0], float)


def hull_of(points: Vec) -> Vec:
    from scipy.spatial import ConvexHull

    return np.asarray(points[ConvexHull(points).vertices])


def outside(hull: Vec, points: Vec) -> Vec:
    """Distance of points from a convex outline, negative inside."""
    step = np.roll(hull, -1, axis=0) - hull
    normal = np.stack([step[:, 1], -step[:, 0]], axis=1)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    away = points[:, None] - hull
    within = ((away * normal).sum(axis=2)).max(axis=1) <= 0
    t = np.clip((away * step).sum(axis=2) / np.maximum((step**2).sum(axis=1), 1e-9), 0, 1)
    gap = np.linalg.norm(away - t[..., None] * step, axis=2).min(axis=1)
    return np.where(within, -gap, gap)


def ring(hull: Vec, count: int) -> Vec:
    closed = np.vstack([hull, hull[:1]])
    way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    at = np.linspace(0, way[-1], count, endpoint=False)
    return np.stack([np.interp(at, way, closed[:, k]) for k in range(2)], axis=1)


def _place(g: Glimpse, shoe: Shoe, stands: list[Stand]) -> bool:
    """Finds how each shoe stands in the photo. Both share one floor."""
    from scipy.ndimage import distance_transform_edt as away_from
    from scipy.ndimage import map_coordinates
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    s, origin = g.pose.scale, np.array(g.box[:2])
    right = g.pose.camera().basis()[0]
    mine = [stands[0] if left else stands[1] for left in g.left]
    middle = np.mean([[t.x, 0, t.z] for t in stands], axis=0) + [0, 0, 0.5 * shoe.length]
    body = shoe.surface(*np.meshgrid(np.linspace(0, 1, 40) ** 0.7, np.linspace(0, 1, 31), indexing="ij"))
    body = body.reshape(-1, 3)
    front = body[body[:, 2] > 0.4 * shoe.length]

    def put(p: Vec, i: int, points: Vec) -> Vec:
        world = Stand(p[2 + 3 * i], p[3 + 3 * i], p[4 + 3 * i], g.left[i]).place(points) - middle
        return np.asarray(Rotation.from_rotvec(p[1] * right).apply(world) + middle + [0, p[0], 0])

    def seen(p: Vec, i: int, points: Vec) -> Vec:
        return g.pose.project(put(p, i, points)) - origin

    def read() -> list[tuple[Vec, Vec]]:
        out = []
        clear = away_from(~g.cloth)
        for part in g.parts:
            edge = _border(part)
            free = clear[edge[:, 1].astype(int), edge[:, 0].astype(int)] > 4 * s  # not where trousers begin
            out.append((edge[free][::3] + 0.5, away_from(~(part | g.cloth))))
        return out

    def miss(p: Vec) -> Vec:
        turned = np.array([p[4 + 3 * i] - t.yaw for i, t in enumerate(mine)])
        # The person may have turned, but the feet keep roughly their angle to each other.
        out = [np.array([p[0] / 15, p[1] / 0.12, turned.mean() / 0.35, (turned[0] - turned[1]) / 0.12])]
        for i, (edge, beyond) in enumerate(outlines):
            hull = hull_of(seen(p, i, body))
            far = outside(hull, edge) / s
            over = map_coordinates(beyond, ring(hull, 120)[:, ::-1].T - 0.5, order=1, mode="nearest") / s
            out.append(_soft(far, 4.0) * 10 / np.sqrt(len(far)))
            out.append(_soft(over, 8.0) * 8 / np.sqrt(120))
        return np.concatenate(out)

    def solve(start: Vec) -> tuple[Vec, float]:
        steps = [10, 0.1, *[10, 10, 0.1] * len(g.parts)]
        found = least_squares(miss, start, x_scale=steps, diff_step=1e-4, max_nfev=30)
        return found.x, float(found.cost)

    outlines = read()
    if any(len(edge) < 20 for edge, _ in outlines):
        return False
    tries = []
    for turn in np.radians([-25, 0, 25]):
        for tilt in (0.0, 0.2):
            p = np.r_[0.0, tilt, np.concatenate([[t.x, t.z, t.yaw + turn] for t in mine])]
            for i, part in enumerate(g.parts):  # bring the toe to the shoe, along the floor
                aim = np.argwhere(part).mean(axis=0)[::-1]
                for _ in range(4):
                    here = seen(p, i, front).mean(axis=0)
                    slope = np.zeros((2, 2))
                    for k in range(2):
                        q = p.copy()
                        q[2 + 3 * i + k] += 1
                        slope[:, k] = seen(q, i, front).mean(axis=0) - here
                    p[2 + 3 * i : 4 + 3 * i] += np.linalg.lstsq(slope, aim - here, rcond=1e-3)[0]
            tries.append(solve(p))
    p = min(tries, key=lambda t: t[1])[0]
    for _ in range(2):  # now that the place is known, look for the edges again
        found = [_cut_out(g, hull_of(seen(p, i, body))) for i in range(len(g.parts))]
        if any(part is None for part in found):
            return False
        g.parts = [part for part in found if part is not None]
        outlines = read()
        if any(len(edge) < 20 for edge, _ in outlines):
            return False
        p = solve(p)[0]
    g.turns, g.miss = [], []
    for i in range(len(g.parts)):
        zero = put(p, i, np.zeros((1, 3)))
        g.turns.append(np.vstack([put(p, i, np.eye(3)) - zero, zero]))
        far = np.abs(outside(hull_of(seen(p, i, body)), outlines[i][0])) / s
        g.miss.append(float(np.median(far)))
    return max(g.miss) < 5


def _cut_out(g: Glimpse, hull: Vec) -> Mask | None:
    """The exact shape of a shoe in the photo, given roughly where it is."""
    import cv2
    from scipy.ndimage import binary_opening, label
    from scipy.ndimage import distance_transform_edt as away_from

    s = g.pose.scale
    flat = np.zeros(g.cloth.shape, np.uint8)
    cv2.fillConvexPoly(flat, np.round(hull).astype(np.int32), 1)
    inside = flat > 0
    deep, beyond = away_from(inside), away_from(~inside)
    near, around = beyond < 14 * s, beyond < 30 * s
    guess = np.full(flat.shape, cv2.GC_BGD, np.uint8)
    guess[near] = cv2.GC_PR_BGD
    guess[inside | (near & (g.odd > 5))] = cv2.GC_PR_FGD
    guess[(deep > 14 * s) | (inside & (g.odd > 7))] = cv2.GC_FGD
    guess[(beyond > 4 * s) & (g.odd < 1.5)] = cv2.GC_BGD
    guess[g.cloth] = cv2.GC_BGD
    floor = around & ~near & ~g.cloth
    if floor.sum() < 50 or not (guess == cv2.GC_FGD).any():
        return None
    picture = g.picture.copy()
    picture[g.cloth] = np.median(g.picture[floor], axis=0)
    ys, xs = np.nonzero(around)
    box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
    part = guess[box].copy()
    cv2.setRNGSeed(0)
    whole = (0, 0, part.shape[1], part.shape[0])  # not used, as the mask says it all
    back, fore = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(picture[box].copy(), part, whole, back, fore, 5, cv2.GC_INIT_WITH_MASK)
    out = np.zeros(flat.shape, bool)
    out[box] = (part == cv2.GC_FGD) | (part == cv2.GC_PR_FGD)
    piece, count = label(binary_opening(out & ~g.cloth, iterations=max(1, round(2 * s))))
    if not count:
        return None
    size = np.bincount(piece.ravel())
    size[0] = 0
    return np.asarray(piece == size.argmax()) if size.max() > 400 * s * s else None


# ---- one shoe from all of them


def _unfold(grid: Skin, glimpses: list[Glimpse]) -> tuple[Vec, Vec]:
    """Colours of the common shoe as amounts of light, and how well the photos show each point."""
    from .paint import to_light

    views, weights = [], []
    closer = any(g.own for g in glimpses)
    for g in glimpses:
        light = to_light(g.picture)
        for i in range(len(g.parts)):
            view, weight = _peel(g, i, light, grid)
            if closer and not g.own:
                weight = 0.5 * weight  # it only adds what the close-ups don't show
            views.append(np.log(view + 0.005))
            weights.append(weight)
    seen = np.stack(weights)
    # The sides show best where everything is, so the photo that shows most of one goes first.
    off = np.abs(grid.around - 0.5)
    sides = off > 0.28
    order = np.argsort(-(seen[:, :, sides] ** 2).sum(axis=(1, 2)))
    total, colour = np.zeros(seen.shape[1:]), np.zeros((*seen.shape[1:], 3))
    kept = np.zeros(seen.shape[1:])
    for i in order:
        view, weight = views[i], weights[i]
        if kept.any():
            mean = colour / np.maximum(total, 1e-9)[..., None]
            view, weight = _follow(view, weight, mean, kept)
        both = (weight > 0.3) & (kept > 0.3)
        if both.sum() > 50:
            mean = colour / np.maximum(total, 1e-9)[..., None]
            view = view + np.clip(np.median(mean[both] - view[both], axis=0), -1, 1)
        share = weight**6
        colour += share[..., None] * view
        total += share
        kept = np.maximum(kept, weight)
    return np.exp(colour / np.maximum(total, 1e-30)[..., None]) - 0.005, kept


def _peel(g: Glimpse, i: int, light: NDArray[np.float32], grid: Skin) -> tuple[Vec, Vec]:
    """What one photo shows of one shoe, laid out on the grid."""
    from scipy.ndimage import distance_transform_edt as away_from
    from scipy.ndimage import map_coordinates

    at = np.moveaxis(g.project(i, grid.points)[..., ::-1] - 0.5, -1, 0)
    world = grid.points @ g.turns[i][:3] + g.turns[i][3]
    toward = g.pose.camera().eye - world
    facing = np.einsum("hwi,hwi->hw", toward, grid.normals @ g.turns[i][:3])
    facing /= np.linalg.norm(toward, axis=2)
    rim = map_coordinates(away_from(g.parts[i]), at, order=1) / g.pose.scale
    view = np.stack([map_coordinates(light[..., k], at, order=1, mode="nearest") for k in range(3)], axis=-1)
    # In double precision: views are bent later by looking at very small steps.
    return view.astype(float), np.clip((facing - 0.12) / 0.6, 0, 1) * np.clip((rim - 1) / 3, 0, 1)


def _follow(view: Vec, weight: Vec, mean: Vec, kept: Vec) -> tuple[Vec, Vec]:
    """Bends a view a little, so that its lines meet those of the others."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    from scipy.optimize import least_squares

    rows, columns = weight.shape
    use = (weight > 0.2) & (kept > 0.2)
    if use.sum() < 200:
        return view, weight
    y, x = np.mgrid[:rows, :columns].astype(float)
    pick = np.flatnonzero(use)[:: max(1, int(use.sum()) // 3000)]
    trust = np.sqrt(np.minimum(weight, kept).ravel()[pick])[:, None]
    # Beyond the toe there is nothing to move to, so the shift fades out there.
    hold = np.clip((rows - 1 - y) / 8, 0, 1)
    down, across = _spline(rows, BENDS), _spline(columns, BENDS)
    at_pick = down[pick // columns][:, :, None] * across[pick % columns][:, None, :]
    at_pick = at_pick.reshape(len(pick), -1) * hold.ravel()[pick, None]
    move = np.zeros(2 * BENDS * BENDS)
    step_mm = 173 / columns  # about this much is around a shoe
    for blur in (10 / step_mm, 4 / step_mm):  # first the large patches, then the lines
        a = np.stack([gaussian_filter(mean[..., k], blur) for k in range(3)], axis=-1)
        b = np.stack([gaussian_filter(view[..., k], blur) for k in range(3)], axis=-1)

        def miss(p: Vec, a: Vec = a, b: Vec = b) -> Vec:
            grid = p.reshape(2, BENDS, BENDS)
            step = at_pick @ p.reshape(2, -1).T
            at = np.stack([y.ravel()[pick] + step[:, 0], x.ravel()[pick] + step[:, 1]])
            there = np.stack([map_coordinates(b[..., k], at, order=1, mode="nearest") for k in range(3)], -1)
            gap = a.reshape(-1, 3)[pick] - there
            gap = _soft((gap - np.median(gap, axis=0)) * trust, 0.3) / np.sqrt(len(pick)) * 60
            bend = [np.diff(grid, axis=1).ravel(), np.diff(grid, axis=2).ravel()]
            return np.r_[gap.ravel(), 0.31 * step_mm * np.concatenate(bend), 0.05 * step_mm * p]

        move = least_squares(miss, move, x_scale=2.0, max_nfev=25).x
    both = np.einsum("ri,cj,kij->krc", down, across, move.reshape(2, BENDS, BENDS)) * hold
    if np.abs(both[:, use]).max() > 0.15 * min(rows, columns):
        return view, 0.5 * weight
    at = np.stack([y + both[0], x + both[1]])
    moved = np.stack([map_coordinates(view[..., k], at, order=1, mode="nearest") for k in range(3)], -1)
    return moved, map_coordinates(weight, at, order=1)


def _spline(count: int, knots: int) -> Vec:
    """Smooth weights of evenly spread knots at each of `count` places."""
    from scipy.interpolate import CubicSpline

    return np.asarray(CubicSpline(np.linspace(0, 1, knots), np.eye(knots))(np.linspace(0, 1, count)))


def _sole_line(shoe: Shoe, grid: Skin, colour: Vec, sure: Vec) -> Vec:
    """How high the sole is, from where its colour ends. Where it can't be seen, it stays as it was."""
    from scipy.ndimage import gaussian_filter1d

    value = np.log(np.clip(colour, 0, None) + 0.02)
    y = grid.points[..., 1]
    heights = np.linspace(8, 42, 69)
    cost = np.zeros((len(grid.along), len(heights)))
    evidence = np.zeros(len(grid.along))
    half = len(grid.around) // 2
    for side in (slice(None, half), slice(None, half, -1)):
        for i in range(len(grid.along)):
            here, level, known = value[i, side], y[i, side], sure[i, side]
            order = np.argsort(level)
            if known.max() < 0.3:
                continue
            line = np.stack([np.interp(heights, level[order], here[order, k]) for k in range(3)], axis=1)
            trust = np.interp(heights, level[order], known[order])
            smooth = gaussian_filter1d(line, 4, axis=0)
            step = np.linalg.norm(np.gradient(smooth, axis=0), axis=1) * np.clip(2 * trust, 0, 1)
            cost[i] -= step / max(float(step.max()), 0.02)
            evidence[i] += 1
    # It goes on along the shoe without jumps, and near where soles usually end.
    usual = np.interp(grid.along, STATIONS, shoe.sole)
    lift = shoe.spring * np.clip((grid.along - 0.72) / 0.28, 0, 1) ** 2
    cost = gaussian_filter1d(cost, 3, axis=0) + ((heights - (usual + lift)[:, None]) / 18) ** 2
    reach = np.abs(heights[:, None] - heights) ** 2 * 0.6
    total, back = cost.copy(), np.zeros(cost.shape, int)
    for i in range(1, len(cost)):
        way = total[i - 1][:, None] + reach
        back[i] = way.argmin(axis=0)
        total[i] += way.min(axis=0)
    path = np.zeros(len(cost), int)
    path[-1] = total[-1].argmin()
    for i in range(len(cost) - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    line = gaussian_filter1d(heights[path] - lift, 8)
    found = (evidence > 0) & (grid.along < 0.97)
    if found.sum() < 10:
        return shoe.sole
    ratio = line[found] / usual[found]
    return np.asarray(shoe.sole * np.clip(np.interp(STATIONS, grid.along[found], ratio), 0.5, 1.6))


def _complete(colour: Vec, sure: Vec) -> Vec:
    """Fills what no photo shows: from the other side of the shoe, else from what is next to it."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    known = sure > 0.1
    other, there = colour[:, ::-1], known[:, ::-1]
    out = np.where((known | ~there)[..., None], colour, other)
    known = known | there
    near = distance_transform_edt(~known, return_distances=False, return_indices=True)
    out = out[near[0], near[1]]
    soft = np.stack([gaussian_filter(out[..., k], 6) for k in range(3)], axis=-1)
    return np.asarray(np.where(known[..., None], out, soft))


# ---- relief


def _relief(grid: Skin, colour: Vec, sure: Vec) -> Vec:
    """Height of the sewn parts, the seams between them and fine marks, in mm."""
    import cv2
    from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, label

    from .paint import to_srgb

    rows, columns = sure.shape
    whole = _complete(colour, sure)
    shown = (sure > 0.15) | (sure > 0.15)[:, ::-1]
    lab = cv2.cvtColor(to_srgb(whole), cv2.COLOR_RGB2LAB)
    even = cv2.bilateralFilter(cv2.medianBlur(lab, 5), 9, 18, 4)
    even = cv2.bilateralFilter(even, 9, 18, 4).astype(np.float32) * np.array([0.6, 1, 1], np.float32)
    cv2.setRNGSeed(0)
    ending = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.3)
    pixels = even[shown]
    if len(pixels) < 500:
        return np.zeros((rows, columns))
    no_labels = np.zeros((len(pixels), 1), np.int32)
    _, _, centres = cv2.kmeans(pixels, KINDS, no_labels, ending, 3, cv2.KMEANS_PP_CENTERS)
    centres = _merge_close(np.asarray(centres, np.float32), 13.0)
    kind = np.linalg.norm(even[:, :, None] - centres, axis=3).argmin(axis=2)
    votes = np.stack([gaussian_filter((kind == k).astype(float), 1.2) for k in range(len(centres))])
    kind = votes.argmax(axis=0)

    around = np.minimum(grid.around, 1 - grid.around)
    upper = around > SOLE_SHARE
    # The body of the shoe is the part that reaches furthest up the foot; what borders on it lies on it.
    area = np.zeros((rows, columns), int)
    count = 0
    for k in range(len(centres)):
        piece, n = label((kind == k) & upper & shown)
        area[piece > 0] = piece[piece > 0] + count
        count += n
    size = np.bincount(area.ravel(), minlength=count + 1)
    size[0] = 0
    tiny = size * STEP_MM**2 < 110  # mm²; smaller patches are light and dirt
    area[tiny[area]] = 0
    height = np.zeros((rows, columns))
    top = np.zeros(count + 1)
    middle = np.abs(grid.around - 0.5) < 0.08
    np.add.at(top, area[:, middle].ravel(), np.tile(1 - grid.along[:, None], (1, int(middle.sum()))).ravel())
    top[0] = 0
    if top.any():
        level = {int(top.argmax()): 0}
        ring = [int(top.argmax())]
        while ring:
            after = []
            for i in ring:
                beside = np.unique(area[binary_dilation(area == i, iterations=5)])
                for j in beside:
                    if j and int(j) not in level:
                        level[int(j)] = level[i] + 1
                        after.append(int(j))
            ring = after
        for i, step in level.items():
            here = area == i
            thick = 2 * distance_transform_edt(np.pad(here, 1)).max() * STEP_MM
            # A narrow strip is a cord. It lies on what is next to it.
            height[here] = CORD_MM + OVERLAY_MM if thick < 9 and step else min(step, 2) * OVERLAY_MM
    known = area > 0
    if known.any():  # tiny patches take after what is next to them
        near = distance_transform_edt(~known, return_distances=False, return_indices=True)
        height = np.where(upper, height[near[0], near[1]], 0)
        # Where no photo shows anything, the height is a guess and has no edges.
        hidden = np.clip(distance_transform_edt(~shown) * STEP_MM / 8, 0, 1)
        height += hidden * (gaussian_filter(height, 10) - height)
    height = gaussian_filter(height, 0.9)

    borders = np.zeros((rows, columns), bool)
    if known.any():
        area = area[near[0], near[1]]
    borders[:, 1:] |= area[:, 1:] != area[:, :-1]
    borders[1:] |= area[1:] != area[:-1]
    borders &= upper & shown
    height -= SEAM_MM * np.exp(-((distance_transform_edt(~borders) * STEP_MM / 0.8) ** 2)) * borders.any()

    # Stitches, folds and notches are lines darker than what surrounds them.
    bright = np.log(whole.mean(axis=2) + 0.02)
    fine = gaussian_filter(bright, 1.0) - gaussian_filter(bright, 5.0)
    typical = max(float(np.std(fine[shown])), 1e-3)
    mark = np.clip(fine / typical, -2.5, 1.2)
    fade = np.clip(distance_transform_edt(np.pad(shown, 1, mode="edge"))[1:-1, 1:-1] / 8, 0, 1)
    height += FINE_MM * mark * fade
    # Nothing at the ground and at the very ends, where the surface turns sharply.
    ends = np.clip(np.minimum(np.arange(rows), np.arange(rows)[::-1]) / 10, 0, 1)
    return np.asarray(height * np.clip((around - 0.03) / 0.05, 0, 1) * ends[:, None])


def settled(grid: Skin, relief: Vec, stand: Stand) -> Vec:
    """Weakens the relief where the surface would run through itself."""
    from scipy.ndimage import binary_dilation, gaussian_filter

    for attempt in range(6):
        solid = closed(grid.points + relief[..., None] * grid.normals, stand)
        bad = np.unique(solid.faces[crossing_faces(solid)])
        if not len(bad):
            break
        where = np.zeros(relief.shape, bool)
        where.ravel()[bad] = True
        near = binary_dilation(where, iterations=2 + attempt).astype(float)
        relief = relief * (1 - np.minimum(1.5 * gaussian_filter(near, 1.5), 1))
    return relief


def _merge_close(centres: NDArray[np.float32], least: float) -> NDArray[np.float32]:
    out: list[NDArray[np.float32]] = []
    for c in centres:
        if all(np.linalg.norm(c - o) > least for o in out):
            out.append(c)
    return np.array(out)
