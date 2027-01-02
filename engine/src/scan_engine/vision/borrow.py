"""Pictures of single body parts for a service that makes 3D models, and how its models are fitted.

The pictures show nothing but the part on white. What comes back has its own size, pose and direction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..geometry.hand import Hand, even_skin, pose
from ..geometry.mesh import Mesh, Vec
from ..geometry.shoe import Skin, Stand, closed
from .detect import BACKGROUND, BODY_SKIN, FACE_SKIN, HAIR, detect_hands
from .hands import joints_of
from .paint import Shot, to_srgb
from .render import Camera, Renderer
from .shoes import Worn

Picture = NDArray[np.uint8]
Mask = NDArray[np.bool_]
SIDE = 1024
LEAST_HAND_PX = 90
LEAST_SHOE_PX = 110
WHOLE = 0.85  # of its length has to be seen


def on_white(picture: Picture, mask: Mask) -> Picture | None:
    """The marked part, centred in a white square."""
    import cv2
    from scipy.ndimage import gaussian_filter

    ys, xs = np.nonzero(mask)
    if len(ys) < 400:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    soft = np.clip(gaussian_filter(mask[y0:y1, x0:x1].astype(float), 0.8), 0, 1)[..., None]
    part = picture[y0:y1, x0:x1] * soft + 255 * (1 - soft)
    k = 0.86 * SIDE / max(part.shape[:2])
    size = (max(1, round(part.shape[1] * k)), max(1, round(part.shape[0] * k)))
    part = cv2.resize(part, size, interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
    out = np.full((SIDE, SIDE, 3), 255.0)
    top, left = (SIDE - size[1]) // 2, (SIDE - size[0]) // 2
    out[top : top + size[1], left : left + size[0]] = part
    return np.asarray(np.clip(out, 0, 255).round(), np.uint8)


# ---- hands


def hand_picture(shots: list[Shot], hand: Hand) -> Picture | None:
    """The hand from the photo that shows it largest."""
    best: tuple[float, Shot, Vec] | None = None
    middle = hand.joints.mean(axis=0)
    for shot in shots:
        body = shot.body or shot.head
        h, w = shot.labels.shape
        at = body.project(middle[None])[0]
        rgb = to_srgb(shot.light)
        for wide in (350.0, 550.0):  # an arm rarely hangs exactly as in the scan
            half = wide * body.scale / 2
            x0, y0 = np.maximum(np.round(at - half), 0).astype(int)
            x1, y1 = np.minimum(np.round(at + half), [w, h]).astype(int)
            if x1 - x0 < 64 or y1 - y0 < 64:
                continue
            for found in detect_hands(np.ascontiguousarray(rgb[y0:y1, x0:x1])):
                points = found.points + [x0, y0]
                size = float(np.linalg.norm(np.ptp(points, axis=0)))
                if found.left != hand.left or found.score < 0.7 or size < LEAST_HAND_PX:
                    continue
                if size > 1.6 * 200 * hand.size * body.scale:
                    continue  # too large to be this person's
                if best is None or size * found.score > best[0]:
                    best = size * found.score, shot, points
    if best is None:
        return None
    _, shot, points = best
    rgb = to_srgb(shot.light)
    return on_white(rgb, hand_mask(rgb, points))


def hand_mask(rgb: Picture, points: Vec) -> Mask:
    """The pixels of a hand, found from its joints."""
    import cv2
    from scipy.ndimage import label

    size = float(np.linalg.norm(np.ptp(points, axis=0)))
    pad = round(0.35 * size)
    h, w = rgb.shape[:2]
    x0, y0 = np.maximum(points.min(axis=0).astype(int) - pad, 0)
    x1, y1 = np.minimum(points.max(axis=0).astype(int) + pad, [w, h])
    crop = cv2.cvtColor(np.ascontiguousarray(rgb[y0:y1, x0:x1]), cv2.COLOR_RGB2BGR)
    p = np.round(points - [x0, y0]).astype(np.int32)

    def drawn(width: float) -> Mask:
        out = np.zeros(crop.shape[:2], np.uint8)
        cv2.fillConvexPoly(out, cv2.convexHull(p[[0, 1, 5, 9, 13, 17]]), 1)
        for first in range(1, 21, 4):
            cv2.polylines(out, [p[first : first + 4]], False, 1, max(1, round(width * size)))
        return out > 0

    state = np.full(crop.shape[:2], cv2.GC_BGD, np.uint8)
    state[drawn(0.2)] = cv2.GC_PR_BGD
    state[drawn(0.1)] = cv2.GC_PR_FGD
    state[drawn(0.03)] = cv2.GC_FGD
    cv2.setRNGSeed(0)
    behind, front = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(crop, state, (0, 0, 1, 1), behind, front, 5, cv2.GC_INIT_WITH_MASK)
    good = (state == cv2.GC_FGD) | (state == cv2.GC_PR_FGD)
    pieces, _ = label(good)
    keep = pieces[tuple(p[9][::-1].clip(0, np.array(good.shape) - 1))]
    out = np.zeros((h, w), bool)
    out[y0:y1, x0:x1] = pieces == keep if keep else good
    return out


def fit_hand(model: Mesh, hand: Hand) -> Mesh | None:
    """The model in the pose, size and place of the scanned hand. None if it isn't recognised as a hand."""
    for long in (200.0, 260.0):  # with little or more of the arm
        life = Mesh(model.vertices * (long * hand.size / 1000), model.faces)
        found = joints_of(life, hand.left)
        if found is None:
            continue
        j = found.joints
        shown = Hand(hand.left, j, (j[0] - j[9]) / np.linalg.norm(j[0] - j[9]))
        # Where a finger isn't recognised the lengths are off, and bending would tear it.
        ratio = _bones(j) / _bones(hand.joints)
        if (ratio / np.median(ratio)).max() > 2.2 or (ratio / np.median(ratio)).min() < 0.45:
            continue
        return pose(even_skin(life), shown, hand)
    return None


def _bones(joints: Vec) -> Vec:
    starts = [k for k in range(1, 21) if k % 4]
    return np.asarray(np.linalg.norm(joints[[k + 1 for k in starts]] - joints[starts], axis=1))


# ---- shoes


def shoe_pictures(worn: Worn) -> tuple[list[Picture], bool]:
    """A shoe to be copied, and whether it is a left one.

    That is the photo that shows a whole shoe largest and most from the side. Mostly trousers hide the heel;
    then it is four views of the shoe that was put together from all photos.
    """
    close = _own_photos(worn)
    if close:
        return close
    best: tuple[float, Picture, bool] | None = None
    for g in worn.glimpses:
        for i, part in enumerate(g.parts):
            ys, xs = np.nonzero(part)
            if len(ys) == 0 or max(np.ptp(ys), np.ptp(xs)) < LEAST_SHOE_PX:
                continue
            at = np.round(g.project(i, worn.skin.points)).astype(int)
            size = np.array(part.shape[::-1])
            inside = ((at >= 0) & (at < size)).all(axis=-1)
            at = np.clip(at, 0, size - 1)
            if (inside & part[at[..., 1], at[..., 0]]).any(axis=1).mean() < WHOLE:
                continue
            # From the front or the back, the shape of a shoe can't be seen.
            ahead = g.turns[i][2]
            side = 1 - abs(float((g.pose.turn @ ahead)[2]) / float(np.linalg.norm(ahead)))
            score = len(ys) * side
            if side > 0.25 and (best is None or score > best[0]):
                picture = on_white(g.picture, part)
                if picture is not None:
                    best = score, picture, g.left[i]
    if best:
        return [best[1]], best[2]
    return _all_sides(worn), True


MOST_VIEWS = 4  # that Meshy takes
APART = 40.0  # degrees between two views that are worth sending


def _own_photos(worn: Worn) -> tuple[list[Picture], bool] | None:
    """Up to four sides of a shoe from photos of nothing but shoes. A right shoe in a mirror is a left one."""
    views: list[tuple[float, Vec, Picture, bool]] = []
    for g in worn.glimpses:
        for i, part in enumerate(g.parts if g.own else []):
            picture = on_white(g.picture, part)
            if picture is None:
                continue
            way = (g.pose.camera().eye - g.turns[i][3]) @ g.turns[i][:3].T  # as seen from the shoe
            way /= np.linalg.norm(way)
            # A view from the side and a little above says the most about a shape.
            views.append((np.sqrt(part.sum()) * (0.4 + abs(float(way[0]))), way, picture, g.left[i]))
    if not views:
        return None
    views.sort(key=lambda v: -v[0])
    left = views[0][3]
    kept: list[tuple[Vec, Picture]] = []
    for _, way, picture, mine in views:
        if len(kept) < MOST_VIEWS and all(way @ other < np.cos(np.radians(APART)) for other, _ in kept):
            kept.append((way, picture if mine == left else np.ascontiguousarray(picture[:, ::-1])))
    return [picture for _, picture in kept], left


def _all_sides(worn: Worn) -> list[Picture]:
    from scipy.spatial import cKDTree

    points = worn.points.reshape(-1, 3)
    rays, tree = Renderer(closed(worn.points, Stand(0, 0, 0, True))), cKDTree(points)
    middle = (points.min(axis=0) + points.max(axis=0)) / 2
    out = []
    for turn in (0, 90, 180, 270):
        a = np.radians(turn)
        way = np.array([np.sin(a), 0.3, np.cos(a)])
        camera = Camera(middle + 1500 * way, middle, SIDE, SIDE, mm_per_px=0.32)
        hit = rays.cast(camera)
        picture = np.full((SIDE, SIDE, 3), 255, np.uint8)
        _, near = tree.query(hit.points[hit.mask], workers=-1)
        bright = 0.55 + 0.45 * np.clip(hit.normal[hit.mask] @ np.array([0.3, 0.8, 0.5]), 0, 1)
        light = worn.colour.reshape(-1, 3)[near] * bright[:, None]
        picture[hit.mask] = to_srgb(light[None])[0]
        out.append(picture)
    return out


def fit_shoe(model: Mesh, grid: Skin, left: bool) -> Vec | None:
    """How far (rows, columns) the model's surface lies outside the grid's. None if it isn't such a shoe."""
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree

    from ..geometry.align import apply, similarity

    flip = np.array([1.0 if left else -1.0, 1, 1])  # the grid is a left shoe
    points = model.vertices * flip
    faces = model.faces if left else model.faces[:, ::-1]
    target = grid.points[::6, ::6].reshape(-1, 3)
    tree = cKDTree(grid.points[::2, ::2].reshape(-1, 3))
    lo, hi = target.min(axis=0), target.max(axis=0)
    sample = points[np.random.default_rng(0).choice(len(points), min(6000, len(points)), replace=False)]
    best: tuple[float, Vec] | None = None
    for turn in range(0, 360, 30):
        a = np.radians(turn)
        start = np.eye(4)
        start[:3, :3] = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        p = apply(start, sample)
        k = float((hi - lo)[2] / np.ptp(p[:, 2]))
        start[:3] *= k
        p *= k
        middle = (p.min(axis=0) + p.max(axis=0)) / 2
        start[:3, 3] += [(lo + hi)[0] / 2 - middle[0], lo[1] - p[:, 1].min(), (lo + hi)[2] / 2 - middle[2]]
        m = start
        for _ in range(25):
            q = apply(m, sample)
            there, one = tree.query(q, workers=-1)
            back, two = cKDTree(q).query(target, workers=-1)
            good, fine = there < 2.5 * np.median(there) + 1, back < 2.5 * np.median(back) + 1
            m = similarity(
                np.concatenate([sample[good], sample[two[fine]]]),
                np.concatenate([np.asarray(tree.data)[one[good]], target[fine]]),
            )
        q = apply(m, sample)
        miss = float(np.median(tree.query(q)[0]) + np.median(cKDTree(q).query(target)[0]))
        if best is None or miss < best[0]:
            best = miss, m
    assert best is not None
    if best[0] > 14:
        return None
    reach = 22.0
    rays = Renderer(Mesh(apply(best[1], points), faces))
    flat, way = grid.points.reshape(-1, 3), grid.normals.reshape(-1, 3)
    far, facing, _ = rays.shoot(flat + reach * way, -way)
    gap = (reach - far).reshape(grid.points.shape[:2])
    seen = np.isfinite(gap) & (np.abs(gap) < 12) & ((facing * way).sum(axis=1).reshape(gap.shape) > 0.2)
    if seen.mean() < 0.4:
        return None
    gap = np.where(seen, gap, 0)
    # Holes, as where the foot goes in, take after what is around them.
    out, sure = gap, seen.astype(float)
    for size in (2.0, 6.0, 20.0):
        weight = gaussian_filter(sure, size)
        filled = gaussian_filter(out * sure, size) / np.maximum(weight, 1e-6)
        known = np.clip(sure * 1.0 + (weight > 0.05), 0, 1)
        out = np.where(sure > 0, out, filled)
        sure = np.where(sure > 0, sure, (known > 0) * 0.5)
    return np.asarray(gaussian_filter(out, 0.7))


# ---- hair


@dataclass(slots=True)
class _Side:
    turn: float  # degrees from the front; positive shows the person's left side
    size: float  # pixels per mm
    shot: Shot


def head_pictures(shots: list[Shot], head: Vec) -> list[Picture]:
    """The head from the front, and from up to three other sides."""
    sides = []
    for shot in shots:
        way = shot.head.camera().eye - head
        sides.append(_Side(float(np.degrees(np.arctan2(way[0], way[2]))), shot.head.scale, shot))
    out = []
    for wanted, most in ((0, 50), (90, 50), (180, 50), (-90, 50)):
        near = [s for s in sides if abs((s.turn - wanted + 180) % 360 - 180) < most]
        if near:
            picture = _head_picture(max(near, key=lambda s: s.size).shot, head)
            if picture is not None:
                out.append(picture)
        sides = [s for s in sides if s not in near]
    return out


def _head_picture(shot: Shot, head: Vec) -> Picture | None:
    from scipy.ndimage import label

    h, w = shot.labels.shape
    at = shot.head.project(head[None])[0]
    y, x = np.mgrid[0:h, 0:w]
    reach = 190 * shot.head.scale
    near = (np.abs(x - at[0]) < reach) & (np.abs(y - at[1]) < reach)
    # Hair may hang down over the shoulders. Below the head only hair itself is shown.
    mine = np.isin(shot.labels, (HAIR, FACE_SKIN, BODY_SKIN)) & near
    mine &= (shot.labels != BODY_SKIN) | (y < at[1] + 150 * shot.head.scale)
    mine &= shot.labels != BACKGROUND
    pieces, count = label(mine)
    if not count:
        return None
    size = np.bincount(pieces.ravel())
    size[0] = 0
    return on_white(to_srgb(shot.light), pieces == size.argmax())


def fit_head(model: Mesh, face: Vec) -> Mesh | None:
    """The model of the head in the place of the scan's. `face` are the scan's landmarks."""
    from ..geometry.align import apply, find_landmarks, fit_points

    for turn in (0, 90, 270, 180):
        a = np.radians(turn)
        spin = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        turned = Mesh(model.vertices @ spin.T * 0.28, model.faces)
        marks = find_landmarks(turned)
        if marks is None:
            continue
        both = marks.seen & np.isfinite(face[:, 0])
        if both.sum() < 200:
            continue
        m, _ = fit_points(marks.points[both], face[both])
        miss = np.linalg.norm(apply(m, marks.points[both]) - face[both], axis=1)
        if np.median(miss) < 9:
            return turned.transformed(m)
    return None
