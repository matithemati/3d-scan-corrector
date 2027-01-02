"""Close-ups of shoes and hands whose true shape, place and colours are known."""

import numpy as np

from scan_engine.geometry.hand import Hand, solid
from scan_engine.geometry.mesh import Mesh
from scan_engine.geometry.shoe import Stand, closed, ordinary, skin
from scan_engine.vision.paint import to_srgb
from scan_engine.vision.render import Camera, Renderer

RED, WHITE, BLUE = (0.45, 0.06, 0.09), (0.7, 0.68, 0.62), (0.05, 0.1, 0.6)
LEFT, RIGHT = Stand(0, 0, 0, True), Stand(-125, -10, -0.08, False)
SIZE = 1200, 900
FOCAL = 26 / 43.27 * float(np.hypot(*SIZE))  # as the main camera of a phone


def together(parts: list[Mesh]) -> Mesh:
    start = np.cumsum([0, *(len(p.vertices) for p in parts)])
    faces = [p.faces + n for p, n in zip(parts, start, strict=False)]
    return Mesh(np.concatenate([p.vertices for p in parts]), np.concatenate(faces).astype(np.int32))


def leg(stand: Stand) -> Mesh:
    x, _, z = stand.place(np.array([[0, 60, 70.0]]))[0]
    a = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    rings = [np.c_[x + 62 * np.sin(a), np.full(64, y), z + 62 * np.cos(a)] for y in (45.0, 600.0)]
    i, j = np.arange(64), (np.arange(64) + 1) % 64
    faces = np.concatenate([np.c_[i, j, 64 + j], np.c_[i, 64 + j, 64 + i]])
    return Mesh(np.concatenate(rings), faces.astype(np.int32))


def shoe_photo(
    yaw: float,
    tilt: float,
    stands: list[Stand],
    worn: bool = False,
    upper: tuple[float, float, float] = RED,
    floor: tuple[float, float, float] = (0.42, 0.27, 0.15),
) -> tuple[np.ndarray, Camera]:
    """Shoes of 265 by 98 mm on a floor with a grain and a shadow. The outer side has a blue patch."""
    grid = skin(ordinary(265, 98), 2.0)
    mesh = together([closed(grid.points, s) for s in stands])
    middle = mesh.vertices.mean(axis=0)
    middle[1] = 100 if worn else 40
    a, b = np.radians([yaw, tilt])
    far = 560 + 160 * len(stands) + 160 * worn
    eye = middle + far * np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)])
    camera = Camera(eye, middle, *SIZE, focal_px=FOCAL)
    rays = camera.rays()[..., 3:]
    ground = eye + rays * (-eye[1] / np.minimum(rays[..., 1:2], -1e-3))
    grain = 1 + 0.12 * np.sin(ground[..., :1] / 9 + 2 * np.sin(ground[..., 2:] / 150))
    close = np.linalg.norm((ground - middle)[..., [0, 2]], axis=2)[..., None] / 170
    out = np.array(floor) * grain * (1 - 0.4 * np.exp(-(close**4)))
    hit = Renderer(mesh).cast(camera)
    p = np.nan_to_num(hit.points)
    colour, nearest = np.full(p.shape, upper), np.full(p.shape[:2], np.inf)
    for stand in stands:
        x, y, z = np.moveaxis(stand.back(p.reshape(-1, 3)).reshape(p.shape), -1, 0)
        mine = np.abs(x) < nearest
        nearest = np.minimum(nearest, np.abs(x))
        colour[mine & (y < 27)] = WHITE
        colour[mine & (x > 0) & (np.abs(z - 120) < 25) & (y > 30)] = BLUE
    out[hit.mask] = (colour * (0.6 + 0.4 * hit.normal[..., 1:2].clip(0)))[hit.mask]
    if worn:
        legs = Renderer(together([leg(s) for s in stands])).cast(camera)
        far_leg = np.linalg.norm(np.nan_to_num(legs.points) - eye, axis=2)
        front = legs.mask & (~hit.mask | (far_leg < np.linalg.norm(p - eye, axis=2)))
        out[front] = (np.array([0.02, 0.03, 0.08]) * (0.7 + 0.3 * np.abs(legs.normal[..., :1])))[front]
    return to_srgb((out + np.random.default_rng(1).normal(0, 0.006, out.shape)).clip(0)), camera


def hand_photo(hand: Hand, from_back: bool = True, polish: tuple[float, float, float] | None = None):
    """An open hand before a dark wall, with or without painted nails. Also its camera."""
    mesh = solid(hand, 1.0, arm_mm=90)
    middle = hand.joints.mean(axis=0) + 25 * hand.arm
    way = hand.back if from_back else -hand.back
    camera = Camera(middle + 420 * way, middle, 900, 1200, focal_px=1400.0)
    hit = Renderer(mesh).cast(camera)
    out = np.full((1200, 900, 3), (0.05, 0.06, 0.07))
    colour = np.full(out.shape, (0.55, 0.3, 0.21))
    if polish and from_back:
        p = np.nan_to_num(hit.points)
        for tip in range(8, 21, 4):
            a, b = hand.joints[tip - 1], hand.joints[tip]
            nail = np.linalg.norm(p - (a + 0.8 * (b - a) + 6 * hand.back), axis=2) < 7
            colour[nail] = polish
    light = 0.55 + 0.45 * (hit.normal @ way).clip(0)[..., None]
    out[hit.mask] = (colour * light)[hit.mask]
    return to_srgb((out + np.random.default_rng(2).normal(0, 0.004, out.shape)).clip(0)), camera
