"""Work that runs inside a job process. Each task reports progress and saves its result in the project."""

from __future__ import annotations

import errno
import hashlib
import os
import re
import shutil
import unicodedata
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray

from ..api.schemas import (
    AdjustRequest,
    CheckScanRequest,
    CleanScan,
    Detected,
    Diagnostics,
    EvenRequest,
    ExportedModel,
    ExportRequest,
    Fix,
    ImportPhotosRequest,
    ImportScanRequest,
    MatchPhotosRequest,
    MergedModel,
    MergeRequest,
    PaintRequest,
    Photo,
    PhotoCamera,
    PhotoMatch,
    PhotoTags,
    PrepareScanRequest,
    RebuildRequest,
    Rebuilt,
    Refinement,
    RefinePass,
    RefineRequest,
    Role,
    Scan,
    ScanSettings,
    Subject,
    Texture,
    Touch,
)
from ..project.store import Store, beside, new_id

if TYPE_CHECKING:
    from ..ai.marked import Marked
    from ..ai.refine import Head, Seen, State
    from ..geometry.deform import Edit
    from ..geometry.hand import Hand
    from ..geometry.mesh import Mesh
    from ..geometry.shoe import Shoe
    from ..geometry.texture import Unwrapped
    from ..vision.camera import Pose
    from ..vision.close_ups import HandPhoto
    from ..vision.paint import Painter, Shot
    from ..vision.render import Renderer
    from ..vision.shoes import Glimpse, Worn


FEET_MM = 130.0  # new shoes are shown in as much detail as the head


class UserError(Exception):
    """A problem the user can act on. Its message is shown as is."""


@dataclass(slots=True)
class Context:
    store: Store
    progress: Callable[[float, str], None]
    notes: list[str] = field(default_factory=list)
    secret: str | None = field(default=None, repr=False)  # the API key, only for the job that needs it


def _clean(ctx: Context, raw: Mesh, role: Role, s: ScanSettings, start: float) -> tuple[str, CleanScan]:
    """Apply the settings and save the clean mesh and its screen copy."""
    from ..geometry.prepare import median_edge, prepare, view_proxy
    from ..geometry.topology import analyse

    def step(share: float, text: str) -> None:
        ctx.progress(start + (0.98 - start) * share, text)

    both = "Turning the scan upright and removing the floor"
    step(0.0, both if role == "body" else "Turning the scan upright")
    try:
        done = prepare(
            raw, role, s.up, s.facing, s.unit, s.correction, floor=s.remove_floor, islands=s.remove_islands
        )
    except ValueError as e:
        raise UserError("Nothing was left after removing the floor. Check which way is up.") from e
    step(0.35, "Checking the result")
    state = analyse(done.mesh)
    step(0.55, "Preparing the 3D view")
    revision = new_id()
    vertices, faces = view_proxy(done.mesh)
    step(0.9, "Saving")
    ctx.store.save_mesh(role, "clean", revision, done.mesh)
    ctx.store.save_view(role, revision, vertices, faces)
    lo, hi = done.mesh.bounds
    w, h, d = (float(v) for v in hi - lo)
    return revision, CleanScan(
        triangles=len(done.mesh.faces),
        vertices=len(done.mesh.vertices),
        size=(w, h, d),
        median_edge=median_edge(done.mesh),
        floor_found=done.floor_found,
        floor_removed=done.floor_removed,
        islands_removed=done.islands_removed,
        boundary_loops=state.boundary_loops,
        watertight=state.watertight,
    )


def import_scan(req: ImportScanRequest, ctx: Context) -> None:
    from ..geometry.floor import find_floor
    from ..geometry.io import StlError, read_stl, weld
    from ..geometry.orient import MM_PER, detect_orientation, guess_unit, rotation
    from ..geometry.topology import analyse

    ctx.progress(0.02, "Reading file")
    try:
        soup = read_stl(req.path)
    except FileNotFoundError as e:
        raise UserError("The file could not be found.") from e
    except PermissionError as e:
        raise UserError("The app is not allowed to read this file.") from e
    except StlError as e:
        raise UserError(str(e)) from e

    ctx.progress(0.15, "Joining triangles")
    corners = soup.triangles.reshape(-1, 3)
    extent = float((corners.max(axis=0) - corners.min(axis=0)).max())
    rough, _ = guess_unit(extent, req.role)
    raw = weld(soup.triangles, req.weld_tolerance_mm / MM_PER[rough])
    if len(raw.faces) == 0:
        raise UserError("This file contains no surface.")
    triangles = len(soup.triangles)
    del corners

    ctx.progress(0.35, "Looking for damage")
    lo, hi = raw.bounds
    x, y, z = (float(v) for v in hi - lo)
    diagnostics = Diagnostics(
        encoding=soup.encoding,
        triangles=triangles,
        raw_vertices=triangles * 3,
        welded_vertices=len(raw.vertices),
        size=(x, y, z),
        **asdict(analyse(raw)),
    )
    del soup

    ctx.progress(0.45, "Finding the face to see which way is up")
    pose = detect_orientation(raw, req.role)
    if req.role == "body" and not pose.face_height:
        # Without a face the person's height decides the unit, and a floor would distort it.
        upright = raw.transformed(rotation(pose.up, pose.facing))
        floor = find_floor(upright)
        top = float(upright.bounds[1][1])
        extent = top - float(floor.coefficients[0]) if floor else top - float(upright.bounds[0][1])
        del upright
    unit, clear = guess_unit(extent, req.role, pose.face_height)
    # Both scans come from the same scanner, so a height correction made on one applies to the other.
    other = ctx.store.scan("face" if req.role == "body" else "body")
    correction = other.settings.correction if other and other.settings.unit == unit else 1.0
    settings = ScanSettings(up=pose.up, facing=pose.facing, unit=unit, correction=correction)

    revision = new_id()
    ctx.store.save_mesh(req.role, "raw", revision, raw)
    clean_revision, clean = _clean(ctx, raw, req.role, settings, 0.6)
    ctx.store.save_scan(
        Scan(
            role=req.role,
            revision=f"{revision}.{clean_revision}",
            source_name=Path(req.path).name,
            settings=settings,
            detected=Detected(settings=settings, orientation_from=pose.source, unit_clear=clear),
            diagnostics=diagnostics,
            clean=clean,
        )
    )


def _existing(ctx: Context, role: Role) -> Scan:
    scan = ctx.store.scan(role)
    if scan is None:
        raise UserError("Import this scan first.")
    return scan


def prepare_scan(req: PrepareScanRequest, ctx: Context) -> None:
    scan = _existing(ctx, req.role)
    ctx.progress(0.02, "Loading the scan")
    raw = ctx.store.load_mesh(req.role, "raw")
    revision, clean = _clean(ctx, raw, req.role, req.settings, 0.1)
    update = {
        "revision": f"{scan.revision.split('.')[0]}.{revision}",
        "settings": req.settings,
        "clean": clean,
    }
    ctx.store.save_scan(scan.model_copy(update=update))


def check_scan(req: CheckScanRequest, ctx: Context) -> None:
    from ..geometry.repair import crossing_faces
    from ..geometry.topology import collapsed, non_manifold_vertices

    scan = _existing(ctx, req.role)
    ctx.progress(0.05, "Checking for surfaces that touch at a point")
    raw = ctx.store.load_mesh(req.role, "raw")
    raw = raw.submesh(~collapsed(raw.faces))  # already counted, and they would show up again here
    touching = non_manifold_vertices(raw)
    ctx.progress(0.45, "Checking for surfaces that pass through each other")
    crossing = int(crossing_faces(raw).sum())
    found = {"non_manifold_vertices": touching, "self_intersecting_faces": crossing}
    ctx.store.save_scan(scan.model_copy(update={"diagnostics": scan.diagnostics.model_copy(update=found)}))


def merge_scans(req: MergeRequest, ctx: Context) -> None:
    from ..geometry.align import MergeError, align
    from ..geometry.export import wall_thickness
    from ..geometry.merge import join
    from ..geometry.prepare import focused_proxy
    from ..vision.render import Renderer

    body_scan, face_scan = ctx.store.scan("body"), ctx.store.scan("face")
    if body_scan is None or face_scan is None:
        raise UserError("Import both the body scan and the face scan first.")
    ctx.progress(0.01, "Loading both scans")
    body, face = ctx.store.load_mesh("body", "clean"), ctx.store.load_mesh("face", "clean")
    pins: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] | None = None
    if req.settings.pins is not None:
        pins = {p.name: (np.array(p.face), np.array(p.body)) for p in req.settings.pins}
    try:
        ctx.progress(0.05, "Lining up the two faces")
        body_rays = Renderer(body)
        fit = align(body, face, body_rays, Renderer(face), pins)
        face = face.transformed(fit.matrix)
        offset = req.settings.seam_offset_mm

        def step(p: float, text: str) -> None:
            # Almost always the first of four attempts succeeds, so give it most of the bar.
            ctx.progress(0.2 + (0.6 * p * 4 if p <= 0.25 else 0.6 + 0.1 * p), text)

        joined = join(body, face, fit.frame, body_rays, Renderer(face), offset, step)
    except MergeError as e:
        raise UserError(str(e)) from e
    del face, body_rays

    mesh = joined.repaired.mesh
    ctx.progress(0.88, "Preparing the 3D view")
    revision = new_id()
    head = fit.frame.centre
    close_up = 1.2 * fit.frame.face_height
    before = focused_proxy(body, head, close_up)
    del body
    vertices, faces = focused_proxy(mesh, head, close_up)
    ctx.progress(0.94, "Measuring how thick it is")
    thickness = wall_thickness(mesh, Renderer(mesh), vertices)
    ctx.progress(0.97, "Saving")
    ctx.store.save_mesh("merged", "clean", revision, mesh)
    ctx.store.save_view("merged", revision, vertices, faces)
    ctx.store.save_view("before", revision, *before)
    ctx.store.save_thickness(revision, thickness)
    lo, hi = mesh.bounds
    line = joined.seam_line[:: max(1, len(joined.seam_line) // 500)]
    ctx.store.save_merged(
        MergedModel(
            revision=revision,
            body_revision=body_scan.revision,
            face_revision=face_scan.revision,
            settings=req.settings,
            fit_mm=fit.error,
            fit_most_mm=fit.error_most,
            face_scale=fit.scale,
            seam_step_mm=joined.seam.mismatch,
            seam=[_point(p) for p in line],
            head=_point(head),
            triangles=len(mesh.faces),
            size=_point(hi - lo),
            holes_filled=joined.repaired.holes_filled,
            crossings_fixed=joined.repaired.crossings_fixed,
        )
    )


def _point(v: NDArray[np.float64]) -> tuple[float, float, float]:
    x, y, z = (float(c) for c in v)
    return x, y, z


def export_model(req: ExportRequest, ctx: Context) -> None:
    from ..geometry.export import ExportError, check_closed, placed, prepare_export, write_checked
    from ..geometry.orient import MM_PER
    from ..geometry.prepare import focused_proxy
    from ..geometry.texture import MOST_TRIANGLES, write_glb, write_obj

    merged, settings = ctx.store.merged(), req.settings
    if merged is None:
        raise UserError("Merge the scans first.")
    if settings.textured and (settings.triangles or merged.triangles) > MOST_TRIANGLES:
        raise UserError("With colours, a model can have at most 500,000 triangles.")
    target = Path(req.path)
    folder = ctx.store.draft  # the job manager removes it if this doesn't finish
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    draft = folder / target.name
    ctx.progress(0.01, "Loading the model")
    model, model_revision = ctx.store.current()
    mesh = ctx.store.load_mesh(model, "clean")
    painter = (
        _painter(ctx, mesh, _texture_photos(ctx, model_revision), 0.02, 0.2) if settings.textured else None
    )
    start = 0.2 if painter else 0.05
    rebuilt = ctx.store.rebuilt()
    tall = (rebuilt or merged).size[1]
    scale = settings.height_mm / tall if settings.height_mm else 1.0
    head = np.array(merged.head)
    reach = 1.6 * float(np.median(np.linalg.norm(np.array(merged.seam) - head, axis=1)))
    others: list[Path] = []
    try:
        done = prepare_export(
            mesh,
            settings.triangles,
            settings.face_detail,
            head,
            np.array(merged.seam),
            lambda p, m: ctx.progress(
                start + (0.4 if painter else 0.6 - start) * p * (0.5 if painter else 1), m
            ),
        )
        # GLB prescribes metres and Y up, so there is nothing to choose.
        glb = settings.format == "glb"
        unit = scale / MM_PER["m" if glb else settings.unit]
        final = placed(done.mesh, unit, settings.up == "z" and not glb)
        flat = picture = None
        if painter:
            flat, picture = _texture(ctx, done.mesh, painter, head, reach, settings.texture_px)
        ctx.progress(0.85, "Writing the file")
        written = len(final.faces)
        if settings.format == "stl":
            written = write_checked(
                draft, final, settings.encoding, lambda p, m: ctx.progress(0.6 + 0.3 * p, m)
            )
        else:
            check_closed(final)
            if glb:
                write_glb(draft, final, flat, picture)
            elif picture is None:
                write_obj(draft, final, None, None, lambda p: ctx.progress(0.6 + 0.3 * p, "Writing the file"))
            else:
                others = _with_picture(ctx, folder, target, picture)
                write_obj(draft, final, others[0].name, flat)
        ctx.progress(0.9, "Preparing the 3D view")
        revision = new_id()
        shod = rebuilt is not None and rebuilt.settings.shoes != "scan"
        vertices, faces = focused_proxy(done.mesh, head, reach, FEET_MM if shod else 0)
        ctx.store.save_view("export", revision, vertices, faces)
        if painter:
            ctx.store.save_colours("export", revision, _view_colours(painter, vertices, faces)[0])
        ctx.progress(0.97, "Saving")
        size = sum(f.stat().st_size for f in folder.iterdir())
        for file in others:
            _deliver(folder / file.name, file)
        _deliver(draft, target)  # last, so that nothing it refers to is ever missing
    except ExportError as e:
        raise UserError(str(e)) from e
    except OSError as e:
        raise UserError(f"The file could not be saved: {e.strerror or e}.") from e
    lo, hi = done.mesh.bounds
    ctx.store.save_exported(
        ExportedModel(
            revision=revision,
            merged_revision=model_revision,
            settings=settings,
            path=str(target),
            others=[str(f) for f in others],
            file_bytes=size,
            triangles=written,
            size_mm=_point((hi - lo) * scale),
            scale=scale,
            deviation_mm=done.deviation * scale,
        )
    )


def _with_picture(ctx: Context, folder: Path, target: Path, picture: bytes) -> list[Path]:
    """Writes the two files an OBJ refers to. The user only chose the name of the OBJ, so files that this
    app didn't write are never replaced. Spaces and accents in these names confuse some programs."""
    from ..geometry.texture import write_mtl

    before = ctx.store.exported()
    ours = {Path(p) for p in before.others} if before and Path(before.path) == target else set()
    plain = unicodedata.normalize("NFKD", target.stem.replace("ł", "l").replace("Ł", "L"))
    stem = re.sub(r"[^A-Za-z0-9.-]+", "_", plain.encode("ascii", "ignore").decode()) or "model"
    for number in range(1, 1000):
        name = stem if number == 1 else f"{stem}-{number}"
        files = [target.with_name(f"{name}.mtl"), target.with_name(f"{name}-texture.jpg")]
        if all(f in ours or not f.exists() for f in files):
            break
    write_mtl(folder / files[0].name, files[1].name)
    (folder / files[1].name).write_bytes(picture)
    return files


def _texture(
    ctx: Context, mesh: Mesh, painter: Painter, head: NDArray[np.float64], reach: float, size: int
) -> tuple[Unwrapped, bytes]:
    from ..geometry.texture import bake, jpeg, unwrap

    near = np.linalg.norm(mesh.triangles.mean(axis=1) - head, axis=1) < reach
    flat = unwrap(
        mesh,
        size,
        near,
        float(np.clip(painter.sharpest, 2, 4)),
        lambda p: ctx.progress(0.4 + 0.25 * p, "Laying the surface out flat"),
    )
    image = bake(
        mesh,
        flat,
        size,
        lambda points, normals: painter.paint(points, normals)[0],
        lambda p: ctx.progress(0.65 + 0.2 * p, "Painting the image"),
    )
    return flat, jpeg(image)


def _texture_photos(ctx: Context, revision: str) -> list[Photo]:
    """The photos of the texture the user has seen, or an error if it no longer applies."""
    texture = ctx.store.texture()
    photos = {p.id: p for p in ctx.store.photos() if _up_to_date(p, revision)}
    if texture is None or texture.model_revision != revision or not photos.keys() >= set(texture.photos):
        raise UserError("The colours don't belong to the current model. Create them again first.")
    return [photos[i] for i in texture.photos]


def _shots(
    ctx: Context, mesh: Mesh, rays: Renderer, photos: list[Photo], step: Callable[[float, str], None]
) -> tuple[list[Shot], NDArray[np.float64], NDArray[np.float64]]:
    """The photos with what each pixel shows and their cameras, and what the head and body turn about."""
    from ..geometry.align import find_landmarks
    from ..vision.match import neck_of
    from ..vision.paint import Shot, classes, to_light
    from ..vision.photos import load_photo

    merged = ctx.store.merged()
    assert merged is not None
    head = np.array(merged.head)
    points = ctx.store.frame(merged.revision)
    if points is None:
        marks = find_landmarks(mesh, rays)
        if marks is None:
            raise UserError("No face was found on the merged model, so photos can't be matched.")
        points = marks.points
    neck = neck_of(mesh.vertices, head, float(np.linalg.norm(points[10] - points[152])))
    shots = []
    for i, photo in enumerate(photos):
        step(i / len(photos), "Reading colours from the photos")
        match = photo.match
        assert match is not None
        rgb, _ = load_photo(ctx.store.photo_original(photo.id))
        body = _pose(match.body, neck, photo) if match.body else None
        shots.append(Shot(to_light(rgb), classes(rgb), _pose(match.head, head, photo), body))
    return shots, head, neck


def _painter(ctx: Context, mesh: Mesh, photos: list[Photo], start: float, end: float) -> Painter:
    from ..vision.detect import BACKGROUND
    from ..vision.paint import Arm, Painted, Painter, PaintError, take_hands_out
    from ..vision.render import Renderer

    rays = Renderer(mesh)
    shots, head, neck = _shots(
        ctx, mesh, rays, photos, lambda p, m: ctx.progress(start + 0.4 * (end - start) * p, m)
    )
    arms = []
    painted, shoes, hands = None, ctx.store.shoes(), ctx.store.hands()
    if shoes:
        # The new shoes bring their own colours. Feet stand differently in each photo, so what shows shoes
        # there would end up on the trousers.
        painted = Painted(*(np.asarray(shoes[k], float) for k in ("points", "normals", "light", "sure")))
        for photo, shot in zip(photos, shots, strict=True):
            if photo.id in shoes:
                shown = np.unpackbits(shoes[photo.id].astype(np.uint8), count=shot.labels.size)
                shot.labels[shown.reshape(shot.labels.shape) > 0] = BACKGROUND
    if hands:
        # Arms hang differently too. The new hands take the colour of the skin, and what shows hands in the
        # photos is left out.
        skin = take_hands_out(shots, np.asarray(hands["middles"], float))
        if skin is not None:
            points = np.asarray(hands["points"], float)
            mine = Painted(
                points,
                np.asarray(hands["normals"], float),
                np.clip(skin * np.asarray(hands["tint"], float), 0, 1),
                np.where(np.asarray(hands["skin"]) > 0, 0.5, -1.0),
            )
            painted = painted.plus(mine) if painted else mine
        for k in range(len(hands["middles"])):
            own = np.asarray(hands["arm_of"]) == k
            arms.append(Arm(*(np.asarray(hands[n], float)[own] for n in ("arm", "arm_normals", "arm_high"))))
    try:
        return Painter(
            mesh,
            rays,
            shots,
            head,
            neck,
            lambda p, m: ctx.progress(start + (end - start) * (0.4 + 0.6 * p), m),
            painted,
            arms,
        )
    except PaintError as e:
        raise UserError(str(e)) from e


def _view_colours(
    painter: Painter, vertices: NDArray[np.float32], faces: NDArray[np.uint32]
) -> tuple[NDArray[np.uint8], float]:
    """Colours for a screen copy, and the share of its surface that no photo shows."""
    from ..geometry.align import vertex_normals
    from ..geometry.mesh import Mesh

    view = Mesh(vertices.astype(np.float64), faces.astype(np.int32))
    colours, known = painter.paint(view.vertices, vertex_normals(view))
    area = np.linalg.norm(view.face_cross(), axis=1)
    filled = float(((known[view.faces].mean(axis=1) < 0.1) * area).sum() / area.sum())
    return np.column_stack([colours, np.rint(255 * known).astype(np.uint8)]), filled


def paint(req: PaintRequest, ctx: Context) -> None:
    """Gives the model the colours of the photos."""
    if ctx.store.merged() is None:
        raise UserError("Merge the scans first.")
    model, revision = ctx.store.current()
    matched = [p for p in ctx.store.photos() if p.match and _up_to_date(p, revision)]
    if req.photos is None:
        photos = [p for p in matched if p.match and p.match.sure]
    else:
        photos = [p for p in matched if p.id in req.photos]
    if not photos:
        raise UserError("Match the photos with the model first. At least one has to match well.")
    ctx.progress(0.02, "Loading the model")
    painter = _painter(ctx, ctx.store.load_mesh(model, "clean"), photos, 0.1, 0.9)
    ctx.progress(0.9, "Preparing the 3D view")
    colours, filled = _view_colours(painter, *ctx.store.load_view(model))
    ctx.progress(0.97, "Saving")
    new = new_id()
    ctx.store.save_colours("texture", new, colours)
    ctx.store.save_texture(
        Texture(revision=new, model_revision=revision, photos=[p.id for p in photos], filled=filled)
    )


def _deliver(draft: Path, target: Path) -> None:
    """Move the finished file into place, so that nobody ever finds half of one under the final name."""
    try:
        os.replace(draft, target)
    except OSError as e:
        if e.errno != errno.EXDEV and getattr(e, "winerror", None) != 17:
            raise
        shutil.copyfile(draft, beside(target))  # another drive: copy next to the target first
        os.replace(beside(target), target)


def _side(
    rgb: NDArray[np.uint8], focal: float | None, of: Subject
) -> Literal["left", "right", "both"] | None:
    """Which hands or shoes a close-up shows. None if it shows none that can be used."""
    from ..geometry.shoe import ordinary
    from ..vision.close_ups import ShoePhoto, focal_px, hands_in, shoe_in, side_of, smaller

    if of == "hands":
        sides = {h.left for h in hands_in(rgb)}
        return None if not sides else "both" if len(sides) > 1 else "left" if True in sides else "right"
    small = smaller(rgb)
    found = shoe_in(
        ShoePhoto(small, focal_px(small.shape[1], small.shape[0], focal), None, 0), ordinary(265, 98)
    )
    return side_of(found) if found else None


def import_photos(req: ImportPhotosRequest, ctx: Context) -> None:
    from PIL import Image

    from ..vision.photos import PhotoError, load_photo, look_at

    ctx.store.photo_dir.mkdir(exist_ok=True)
    have = {p.id: p for p in ctx.store.photos()}
    added = 0
    for i, path in enumerate(req.paths):
        name = Path(path).name
        ctx.progress(i / len(req.paths), f"Looking at photo {i + 1} of {len(req.paths)}")
        try:
            # The content names the photo, so adding one twice changes nothing. One of the whole person
            # can serve as one of the shoes too, without being lost where it was.
            content = Path(path).read_bytes() + (b"" if req.of == "person" else req.of.encode())
            photo_id = hashlib.sha256(content).hexdigest()[:16]
            if photo_id in have:
                ctx.notes.append(f"{name}: already in the project")
                continue
            rgb, focal = load_photo(path)
        except PhotoError as e:
            ctx.notes.append(f"{name}: {e}")
            continue
        except OSError:
            ctx.notes.append(f"{name}: the file could not be opened")
            continue
        if req.of == "person":
            seen = look_at(rgb)
            tags, sure, face_px = PhotoTags(angle=seen.angle, framing=seen.framing), seen.sure, seen.face_px
        else:
            side = _side(rgb, focal, req.of)
            if side is None:
                ctx.notes.append(
                    f"{name}: no hand can be made out"
                    if req.of == "hands"
                    else f"{name}: no shoe stands out clearly from the ground"
                )
                continue
            tags, sure, face_px = PhotoTags(angle="front", framing="close_up", side=side), True, 0
        shutil.copyfile(path, ctx.store.photo_dir / f"{photo_id}{Path(path).suffix.lower()}")
        for size, longest in (("view", 2048), ("thumb", 480)):
            small = Image.fromarray(rgb)
            small.thumbnail((longest, longest))
            small.save(ctx.store.photo_dir / f"{photo_id}-{size}.jpg", quality=90)
        have[photo_id] = Photo(
            id=photo_id,
            source_name=name,
            width=rgb.shape[1],
            height=rgb.shape[0],
            tags=tags,
            confirmed=sure,
            face_px=face_px,
            focal_35mm=focal,
            of=req.of,
        )
        ctx.store.save_photo(have[photo_id])
        added += 1
    if added == 0:
        raise UserError("\n".join(["No photo was added.", *ctx.notes]))


def match_photos(req: MatchPhotosRequest, ctx: Context) -> None:
    from ..geometry.align import find_landmarks
    from ..vision.match import MatchError, Model, draw_outlines, match_photo, neck_of
    from ..vision.photos import load_photo
    from ..vision.render import Renderer

    merged = ctx.store.merged()
    if merged is None:
        raise UserError("Merge the scans first.")
    current, revision = ctx.store.current()
    photos = [p for p in ctx.store.photos() if p.of == "person"]
    if req.photo is not None:
        photos = [p for p in photos if p.id == req.photo]
        if not photos:
            raise UserError("This photo is no longer in the project.")
    else:
        photos = [p for p in photos if not _up_to_date(p, revision)]
    if not photos:
        return
    ctx.progress(0.02, "Loading the model")
    mesh = ctx.store.load_mesh(current, "clean")
    rays = Renderer(mesh)
    ctx.progress(0.1, "Finding the face on the model")
    marks = find_landmarks(mesh, rays)
    if marks is None:
        raise UserError("No face was found on the merged model, so photos can't be matched.")
    head = np.array(merged.head)
    face_height = float(np.linalg.norm(marks.points[10] - marks.points[152]))
    model = Model(rays, marks.points, head, neck_of(mesh.vertices, head, face_height))
    matched = 0
    for i, photo in enumerate(photos):
        ctx.progress(0.15 + 0.8 * i / len(photos), f"Matching photo {i + 1} of {len(photos)}")
        rgb, _ = load_photo(ctx.store.photo_original(photo.id))
        old = photo.match
        lens = req.lens_35mm if req.photo else old.lens_35mm if old else None
        # Pins sit on the surface of one model, so they don't outlive it.
        pins = req.pins if req.photo else []
        spots = (np.array([p.model for p in pins]), np.array([p.photo for p in pins])) if pins else None
        try:
            fit = match_photo(model, rgb, photo.tags.angle, lens or photo.focal_35mm, spots)
        except MatchError as e:
            ctx.notes.append(f"{photo.source_name}: {e}")
            continue
        draw_outlines(model, fit, ctx.store.photo_dir / f"{photo.id}-head.png", 0)
        if fit.body:
            draw_outlines(model, fit, ctx.store.photo_dir / f"{photo.id}-body.png", 1)
        ctx.store.save_match(
            photo.id,
            PhotoMatch(
                merged_revision=revision,
                angle=photo.tags.angle,
                lens_35mm=lens,
                pins=pins,
                head=_camera(fit.head.pose),
                body=_camera(fit.body) if fit.body else None,
                head_box=fit.evidence.head.crop,
                landmark_mm=fit.head.landmark_mm,
                outline_mm=fit.head.outline_mm,
                sure=fit.sure,
                px_per_mm=fit.head.pose.scale,
                differences=fit.differences,
            ),
        )
        matched += 1
    if matched == 0:
        raise UserError("\n".join(["No photo could be matched.", *ctx.notes]))


def _up_to_date(photo: Photo, revision: str) -> bool:
    m = photo.match
    return m is not None and m.merged_revision == revision and m.angle == photo.tags.angle


def _camera(pose: Pose) -> PhotoCamera:
    c = pose.camera()
    assert c.focal_px is not None
    return PhotoCamera(eye=_point(c.eye), target=_point(c.target), up=c.up, focal_px=c.focal_px)


def _pose(c: PhotoCamera, pivot: NDArray[np.float64], photo: Photo) -> Pose:
    from ..vision.camera import pose_of
    from ..vision.render import Camera

    camera = Camera(
        np.array(c.eye), np.array(c.target), photo.width, photo.height, focal_px=c.focal_px, up=c.up
    )
    return pose_of(camera, pivot)


def _head(ctx: Context) -> Head:
    """The model without corrections, as the starting point of all of them."""
    from ..ai.refine import Head
    from ..geometry.align import find_landmarks
    from ..geometry.deform import Frame, head_part
    from ..geometry.repair import crossing_faces
    from ..vision.match import Model, neck_of
    from ..vision.render import Renderer

    merged = ctx.store.merged()
    if merged is None:
        raise UserError("Merge the scans first.")
    mesh = ctx.store.load_mesh(ctx.store.base()[0], "clean")
    centre = np.array(merged.head)
    rays = Renderer(mesh)
    points = ctx.store.frame(merged.revision)
    if points is None:
        marks = find_landmarks(mesh, rays)
        if marks is None:
            raise UserError("No face was found on the merged model, so it can't be corrected.")
        points = marks.points
        ctx.store.save_frame(merged.revision, points)
    height = float(np.linalg.norm(points[10] - points[152]))
    part, used = head_part(mesh, centre)

    def crosses(changed: Mesh) -> bool:
        return bool(crossing_faces(type(part)(changed.vertices[used], part.faces)).any())

    model = Model(rays, points, centre, neck_of(mesh.vertices, centre, height))
    frame = Frame(points, centre, np.array(merged.seam), mesh)
    return Head(mesh, model, frame, crosses, _touches(ctx))


def _seen(ctx: Context, photos: list[Photo], head: Head) -> list[Seen]:
    """Looks at matched photos again, with the cameras found before."""
    from ..ai.refine import Seen
    from ..vision.camera import Fit
    from ..vision.match import PhotoFit, read_photo
    from ..vision.photos import load_photo

    out = []
    for photo in photos:
        match = photo.match
        assert match is not None
        rgb, _ = load_photo(ctx.store.photo_original(photo.id))
        evidence = read_photo(rgb, np.array([p.photo for p in match.pins]) if match.pins else None)
        fit = Fit(_pose(match.head, head.model.head, photo), match.landmark_mm, match.outline_mm, 1.0, 0.0)
        body = _pose(match.body, head.model.neck, photo) if match.body else None
        out.append(
            Seen(photo, rgb, PhotoFit(fit, body, evidence, match.differences, match.sure), match.differences)
        )
    return out


def _save_refined(
    ctx: Context,
    head: Head,
    mesh: Mesh,
    seen: list[Seen],
    passes: list[RefinePass],
    stopped: str,
    dollars: float,
) -> None:
    """Saves the corrected model with its screen copy, and brings the photos' measurements up to date."""
    from scipy.spatial import cKDTree

    from ..ai.refine import state_of
    from ..geometry.export import wall_thickness

    merged = ctx.store.merged()
    assert merged is not None
    applied = any(f.on for p in passes for f in p.fixes) or any(t.on for t in head.touches)
    revision = new_id() if applied else None
    state = state_of(head, mesh, seen)
    if revision:
        base, base_revision = ctx.store.base()
        vertices, faces = ctx.store.load_view(base)
        move = mesh.vertices - head.mesh.vertices
        moved = np.flatnonzero(move.any(axis=1))
        thickness = np.fromfile(ctx.store.path / base / f"thickness-{base_revision}.bin", "<f4")
        shown = vertices.copy()
        if len(moved):
            lo, hi = head.mesh.vertices[moved].min(axis=0) - 5, head.mesh.vertices[moved].max(axis=0) + 5
            near = np.flatnonzero(((vertices > lo) & (vertices < hi)).all(axis=1))
            around = np.flatnonzero(((head.mesh.vertices > lo) & (head.mesh.vertices < hi)).all(axis=1))
            gap, which = cKDTree(head.mesh.vertices[around]).query(vertices[near], k=4, workers=-1)
            share = 1 / np.maximum(gap, 1e-3)
            share /= share.sum(axis=1, keepdims=True)
            shown[near] += np.einsum("ij,ijk->ik", share, move[around][which])
            if len(thickness) == len(shown):
                thickness[near] = wall_thickness(mesh, state.model.rays, shown[near])
        ctx.store.save_mesh("refined", "clean", revision, mesh)
        ctx.store.save_view("refined", revision, shown, faces)
        ctx.store.save_thickness(revision, thickness, "refined")
    rebuilt = ctx.store.rebuilt()
    ctx.store.save_refined(
        Refinement(
            merged_revision=merged.revision,
            base_revision=rebuilt.revision if rebuilt else None,
            revision=revision,
            passes=passes,
            stopped=stopped,
            dollars=dollars,
            touches=head.touches,
        )
    )
    _update_matches(ctx, state, seen, revision or ctx.store.base()[1])


def _update_matches(ctx: Context, state: State, seen: list[Seen], revision: str) -> None:
    """The cameras stay where they are. What the photos say about the model is measured again."""
    from ..vision.match import draw_outlines

    for s, found in zip(seen, state.found, strict=True):
        assert s.photo.match is not None
        draw_outlines(state.model, s.fit, ctx.store.photo_dir / f"{s.photo.id}-head.png", 0)
        update = {"merged_revision": revision, "differences": found}
        ctx.store.save_match(s.photo.id, s.photo.match.model_copy(update=update))


def _money(dollars: float) -> str:
    return f"${dollars:.2f}" if dollars >= 0.01 else "less than $0.01"


def _anywhere(head: Head) -> Callable[[Mesh], bool]:
    """Checks whatever has moved, as a marked place doesn't have to be on the head."""
    from ..geometry.repair import crosses_after

    return lambda changed: crosses_after(changed, (changed.vertices != head.mesh.vertices).any(axis=1))


def _mark(head: Head, state: State, seen: list[Seen], req: RefineRequest) -> tuple[Marked, list[Seen]]:
    """The place the user marked, and the photos that show it."""
    from ..ai.marked import Marked, on_original, showing
    from ..geometry.deform import DeformError

    assert req.area is not None
    try:
        area, inside = on_original(head.frame, state.mesh, req.area)
    except DeformError:
        raise UserError("The pencil didn't mark anything on the model.") from None
    found = showing(state.mesh, state.model.rays, seen, head.model.head, inside)
    if not found:
        raise UserError(
            "No matched photo shows the marked place. It can still be evened out on this computer."
        )
    return Marked(area, inside, [view for _, view in found], " ".join(req.wish.split())), [
        s for s, _ in found
    ]


def refine(req: RefineRequest, ctx: Context) -> None:
    from ..ai.claude import AiError, Claude
    from ..ai.refine import cost, cost_marked, one_pass, shaped, state_of, taking_part, usable

    if ctx.secret is None:
        raise UserError("Add your Anthropic API key in the settings first.")
    ctx.progress(0.01, "Loading the model")
    head = _head(ctx)
    revision = ctx.store.current()[1]
    everything = [p for p in ctx.store.photos() if p.match and _up_to_date(p, revision)]
    using = usable(everything, revision) if req.area else taking_part(everything, revision)
    if not using:
        raise UserError("Match the photos with the model first. At least one has to match well.")
    old = ctx.store.refined()
    passes = list(old.passes) if old else []
    paid = old.dollars if old else 0.0
    seen = _seen(ctx, everything, head)
    part = [next(s for s in seen if s.photo.id == p.id) for p in using]
    ctx.progress(0.06, "Measuring the model against the photos")
    marked = None
    state = state_of(head, shaped(head, [f for p in passes for f in p.fixes]), [] if req.area else part)
    if req.area:
        head.crosses = _anywhere(head)
        marked, part = _mark(head, state, part, req)
        state = state_of(head, state.mesh, part)
    # What the user has agreed to, unless what is planned costs even less.
    most = (
        cost_marked(len(part), req.model, req.fallback)
        if marked
        else cost(using, req.model, req.passes, req.fallback)
    )[1]
    limit = min(req.most_dollars, most)
    claude = Claude(ctx.secret, req.model, req.fallback, limit)
    stopped, problem = "All passes are done.", None
    for i in range(req.passes):
        start, share = 0.1 + 0.88 * i / req.passes, 0.88 / req.passes

        def step(p: float, text: str, i: int = i, start: float = start, share: float = share) -> None:
            ctx.progress(start + share * p, f"Pass {i + 1} of {req.passes}: {text}")

        try:
            # Which version is shown first is a matter of chance, so that Claude can't have a habit.
            flip = bool(int(new_id(), 16) % 2)
            done, state, problem = one_pass(
                head, part, state, passes, claude, new_id, flip, step, req.language, marked
            )
        except AiError as e:
            problem = str(e)
            if i == 0:
                paid_now = claude.spent.dollars
                raise UserError(f"{problem} This cost {_money(paid_now)}." if paid_now else problem) from None
            break
        passes.append(done)
        kept = any(f.on for f in done.fixes)
        if problem is None and not done.fixes:
            stopped = "Claude found nothing more to correct."
        elif problem is None and not kept:
            stopped = "The last pass brought no improvement, so it was undone."
        last = problem is not None or not kept or i == req.passes - 1
        step(0.92, "Saving")
        # After every pass, so that cancelling the next one loses nothing that was paid for.
        _save_refined(
            ctx, head, state.mesh, seen, passes, stopped if last else "", paid + claude.spent.dollars
        )
        if last:
            break
    if problem:
        ctx.notes.append(f"Stopped early. {problem}")


def even(req: EvenRequest, ctx: Context) -> None:
    """Evens out a place that the user marked. Nothing is sent anywhere."""
    from ..ai.marked import area_of, on_original
    from ..ai.refine import shaped
    from ..geometry.deform import MOST_BY_HAND_MM, DeformError, Edit, apply

    ctx.progress(0.05, "Loading the model")
    head = _head(ctx)
    refined = ctx.store.refined()
    passes = list(refined.passes) if refined else []
    earlier = [f for p in passes for f in p.fixes]
    now = shaped(head, earlier)
    ctx.progress(0.25, "Changing the shape")
    try:
        area, _ = on_original(head.frame, now, req.area)
        edit = Edit("area", "even", mm=MOST_BY_HAND_MM, area=area_of(area))
        # As if the earlier corrections were all there is, which is how it will be repeated.
        untouched = apply(head.frame, _edits(earlier), head.mesh.vertices, head.mesh.faces)
        flat = apply(head.frame, [*_edits(earlier), edit], head.mesh.vertices, head.mesh.faces)
    except DeformError as e:
        large = "too large" in str(e)
        raise UserError(
            "The marked place is too large. Mark a smaller one."
            if large
            else "The pencil didn't mark anything on the model."
        ) from None
    mm = round(float(np.linalg.norm(flat - untouched, axis=1).max()), 2)
    if mm < 0.1:
        raise UserError("This place is already even.")
    fix = Fix(
        id=new_id(),
        region="area",
        change="even",
        side="both",
        reach="normal",
        photo=None,
        confidence="high",
        reason="",
        asked_mm=mm,
        mm=mm,
        on=True,
        outcome="kept",
        measured=False,
        area=area,
    )
    ctx.progress(0.45, "Checking the surface")
    crosses = _anywhere(head)
    for share in (1.0, 0.7, 0.4):
        fix.mm = round(share * mm, 2)
        mesh = shaped(head, [*earlier, fix])
        if not crosses(mesh):
            break
    else:
        raise UserError("This place can't be evened out without damaging the surface.")
    ctx.progress(0.6, "Measuring the model against the photos")
    revision = ctx.store.current()[1]
    matched = [p for p in ctx.store.photos() if p.match and _up_to_date(p, revision)]
    seen = _seen(ctx, matched, head)
    passes.append(
        RefinePass(
            number=len(passes) + 1,
            model="",
            scores=[],
            fixes=[fix],
            error_before=0.0,
            error_after=None,
            verdict=None,
            verdict_reason="",
            dollars=0.0,
            marked=True,
        )
    )
    ctx.progress(0.8, "Saving")
    paid = refined.dollars if refined else 0.0
    _save_refined(ctx, head, mesh, seen, passes, refined.stopped if refined else "", paid)


def _edits(fixes: list[Fix]) -> list[Edit]:
    from ..ai.refine import edit_of

    return [edit_of(f) for f in fixes if f.on]


def adjust(req: AdjustRequest, ctx: Context) -> None:
    """Applies what the user chose: which corrections, how strongly, and what they did by hand."""
    from ..ai.refine import edit_of, furthest, shaped, stroke_of
    from ..geometry.deform import (
        MOST_BY_HAND_MM,
        SURFACE,
        DeformError,
        field_of,
        most_of,
        stroke_field,
    )
    from ..geometry.repair import crosses_after

    ctx.progress(0.05, "Loading the model")
    head = _head(ctx)
    refined = ctx.store.refined()
    passes = [p.model_copy(deep=True) for p in refined.passes] if refined else []
    touches = [t.model_copy() for t in (req.touches if req.touches is not None else _touches(ctx))]
    if len({t.id for t in touches}) != len(touches):
        raise UserError("Two of the changes made by hand have the same number.")
    fixes = {f.id: f for p in passes for f in p.fixes}
    if not req.fixes.keys() <= fixes.keys():
        raise UserError("This correction no longer exists.")
    for key, wanted in req.fixes.items():
        f = fixes[key]
        f.on, f.user_mm = wanted.on, wanted.mm
        try:
            if f.on and edit_of(f).mm == 0:
                raise DeformError
            if f.user_mm is not None:
                # Beyond this the surface could fold, so the limit is what gets saved and shown.
                edit = edit_of(f)
                most = most_of(edit)
                if f.change not in SURFACE:
                    most = min(most, field_of(head.frame, edit).most)
                f.user_mm = round(min(f.user_mm, most), 2)
        except DeformError:
            if f.on:
                raise UserError("This correction can't be applied.") from None
    known = {t.id: t for t in _touches(ctx)}
    for t in touches:
        if t.tool != "smooth" and t.id not in known:
            t.amount = round(min(t.amount, stroke_field(stroke_of(t)).most), 3)
    ctx.progress(0.25, "Changing the shape")
    head.touches = touches
    mesh = shaped(head, list(fixes.values()))
    if furthest(head, mesh) > MOST_BY_HAND_MM:
        raise UserError(f"Together the changes would move the surface by more than {MOST_BY_HAND_MM:.0f} mm.")
    ctx.progress(0.4, "Checking the surface")
    if crosses_after(mesh, (mesh.vertices != head.mesh.vertices).any(axis=1)):
        raise UserError(
            "This would make the surface run through itself. Undo the last change or make it weaker."
        )
    ctx.progress(0.6, "Measuring the model against the photos")
    revision = ctx.store.current()[1]
    matched = [p for p in ctx.store.photos() if p.match and _up_to_date(p, revision)]
    seen = _seen(ctx, matched, head)
    ctx.progress(0.8, "Saving")
    _save_refined(
        ctx, head, mesh, seen, passes, refined.stopped if refined else "", refined.dollars if refined else 0.0
    )


def _shoes_closer(ctx: Context, photos: list[Photo], shoe: Shoe) -> list[Glimpse]:
    """The shoes in the photos that show nothing else. Says which can't be used."""
    from ..vision.close_ups import ShoePhoto, focal_px, shoe_in, smaller
    from ..vision.photos import load_photo

    out = []
    for i, photo in enumerate(photos):
        ctx.progress(0.15 + 0.03 * i / len(photos), "Finding the shoes in the photos")
        rgb = smaller(load_photo(ctx.store.photo_original(photo.id))[0])
        focal = focal_px(rgb.shape[1], rgb.shape[0], photo.focal_35mm)
        found = shoe_in(ShoePhoto(rgb, focal, photo.tags.side, i), shoe)
        if found:
            out.append(found)
        else:
            ctx.notes.append(f"{photo.source_name}: the shoes here don't match those of the scan")
    return out


def _hands_closer(ctx: Context, photos: list[Photo]) -> list[HandPhoto]:
    from ..vision.close_ups import hands_in
    from ..vision.photos import load_photo

    return [h for p in photos for h in hands_in(load_photo(ctx.store.photo_original(p.id))[0], p.tags.side)]


def _hands(
    ctx: Context, mesh: Mesh, rays: Renderer, others: bool, close_ups: list[HandPhoto], here: bool
) -> list[Hand]:
    """The hands that can be made anew. Says which can't. `here` if they are made on this computer."""
    from ..geometry.hand import fit
    from ..vision.close_ups import nail_colour, thickness
    from ..vision.hands import find_hands

    ctx.progress(0.25, "Finding the hands")
    found = find_hands(mesh, rays, lambda p: ctx.progress(0.25 + 0.06 * p, "Finding the hands"))
    if not found and not others:
        raise UserError("No hand can be made out in the scan, so the hands can't be made anew.")
    sides = {h.left for h in found}
    if not sides:
        ctx.notes.append("No hand can be made out in the scan, so the hands stay as scanned.")
    elif True not in sides:
        ctx.notes.append("The left hand can't be made out in the scan, so it stays as scanned.")
    elif False not in sides:
        ctx.notes.append("The right hand can't be made out in the scan, so it stays as scanned.")
    thick, nail = thickness(close_ups), nail_colour(close_ups)  # alike on both hands
    if close_ups and here and not thick:
        ctx.notes.append(
            "No photo shows an open hand with the fingers apart, so the hands were made from the scan alone."
        )
    return [fit(h.left, h.joints, rays, thick, nail) for h in found]


def _save_skin(ctx: Context, revision: str, mesh: Mesh, hands: list[Hand], skins: list[Mesh]) -> None:
    from scipy.spatial import cKDTree

    from ..geometry.align import vertex_normals
    from ..geometry.hand import bare_skin, forearm, tint
    from ..vision.render import Renderer

    ids = [bare_skin(mesh, h, m) for h, m in zip(hands, skins, strict=True)]
    tones = [tint(mesh.vertices[i], h) for i, h in zip(ids, hands, strict=True)]
    skin = np.zeros(len(mesh.vertices), bool)
    skin[np.concatenate(ids)] = True
    # What lies next to a hand is kept too, so that the colour ends where the hand does.
    gap, _ = cKDTree(mesh.vertices[skin]).query(mesh.vertices, distance_upper_bound=9.0, workers=-1)
    beside = np.flatnonzero(np.isfinite(gap) & ~skin)
    every = np.concatenate([*ids, beside])
    rays, normals = Renderer(mesh), vertex_normals(mesh)
    arms = [forearm(mesh, h, rays) for h in hands]
    arm = np.concatenate([i for i, _ in arms])
    arrays = {
        "points": mesh.vertices[every],
        "normals": normals[every],
        "tint": np.concatenate([*tones, np.ones((len(beside), 3))]),
        "skin": np.r_[np.ones(len(every) - len(beside)), np.zeros(len(beside))],
        "arm": mesh.vertices[arm],
        "arm_normals": normals[arm],
        "arm_high": np.concatenate([high for _, high in arms]),
        "arm_of": np.concatenate([np.full(len(i), k) for k, (i, _) in enumerate(arms)]),
        "middles": np.array([h.joints.mean(axis=0) for h in hands]),
    }
    ctx.store.save_hands(revision, {k: v.astype(np.float32) for k, v in arrays.items()})


class _Helper:
    """Gets parts from Meshy. A part that no photo shows well costs nothing and is made here instead."""

    def __init__(
        self, ctx: Context, shots: list[Shot], head: NDArray[np.float64], close_ups: list[HandPhoto]
    ) -> None:
        from ..ai.meshy import Meshy

        assert ctx.secret is not None
        self.ctx, self.shots, self.head, self.close_ups = ctx, shots, head, close_ups
        self.meshy = Meshy(ctx.secret, ctx.store.path / "meshy")

    def _make(self, pictures: list[NDArray[np.uint8]], text: str) -> Mesh:
        return self.meshy.make(pictures, lambda p: self.ctx.progress(0.31 + 0.04 * p, text))

    def shoes(self, worn: Worn) -> None:
        from ..vision.borrow import fit_shoe, shoe_pictures
        from ..vision.shoes import settled

        pictures, left = shoe_pictures(worn)
        relief = fit_shoe(self._make(pictures, "Meshy is making the shoes"), worn.skin, left)
        if relief is None:
            self.ctx.notes.append("The shoe from Meshy doesn't fit the scan, so the shoes were made here.")
            return
        worn.relief = settled(worn.skin, relief, worn.stands[0])

    def hands(self, hands: list[Hand]) -> dict[bool, Mesh]:
        from ..geometry.mesh import Mesh
        from ..vision.borrow import fit_hand, hand_picture, on_white
        from ..vision.close_ups import views_of

        pictures: dict[bool, list[NDArray[np.uint8]]] = {}
        for left in (True, False):
            views = [on_white(v.picture, v.mask) for v in views_of(self.close_ups, left)]
            pictures[left] = [v for v in views if v is not None]
        for hand in hands:
            if not pictures[hand.left] and (seen := hand_picture(self.shots, hand)) is not None:
                pictures[hand.left] = [seen]
        out = {}
        for hand in hands:
            # A hand that only the other one was photographed for is its mirror image, and costs nothing more.
            side = hand.left if pictures[hand.left] or not self.close_ups else not hand.left
            if not pictures[side]:
                self.ctx.notes.append(
                    "No photo shows the left hand well enough for Meshy, so it was made here."
                    if hand.left
                    else "No photo shows the right hand well enough for Meshy, so it was made here."
                )
                continue
            raw = self._make(pictures[side], "Meshy is making the hands")
            if side != hand.left:
                raw = Mesh(raw.vertices * [-1, 1, 1], raw.faces[:, ::-1])
            model = fit_hand(raw, hand)
            if model is None:
                self.ctx.notes.append(
                    "The left hand from Meshy doesn't fit the scan, so it was made here."
                    if hand.left
                    else "The right hand from Meshy doesn't fit the scan, so it was made here."
                )
                continue
            out[hand.left] = model
        return out

    def hair(self, mesh: Mesh, rays: Renderer) -> Renderer | None:
        from ..geometry.align import find_landmarks
        from ..vision.borrow import fit_head, head_pictures
        from ..vision.render import Renderer

        pictures = head_pictures(self.shots, self.head)
        marks = find_landmarks(mesh, rays)
        face = marks.points if marks else None
        if not pictures or face is None:
            self.ctx.notes.append("No photo shows the hair well enough for Meshy, so it was made here.")
            return None
        model = fit_head(self._make(pictures, "Meshy is making the hair"), face)
        if model is None:
            self.ctx.notes.append("The head from Meshy doesn't fit the scan, so the hair was made here.")
            return None
        return Renderer(model)


def rebuild(req: RebuildRequest, ctx: Context) -> None:
    """Makes hair, shoes and hands anew, and applies the corrections there are to the new shape."""
    from ..ai.meshy import MeshyError
    from ..ai.refine import shaped, state_of
    from ..geometry.export import wall_thickness
    from ..geometry.hand import HandError
    from ..geometry.hand import put_on as put_hands_on
    from ..geometry.prepare import focused_proxy
    from ..geometry.repair import crosses_after, repair
    from ..geometry.shoe import ShoeError, put_on
    from ..vision.hair import HairError, carve, comb
    from ..vision.paint import to_srgb
    from ..vision.render import Renderer
    from ..vision.shoes import rebuild as rebuild_shoes

    merged = ctx.store.merged()
    if merged is None:
        raise UserError("Merge the scans first.")
    wanted = req.settings
    before = ctx.store.current()[1]
    matched = [p for p in ctx.store.photos() if p.match and _up_to_date(p, before)]
    old, had = ctx.store.refined(), ctx.store.rebuilt()
    ctx.progress(0.01, "Loading the model")
    made: Rebuilt | None = None
    if wanted.sends and not (req.may_send and ctx.secret):
        raise UserError("Agree to sending the pictures to Meshy first.")
    if wanted.any:
        photos = [p for p in matched if p.match and p.match.sure]
        every = ctx.store.photos()
        of_shoes = [p for p in every if p.of == "shoes" and wanted.shoes != "scan"]
        of_hands = [p for p in every if p.of == "hands" and wanted.hands != "scan"]
        needed = wanted.needs_photos({p.of for p in (*of_shoes, *of_hands)})
        if not photos and needed:
            raise UserError("Match the photos with the model first. At least one has to match well.")
        if not needed and not of_shoes:  # for shoes they show what the close-ups don't
            photos = []
        mesh = ctx.store.load_mesh("merged", "clean")
        rays = Renderer(mesh)
        shots: list[Shot] = []
        head = neck = np.array(merged.head)
        if photos:
            shots, head, neck = _shots(ctx, mesh, rays, photos, lambda p, m: ctx.progress(0.03 + 0.12 * p, m))
        revision, seen_share = new_id(), None
        hands_seen = _hands_closer(ctx, of_hands)
        helper = _Helper(ctx, shots, head, hands_seen) if wanted.sends else None
        try:
            worn, hands, models = None, [], {}
            skins: list[Mesh] = []
            if wanted.shoes != "scan":  # first, because this is what most often can't be done
                feet = [(to_srgb(s.light), s.labels, s.body) if s.body else None for s in shots]
                worn = rebuild_shoes(
                    mesh,
                    feet,
                    lambda p, m: ctx.progress(0.15 + 0.1 * p, m),
                    lambda shoe: _shoes_closer(ctx, of_shoes, shoe),
                )
            if wanted.hands != "scan":
                hands = _hands(ctx, mesh, rays, wanted.any_but_hands, hands_seen, wanted.hands == "local")
            # Everything that can fail for free is done. Only now is Meshy asked.
            if helper and worn and wanted.shoes == "meshy":
                helper.shoes(worn)
            if helper and hands and wanted.hands == "meshy":
                models = helper.hands(hands)
            locks = None
            if helper and wanted.hair and wanted.hair_from == "meshy":
                locks = helper.hair(mesh, rays)
            if wanted.hair:
                ctx.progress(0.35, "Finding the hair")
                mesh = carve(mesh, shots, head)
                combed = comb(
                    mesh,
                    Renderer(mesh),
                    shots,
                    head,
                    neck,
                    wanted.hair,
                    lambda p, m: ctx.progress(0.35 + 0.2 * p, m),
                    locks,
                )
                mesh, seen_share = combed.mesh, combed.seen
            if worn:
                ctx.progress(0.56, "Putting the shoes on")
                mesh = put_on(mesh, worn.skin, worn.points, worn.stands)
                ctx.store.save_shoes(
                    revision, worn.colours([p.id for p in photos], [s.labels.shape for s in shots])
                )
            if hands:
                ctx.progress(0.59, "Joining the new hands with the model")
                mesh, skins = put_hands_on(mesh, hands, rays, models)
        except (HairError, ShoeError, HandError, MeshyError) as e:
            raise UserError(str(e)) from e
        done = repair(mesh, lambda p, m: ctx.progress(0.63 + 0.17 * p, m))
        if not done.printable:
            raise UserError("The new parts would leave the model damaged, so nothing was changed.")
        mesh = done.mesh
        ctx.progress(0.8, "Preparing the 3D view")
        close_up = 1.6 * float(np.median(np.linalg.norm(np.array(merged.seam) - head, axis=1)))
        if hands:
            _save_skin(ctx, revision, mesh, hands, skins)
        near = [(h.joints.mean(axis=0), 130.0 * h.size) for h in hands]
        vertices, faces = focused_proxy(mesh, head, close_up, FEET_MM if wanted.shoes != "scan" else 0, near)
        ctx.progress(0.84, "Measuring how thick it is")
        thickness = wall_thickness(mesh, Renderer(mesh), vertices)
        ctx.store.save_mesh("rebuilt", "clean", revision, mesh)
        ctx.store.save_view("rebuilt", revision, vertices, faces)
        ctx.store.save_thickness(revision, thickness, "rebuilt")
        lo, hi = mesh.bounds
        made = Rebuilt(
            merged_revision=merged.revision,
            revision=revision,
            settings=wanted,
            photos=[p.id for p in (*photos, *of_shoes, *of_hands)],
            hair_seen=seen_share,
            hands=["left" if h.left else "right" for h in hands],
            credits=helper.meshy.credits if helper else 0,
            triangles=len(mesh.faces),
            size=_point(hi - lo),
        )
        del mesh, rays
    elif had is None:
        return
    ctx.progress(0.88, "Measuring the model against the photos")
    ctx.store.save_rebuilt(made)
    start = _head(ctx)
    start.touches = [t.model_copy() for t in old.touches] if old else []
    passes = [p.model_copy(deep=True) for p in old.passes] if old else []
    looks = _seen(ctx, matched, start)
    if old is None:
        _update_matches(ctx, state_of(start, start.mesh, looks), looks, ctx.store.base()[1])
        return
    shape = shaped(start, [f for p in passes for f in p.fixes])
    if crosses_after(shape, (shape.vertices != start.mesh.vertices).any(axis=1)):
        # Rare: finer hair can be in the way of a change that was possible before.
        for t in start.touches:
            t.on = False
        ctx.notes.append("The changes made by hand don't fit the new shape, so they were switched off.")
        shape = shaped(start, [f for p in passes for f in p.fixes])
    ctx.progress(0.94, "Saving")
    _save_refined(ctx, start, shape, looks, passes, old.stopped, old.dollars)


def _touches(ctx: Context) -> list[Touch]:
    refined = ctx.store.refined()
    return refined.touches if refined else []


TASKS: dict[str, Callable[[Any, Context], None]] = {
    "import_scan": import_scan,
    "prepare_scan": prepare_scan,
    "check_scan": check_scan,
    "merge": merge_scans,
    "export": export_model,
    "rebuild": rebuild,
    "import_photos": import_photos,
    "match_photos": match_photos,
    "refine": refine,
    "even": even,
    "adjust": adjust,
    "paint": paint,
}
