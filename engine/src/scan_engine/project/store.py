"""A project is a folder. It holds copies of everything it needs, so the original files can move.

    project.json
    body/scan.json   raw-<rev>.npz   clean-<rev>.npz   view-<rev>.bin
    face/...
    merged/merged.json   clean-<rev>.npz   view-<rev>.bin   before-<rev>.bin   thickness-<rev>.bin
    rebuilt/rebuilt.json   clean-<rev>.npz   view-<rev>.bin   thickness-<rev>.bin   shoes-<rev>.npz
    refined/refined.json   frame-<merged rev>.npz   clean-<rev>.npz   view-<rev>.bin   thickness-<rev>.bin
    texture/texture.json   colours-<rev>.bin
    export/export.json   view-<rev>.bin   colours-<rev>.bin
    photos/<id>.json   <id>.<original extension>   <id>-view.jpg   <id>-thumb.jpg
           <id>-head.png   <id>-body.png   (outlines of the person and the model, drawn when matched)

Each JSON file is replaced in one step after the data it names is complete. A job that is cancelled
or crashes therefore leaves the previous state intact.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ..api.schemas import (
    ExportedModel,
    MergedModel,
    Model,
    Photo,
    PhotoMatch,
    PhotoTags,
    Project,
    Rebuilt,
    Refinement,
    Role,
    Scan,
    Texture,
)
from ..geometry.mesh import Mesh

VERSION = 1
SUFFIX = ".scanproj"
VIEW_MAGIC = b"SCNV"
_REVISION = re.compile(r"^(raw|clean|view|before|thickness|colours|shoes|hands)-([0-9a-f]+)\.(npz|bin)$")


def beside(target: Path) -> Path:
    """Where an export is copied to when its destination is on another drive than the project."""
    return target.with_name(f"{target.name}.unfinished")


class ProjectError(ValueError):
    pass


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def _replace(path: Path, text: str) -> None:
    temporary = path.with_name(f"{path.name}.{new_id()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


class Store:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    # ---- project

    @classmethod
    def create(cls, path: str | Path) -> Store:
        store = cls(path)
        if store.path.exists() and (not store.path.is_dir() or any(store.path.iterdir())):
            raise ProjectError("Something with this name already exists there.")
        try:
            store.path.mkdir(parents=True, exist_ok=True)
            _replace(store.path / "project.json", json.dumps({"version": VERSION}))
        except OSError as e:
            raise ProjectError("The project could not be created in this place.") from e
        return store

    @classmethod
    def open(cls, path: str | Path) -> Store:
        store = cls(path)
        try:
            version = json.loads((store.path / "project.json").read_text(encoding="utf-8"))["version"]
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise ProjectError("This folder is not a 3D Scan Corrector project.") from e
        if version != VERSION:
            raise ProjectError("This project was made with a different version of the app.")
        store.clear_unfinished()
        return store

    def load(self) -> Project:
        return Project(
            name=self.path.name.removesuffix(SUFFIX),
            path=str(self.path),
            body=self.scan("body"),
            face=self.scan("face"),
            merged=self.merged(),
            rebuilt=self.rebuilt(),
            refined=self.refined(),
            texture=self.texture(),
            exported=self.exported(),
            photos=self.photos(),
        )

    @property
    def draft(self) -> Path:
        """An export is written into this folder and moved to its destination once it is complete."""
        return self.path / "export" / "unfinished"

    def clear_unfinished(self, target: Path | None = None) -> None:
        """Remove what a cancelled or crashed export left behind. It can be a gigabyte."""
        names = [f.name for f in self.draft.iterdir()] if self.draft.is_dir() else []
        for file in {beside(target.with_name(name)) for name in [target.name, *names]} if target else ():
            try:
                file.unlink(missing_ok=True)
            except OSError:
                pass
        shutil.rmtree(self.draft, ignore_errors=True)
        (self.path / "export" / "unfinished.stl").unlink(missing_ok=True)  # from an older version

    # ---- scans

    def scan(self, role: Role) -> Scan | None:
        file = self.path / role / "scan.json"
        return Scan.model_validate_json(file.read_text(encoding="utf-8")) if file.exists() else None

    def merged(self) -> MergedModel | None:
        file = self.path / "merged" / "merged.json"
        return MergedModel.model_validate_json(file.read_text(encoding="utf-8")) if file.exists() else None

    def rebuilt(self) -> Rebuilt | None:
        """The current merged model with hair and shoes made from the photos."""
        file, merged = self.path / "rebuilt" / "rebuilt.json", self.merged()
        if merged is None or not file.exists():
            return None
        found = Rebuilt.model_validate_json(file.read_text(encoding="utf-8"))
        return found if found.merged_revision == merged.revision else None

    def base(self) -> tuple[Model, str]:
        """The model that corrections start from, and its revision."""
        merged, rebuilt = self.merged(), self.rebuilt()
        if merged is None:
            raise ProjectError("The scans have not been merged yet.")
        return ("rebuilt", rebuilt.revision) if rebuilt else ("merged", merged.revision)

    def refined(self) -> Refinement | None:
        """The corrections of the current merged model. They don't outlive it."""
        file, merged = self.path / "refined" / "refined.json", self.merged()
        if merged is None or not file.exists():
            return None
        found = Refinement.model_validate_json(file.read_text(encoding="utf-8"))
        if found.merged_revision != merged.revision:
            return None
        rebuilt = self.rebuilt()
        if found.base_revision != (rebuilt.revision if rebuilt else None):
            found.revision = None  # rebuilding stopped halfway, so they aren't applied to the new shape yet
        return found

    def current(self) -> tuple[Model, str]:
        """The model to go on with, corrected or not, and its revision."""
        base, refined = self.base(), self.refined()
        return ("refined", refined.revision) if refined and refined.revision else base

    def exported(self) -> ExportedModel | None:
        file = self.path / "export" / "export.json"
        return ExportedModel.model_validate_json(file.read_text(encoding="utf-8")) if file.exists() else None

    def texture(self) -> Texture | None:
        file = self.path / "texture" / "texture.json"
        return Texture.model_validate_json(file.read_text(encoding="utf-8")) if file.exists() else None

    def save_texture(self, texture: Texture) -> None:
        _replace(self.path / "texture" / "texture.json", texture.model_dump_json(indent=1))
        self._tidy("texture", "", texture.revision)

    def save_colours(self, folder: str, revision: str, colours: NDArray[np.uint8]) -> None:
        """Red, green, blue and how well the photos show it, for each vertex of a view."""
        (self.path / folder).mkdir(exist_ok=True)
        (self.path / folder / f"colours-{revision}.bin").write_bytes(colours.tobytes())

    def colours_file(self, model: Model) -> Path:
        texture, exported = self.texture(), self.exported()
        if model == "export" and exported and exported.settings.textured:
            return self.path / "export" / f"colours-{exported.revision}.bin"
        if model in ("merged", "rebuilt", "refined") and texture:
            role, revision = self.current()
            if role == model and texture.model_revision == revision:
                return self.path / "texture" / f"colours-{texture.revision}.bin"
        raise ProjectError("This model has no colours yet.")

    def save_mesh(self, role: Model, kind: str, revision: str, mesh: Mesh) -> None:
        folder = self.path / role
        folder.mkdir(exist_ok=True)
        # STL holds 32-bit numbers, so nothing is lost by storing the raw scan the same way.
        vertices = mesh.vertices.astype(np.float32) if kind == "raw" else mesh.vertices
        np.savez(folder / f"{kind}-{revision}.npz", vertices=vertices, faces=mesh.faces)

    def load_mesh(self, role: Model, kind: str) -> Mesh:
        file = self._current(role, kind, "npz")
        with np.load(file, allow_pickle=False) as data:
            return Mesh(data["vertices"], data["faces"])

    def _current(self, role: Model, kind: str, extension: str) -> Path:
        """The raw mesh keeps the revision it was imported with; the others follow the settings."""
        if role == "merged":
            merged = self.merged()
            if merged is None:
                raise ProjectError("The scans have not been merged yet.")
            return self.path / role / f"{kind}-{merged.revision}.{extension}"
        if role == "rebuilt":
            rebuilt = self.rebuilt()
            if rebuilt is None:
                raise ProjectError("Hair, shoes and hands are as scanned.")
            return self.path / role / f"{kind}-{rebuilt.revision}.{extension}"
        if role == "refined":
            refined = self.refined()
            if refined is None or refined.revision is None:
                raise ProjectError("No correction is switched on.")
            return self.path / role / f"{kind}-{refined.revision}.{extension}"
        scan = self.scan(role) if role in ("body", "face") else None
        if scan is None:
            raise ProjectError("This scan has not been imported yet.")
        revision = scan.revision.split(".")[0 if kind == "raw" else 1]
        return self.path / role / f"{kind}-{revision}.{extension}"

    def save_view(
        self,
        role: Model,
        revision: str,
        vertices: NDArray[np.float32],
        faces: NDArray[np.uint32],
    ) -> None:
        folder, kind = ("merged", "before") if role == "before" else (role, "view")
        (self.path / folder).mkdir(exist_ok=True)
        with open(self.path / folder / f"{kind}-{revision}.bin", "wb") as f:
            f.write(VIEW_MAGIC + np.array([1, len(vertices), len(faces)], "<u4").tobytes())
            f.write(vertices.astype("<f4").tobytes())
            f.write(faces.astype("<u4").tobytes())

    def view_file(self, role: Model) -> Path:
        if role == "export":
            exported = self.exported()
            if exported is None:
                raise ProjectError("Nothing has been exported yet.")
            return self.path / role / f"view-{exported.revision}.bin"
        if role == "before":
            return self._extra("merged", "before")
        return self._current(role, "view", "bin")

    def thickness_file(self) -> Path:
        return self._extra(self.current()[0], "thickness")

    def _extra(self, role: Model, kind: str) -> Path:
        file = self._current(role, kind, "bin")
        if not file.exists():  # merged by a version that didn't save this yet
            raise ProjectError("Merge the scans again to use this view.")
        return file

    def save_thickness(self, revision: str, thickness: NDArray[np.float32], role: Model = "merged") -> None:
        (self.path / role / f"thickness-{revision}.bin").write_bytes(thickness.astype("<f4").tobytes())

    def load_view(self, role: Model) -> tuple[NDArray[np.float32], NDArray[np.uint32]]:
        data = self.view_file(role).read_bytes()
        count = int(np.frombuffer(data, "<u4", 1, 8)[0])
        vertices = np.frombuffer(data, "<f4", 3 * count, 16).reshape(-1, 3)
        return vertices, np.frombuffer(data, "<u4", -1, 16 + 12 * count).reshape(-1, 3)

    def frame(self, revision: str) -> NDArray[np.float64] | None:
        """Landmarks of the merged model. Kept, so that a correction means the same for ever."""
        file = self.path / "refined" / f"frame-{revision}.npz"
        if not file.exists():
            return None
        with np.load(file, allow_pickle=False) as data:
            return np.asarray(data["landmarks"])

    def save_frame(self, revision: str, landmarks: NDArray[np.float64]) -> None:
        (self.path / "refined").mkdir(exist_ok=True)
        np.savez(self.path / "refined" / f"frame-{revision}.npz", landmarks=landmarks)

    def save_refined(self, refined: Refinement) -> None:
        (self.path / "refined").mkdir(exist_ok=True)
        _replace(self.path / "refined" / "refined.json", refined.model_dump_json(indent=1))
        self._tidy("refined", "", refined.revision or "")

    def save_rebuilt(self, rebuilt: Rebuilt | None) -> None:
        if rebuilt is None:
            (self.path / "rebuilt" / "rebuilt.json").unlink(missing_ok=True)
            shutil.rmtree(self.path / "rebuilt", ignore_errors=True)
            return
        _replace(self.path / "rebuilt" / "rebuilt.json", rebuilt.model_dump_json(indent=1))
        self._tidy("rebuilt", "", rebuilt.revision)

    def save_shoes(self, revision: str, arrays: dict[str, NDArray[np.generic]]) -> None:
        """What the photos show of the shoes, for colouring them."""
        (self.path / "rebuilt").mkdir(exist_ok=True)
        np.savez_compressed(self.path / "rebuilt" / f"shoes-{revision}.npz", **arrays)  # type: ignore[arg-type]

    def shoes(self) -> dict[str, NDArray[np.generic]] | None:
        rebuilt = self.rebuilt()
        if rebuilt is None or rebuilt.settings.shoes == "scan":
            return None
        with np.load(self._current("rebuilt", "shoes", "npz"), allow_pickle=False) as data:
            return {name: data[name] for name in data.files}

    def save_hands(self, revision: str, arrays: dict[str, NDArray[np.generic]]) -> None:
        """Where the skin of the new hands is, for colouring them."""
        (self.path / "rebuilt").mkdir(exist_ok=True)
        np.savez_compressed(self.path / "rebuilt" / f"hands-{revision}.npz", **arrays)  # type: ignore[arg-type]

    def hands(self) -> dict[str, NDArray[np.generic]] | None:
        rebuilt = self.rebuilt()
        if rebuilt is None or not rebuilt.hands:
            return None
        with np.load(self._current("rebuilt", "hands", "npz"), allow_pickle=False) as data:
            return {name: data[name] for name in data.files}

    def save_exported(self, exported: ExportedModel) -> None:
        _replace(self.path / "export" / "export.json", exported.model_dump_json(indent=1))
        self._tidy("export", "", exported.revision)

    def save_scan(self, scan: Scan) -> None:
        _replace(self.path / scan.role / "scan.json", scan.model_dump_json(indent=1))
        raw, clean = scan.revision.split(".")
        self._tidy(scan.role, raw, clean)

    def save_merged(self, merged: MergedModel) -> None:
        _replace(self.path / "merged" / "merged.json", merged.model_dump_json(indent=1))
        self._tidy("merged", "", merged.revision)
        for folder in ("rebuilt", "refined"):  # they belong to the previous one
            shutil.rmtree(self.path / folder, ignore_errors=True)

    def _tidy(self, role: str, raw: str, clean: str) -> None:
        """Remove meshes of earlier revisions."""
        folder = self.path / role
        for file in folder.iterdir():
            match = _REVISION.match(file.name)
            if match and match[2] != (raw if match[1] == "raw" else clean):
                try:
                    file.unlink()
                except OSError:
                    pass  # Windows refuses while the file is being read; the next save removes it

    def remove_scan(self, role: Role) -> None:
        (self.path / role / "scan.json").unlink(missing_ok=True)
        shutil.rmtree(self.path / role, ignore_errors=True)

    # ---- photos

    @property
    def photo_dir(self) -> Path:
        return self.path / "photos"

    def photos(self) -> list[Photo]:
        files = sorted(self.photo_dir.glob("*.json"), key=lambda f: f.name)
        found = [Photo.model_validate_json(f.read_text(encoding="utf-8")) for f in files]
        return sorted(found, key=lambda p: p.source_name)

    def save_photo(self, photo: Photo) -> None:
        self.photo_dir.mkdir(exist_ok=True)
        _replace(self.photo_dir / f"{photo.id}.json", photo.model_dump_json(indent=1))

    def tag_photo(self, photo_id: str, tags: PhotoTags) -> bool:
        photo = next((p for p in self.photos() if p.id == photo_id), None)
        if photo:
            self.save_photo(photo.model_copy(update={"tags": tags, "confirmed": True}))
        return photo is not None

    def save_match(self, photo_id: str, match: PhotoMatch) -> None:
        """The tags may have changed while the job was running, so only the match is replaced."""
        photo = next((p for p in self.photos() if p.id == photo_id), None)
        if photo:
            self.save_photo(photo.model_copy(update={"match": match}))

    def photo_original(self, photo_id: str) -> Path:
        """The untouched file. Its copies for the screen are named <id>-<size>."""
        return next(f for f in self.photo_dir.glob(f"{photo_id}.*") if f.suffix != ".json")

    def photo_image(self, photo_id: str, size: str) -> Path | None:
        known = any(p.id == photo_id for p in self.photos())
        kind = "png" if size in ("head", "body") else "jpg"
        return self.photo_dir / f"{photo_id}-{size}.{kind}" if known else None

    def remove_photo(self, photo_id: str) -> bool:
        if not any(p.id == photo_id for p in self.photos()):
            return False
        (self.photo_dir / f"{photo_id}.json").unlink()  # first, so a half-finished removal stays hidden
        for file in self.photo_dir.glob(f"{photo_id}[.-]*"):
            file.unlink(missing_ok=True)
        return True
