"""Local HTTP service used by the desktop app. Listens on 127.0.0.1 only and needs a session token."""

from __future__ import annotations

import platform
import secrets
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from .. import __version__
from ..ai.keys import MESHY_USER, KeyProblem, checked, checked_meshy, key_store
from ..jobs.manager import JobManager
from ..project.store import ProjectError, Store
from .schemas import (
    ClaudeModel,
    Estimate,
    Health,
    JobRequest,
    JobStatus,
    KeyStatus,
    MeshyBalance,
    Model,
    OpenProjectRequest,
    PhotoTags,
    Project,
    RebuildRequest,
    RefineRequest,
    Role,
    SaveKeyRequest,
    TestKeyRequest,
)


def create_app(token: str, origins: list[str] | None = None) -> FastAPI:
    jobs = JobManager()
    keys = key_store()
    meshy_keys = key_store(MESHY_USER)
    opened: list[Store] = []  # the one open project, if any

    def store() -> Store:
        if not opened:
            raise HTTPException(409, "Open a project first.")
        return opened[0]

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        jobs.shutdown()

    def authorise(request: Request) -> None:
        # Checking Host as well blocks web pages that point their own domain at 127.0.0.1.
        host = request.headers.get("host", "").rsplit(":", 1)[0]
        given = request.headers.get("authorization", "")
        if host not in ("127.0.0.1", "localhost", "testserver"):
            raise HTTPException(403, "Forbidden")
        if not secrets.compare_digest(given.encode(), f"Bearer {token}".encode()):
            raise HTTPException(401, "Unauthorised")

    app = FastAPI(
        title="Scan Engine",
        version=__version__,
        lifespan=lifespan,
        dependencies=[Depends(authorise)],
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins or [],
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["authorization", "content-type"],
    )

    @app.get("/health", operation_id="getHealth")
    def health() -> Health:
        return Health(version=__version__, python=platform.python_version(), platform=platform.platform())

    @app.put("/project", operation_id="openProject")
    def open_project(request: OpenProjectRequest) -> Project:
        try:
            found = (Store.create if request.create else Store.open)(request.path)
            project = found.load()
        except ProjectError as e:
            raise HTTPException(400, str(e)) from e
        except (OSError, ValueError) as e:
            raise HTTPException(400, "This project is damaged and can't be opened.") from e
        opened[:] = [found]
        return project

    @app.get("/project", operation_id="getProject")
    def get_project() -> Project:
        return store().load()

    @app.get("/project/merged/thickness", operation_id="getThickness", response_class=FileResponse)
    def thickness() -> FileResponse:
        """Wall thickness in mm at each vertex of the current model's view, as little-endian float32."""
        try:
            file = store().thickness_file()
        except ProjectError as e:
            raise HTTPException(404, str(e)) from e
        return FileResponse(file, media_type="application/octet-stream")

    @app.get("/project/models/{model}/view", operation_id="getModelView", response_class=FileResponse)
    def model_view(model: Model) -> FileResponse:
        """Little-endian: "SCNV", version, vertex count, face count, float32 xyz, uint32 indices."""
        try:
            file = store().view_file(model)
        except ProjectError as e:
            raise HTTPException(404, str(e)) from e
        return FileResponse(
            file, media_type="application/octet-stream", headers={"Cache-Control": "no-store"}
        )

    @app.get("/project/models/{model}/colours", operation_id="getModelColours", response_class=FileResponse)
    def model_colours(model: Model) -> FileResponse:
        """Four bytes for each vertex of the view: red, green, blue, and how well the photos show it."""
        try:
            file = store().colours_file(model)
        except ProjectError as e:
            raise HTTPException(404, str(e)) from e
        return FileResponse(
            file, media_type="application/octet-stream", headers={"Cache-Control": "no-store"}
        )

    @app.delete("/project/scans/{role}", operation_id="removeScan")
    def remove_scan(role: Role) -> Project:
        store().remove_scan(role)
        return store().load()

    @app.put("/project/photos/{photo_id}/tags", operation_id="tagPhoto")
    def tag_photo(photo_id: str, tags: PhotoTags) -> Project:
        if not store().tag_photo(photo_id, tags):
            raise HTTPException(404, "Unknown photo")
        return store().load()

    @app.delete("/project/photos/{photo_id}", operation_id="removePhoto")
    def remove_photo(photo_id: str) -> Project:
        if not store().remove_photo(photo_id):
            raise HTTPException(404, "Unknown photo")
        return store().load()

    @app.get("/project/photos/{photo_id}/{size}", operation_id="getPhotoImage", response_class=FileResponse)
    def photo_image(photo_id: str, size: Literal["view", "thumb", "head", "body"]) -> FileResponse:
        file = store().photo_image(photo_id, size)
        if file is None or not file.exists():
            raise HTTPException(404, "Unknown photo")
        return FileResponse(file, media_type="image/png" if file.suffix == ".png" else "image/jpeg")

    def saved_key() -> str:
        try:
            key = keys.get()
        except KeyProblem as e:
            raise HTTPException(400, str(e)) from None
        if key is None:
            raise HTTPException(400, "Add your Anthropic API key in the settings first.")
        return key

    @app.get("/key", operation_id="getKey")
    def key_status() -> KeyStatus:
        """Whether a key is saved. The key itself never leaves the engine."""
        try:
            return KeyStatus(saved=keys.get() is not None)
        except KeyProblem as e:
            raise HTTPException(400, str(e)) from None

    @app.put("/key", operation_id="saveKey")
    def save_key(request: SaveKeyRequest) -> KeyStatus:
        try:
            keys.save(checked(request.key))
        except KeyProblem as e:
            raise HTTPException(400, str(e)) from None
        return KeyStatus(saved=True)

    @app.delete("/key", operation_id="removeKey")
    def remove_key() -> KeyStatus:
        try:
            keys.delete()
        except KeyProblem as e:
            raise HTTPException(400, str(e)) from None
        return KeyStatus(saved=False)

    @app.post("/key/test", operation_id="testKey")
    def test_key(request: TestKeyRequest) -> KeyStatus:
        """Asks Anthropic whether the saved key works with the model. Costs nothing."""
        from ..ai.claude import AiError, check

        try:
            check(saved_key(), request.model)
        except AiError as e:
            raise HTTPException(400, str(e)) from None
        return KeyStatus(saved=True)

    def saved_meshy_key() -> str:
        try:
            key = meshy_keys.get()
        except KeyProblem as e:
            raise HTTPException(400, str(e)) from None
        if key is None:
            raise HTTPException(400, "Add your Meshy API key in the settings first.")
        return key

    @app.get("/meshy/key", operation_id="getMeshyKey")
    def meshy_key_status() -> KeyStatus:
        try:
            return KeyStatus(saved=meshy_keys.get() is not None)
        except KeyProblem as e:
            raise HTTPException(400, str(e)) from None

    @app.put("/meshy/key", operation_id="saveMeshyKey")
    def save_meshy_key(request: SaveKeyRequest) -> KeyStatus:
        try:
            meshy_keys.save(checked_meshy(request.key))
        except KeyProblem as e:
            raise HTTPException(400, str(e)) from None
        return KeyStatus(saved=True)

    @app.delete("/meshy/key", operation_id="removeMeshyKey")
    def remove_meshy_key() -> KeyStatus:
        try:
            meshy_keys.delete()
        except KeyProblem as e:
            raise HTTPException(400, str(e)) from None
        return KeyStatus(saved=False)

    @app.get("/meshy/balance", operation_id="getMeshyBalance")
    def meshy_balance() -> MeshyBalance:
        """Asks Meshy how many credits are left, which also shows that the key works. Costs nothing."""
        from ..ai.meshy import Meshy, MeshyError

        try:
            return MeshyBalance(credits=Meshy(saved_meshy_key()).balance())
        except MeshyError as e:
            raise HTTPException(400, str(e)) from None

    @app.get("/project/refinement/estimate", operation_id="estimateRefinement")
    def estimate(
        model: ClaudeModel, passes: int = Query(ge=1, le=5), fallback: bool = True, marked: bool = False
    ) -> Estimate:
        """For a marked place, which photos show it only turns out later, so this is the most it can be."""
        from ..ai.marked import MOST_VIEWS
        from ..ai.refine import cost, cost_marked, taking_part, usable

        try:
            photos, revision = store().photos(), store().current()[1]
        except ProjectError as e:
            raise HTTPException(400, str(e)) from e
        if marked:
            count = min(MOST_VIEWS, len(usable(photos, revision)))
            usual, most = cost_marked(count, model, fallback)
            return Estimate(photos=count, usual_dollars=usual, most_dollars=most)
        photos = taking_part(photos, revision)
        usual, most = cost(photos, model, passes, fallback)
        return Estimate(photos=len(photos), usual_dollars=usual, most_dollars=most)

    @app.post("/jobs", operation_id="startJob", status_code=202)
    def start_job(request: JobRequest) -> JobStatus:
        secret = None
        if isinstance(request, RefineRequest):
            secret = saved_key()
        if isinstance(request, RebuildRequest) and request.settings.sends:
            if not request.may_send:
                raise HTTPException(400, "Agree to sending the pictures to Meshy first.")
            secret = saved_meshy_key()
        return jobs.start(request.kind, store().path, request, secret)

    @app.get("/jobs/{job_id}", operation_id="getJob")
    def get_job(job_id: str) -> JobStatus:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Unknown job")
        return job.status

    @app.delete("/jobs/{job_id}", operation_id="cancelJob")
    def cancel_job(job_id: str) -> JobStatus:
        status = jobs.cancel(job_id)
        if status is None:
            raise HTTPException(404, "Unknown job")
        return status

    @app.get("/jobs/{job_id}/events", operation_id="followJob", response_class=StreamingResponse)
    def follow_job(job_id: str) -> StreamingResponse:
        if jobs.get(job_id) is None:
            raise HTTPException(404, "Unknown job")

        def stream() -> Iterator[str]:
            for status in jobs.follow(job_id):
                yield ": keep-alive\n\n" if status is None else f"data: {status.model_dump_json()}\n\n"

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
        )

    return app
