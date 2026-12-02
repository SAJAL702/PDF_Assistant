"""FastAPI routes. run.py binds this single-user application to localhost only."""

import logging
from pathlib import Path
from typing import Annotated
from urllib.parse import urlparse

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import __version__
from .config import PROJECT_ROOT, Settings, load_settings
from .errors import AppError
from .service import RAGService

DocumentId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class QuestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=3, max_length=1000)
    document_ids: list[DocumentId] | None = Field(default=None, max_length=100)
    top_k: int | None = Field(default=None, ge=1, le=8)


def create_app(settings: Settings | None = None, *, service: RAGService | None = None) -> FastAPI:
    settings = settings or load_settings()
    service = service or RAGService(settings)
    app = FastAPI(title="Contract RAG Assistant", version=__version__,
                  description="Local PDF retrieval and cited answers using Ollama. No account needed.")
    app.state.service = service
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver"])

    @app.middleware("http")
    async def local_browser_guard(request: Request, call_next):
        # Reject cross-origin browser writes to this unauthenticated local app.
        # No CORS permissive middleware is enabled.
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = request.headers.get("origin")
            if request.headers.get("sec-fetch-site") == "cross-site":
                return JSONResponse({"detail": "Use the app's local browser page for this action."}, status_code=403)
            if origin:
                parsed = urlparse(origin)
                host = request.headers.get("host", "")
                if parsed.scheme != "http" or parsed.netloc != host:
                    return JSONResponse({"detail": "This action must come from the same local app."}, status_code=403)
            length = request.headers.get("content-length")
            if length:
                try:
                    if int(length) > (settings.max_upload_mb + 1) * 1024 * 1024:
                        return JSONResponse({"detail": f"The upload limit is {settings.max_upload_mb} MB."}, status_code=413)
                except ValueError:
                    return JSONResponse({"detail": "Invalid request length."}, status_code=400)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        # Built-in /docs uses its own assets; the main UI has no third-party assets.
        if request.url.path == "/":
            response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
        return response

    @app.exception_handler(AppError)
    async def expected_error(_: Request, exc: AppError):
        return JSONResponse({"detail": str(exc)}, status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        return JSONResponse({"detail": "Check your question (3–1,000 characters), selected documents, and passage count (1–8)."}, status_code=422)

    @app.exception_handler(Exception)
    async def unexpected_error(_: Request, exc: Exception):
        logging.getLogger(__name__).exception("Unexpected application error", exc_info=exc)
        return JSONResponse({"detail": "Something went wrong. Check the app terminal for details and try again."}, status_code=500)

    @app.get("/api/health")
    def health():
        return dict(service.health(), version=__version__)

    @app.get("/api/documents")
    def documents():
        return {"documents": service.store.documents()}

    @app.post("/api/documents")
    async def upload(file: UploadFile = File(...)):
        limit = settings.max_upload_mb * 1024 * 1024
        try:
            data = await file.read(limit + 1)
            if len(data) > limit:
                raise AppError(f"The upload limit is {settings.max_upload_mb} MB.", 413)
            return await run_in_threadpool(service.ingest, file.filename or "document.pdf", data)
        finally:
            await file.close()

    @app.post("/api/demo-document")
    def sample_document():
        path = PROJECT_ROOT / "samples" / "fictional-service-agreement.pdf"
        if not path.is_file():
            raise AppError("The sample PDF is missing. Extract all files from the project ZIP and restart.", 404)
        return service.ingest(path.name, path.read_bytes())

    @app.get("/api/documents/{document_id}/file")
    def document_pdf(document_id: DocumentId):
        _, content = service.store.get_pdf(document_id)
        return Response(content, media_type="application/pdf", headers={
            "Content-Disposition": 'inline; filename="source-document.pdf"',
            "Content-Security-Policy": "sandbox",
        })

    @app.delete("/api/documents/{document_id}")
    def delete_document(document_id: DocumentId):
        service.store.delete(document_id)
        return {"deleted": document_id}

    @app.post("/api/search")
    def search(body: QuestionRequest):
        return service.search(body.question, body.document_ids, body.top_k)

    @app.post("/api/ask")
    def ask(body: QuestionRequest):
        return service.ask(body.question, body.document_ids, body.top_k)

    static_dir = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(static_dir / "index.html", media_type="text/html")

    return app
