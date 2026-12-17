"""FastAPI entry point for the AI Agent knowledge-base assistant."""

from __future__ import annotations

import logging
import secrets
from contextlib import asynccontextmanager
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .config import PROJECT_ROOT, Settings, get_settings
from .errors import (
    ConfigurationError,
    FileTooLargeError,
    IngestionError,
    ModelUnavailableError,
    NotFoundError,
    RetrievalError,
)
from .schemas import (
    ChatRequest,
    ChatResponse,
    ClearOut,
    DeleteOut,
    DocumentOut,
    MessageOut,
    UploadOut,
)
from .service import QAService

logger = logging.getLogger(__name__)


def _service(request: Request) -> QAService:
    return request.app.state.service


def _require_api_key(
    request: Request,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> None:
    expected = request.app.state.settings.api_key
    if not expected:
        return
    supplied = x_api_key or ""
    if not secrets.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(status_code=401, detail="访问密钥错误，请提供有效的 X-API-Key。")


def create_app(settings: Settings | None = None) -> FastAPI:
    app_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = app_settings
        service = QAService(app_settings)
        app.state.service = service
        logger.info(
            "服务已启动：LLM=%s(%s), Embedding=%s(%s), Vector=%s",
            app_settings.chat_model,
            app_settings.llm_mode,
            app_settings.embed_model,
            app_settings.embed_provider,
            app_settings.vector_backend,
        )
        try:
            yield
        finally:
            service.close()

    app = FastAPI(
        title=app_settings.app_name,
        description="基于 LangChain ReAct Agent 的企业私有知识库智能问答助手",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.settings = app_settings

    @app.exception_handler(FileTooLargeError)
    async def too_large(request: Request, error: FileTooLargeError):
        return JSONResponse(status_code=413, content={"detail": str(error)})

    @app.exception_handler(IngestionError)
    async def ingestion_error(request: Request, error: IngestionError):
        return JSONResponse(status_code=422, content={"detail": str(error)})

    @app.exception_handler(NotFoundError)
    async def not_found(request: Request, error: NotFoundError):
        return JSONResponse(status_code=404, content={"detail": str(error)})

    @app.exception_handler(ConfigurationError)
    async def configuration_error(request: Request, error: ConfigurationError):
        logger.error("存储/配置错误：%s", error)
        return JSONResponse(status_code=503, content={"detail": str(error)})

    @app.exception_handler(RetrievalError)
    async def retrieval_error(request: Request, error: RetrievalError):
        return JSONResponse(status_code=503, content={"detail": str(error)})

    @app.exception_handler(ModelUnavailableError)
    async def model_unavailable(request: Request, error: ModelUnavailableError):
        return JSONResponse(status_code=503, content={"detail": str(error)})

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(PROJECT_ROOT / "web" / "index.html")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(status_code=204)

    app.mount("/web", StaticFiles(directory=PROJECT_ROOT / "web"), name="web")

    @app.get("/api/health", tags=["system"])
    def health():
        return {"status": "ok"}

    api = APIRouter(prefix="/api", dependencies=[Depends(_require_api_key)])

    @api.get("/status", tags=["system"])
    def status(request: Request):
        return _service(request).status()

    @api.get("/documents", response_model=list[DocumentOut], tags=["documents"])
    def list_documents(request: Request):
        return _service(request).list_documents()

    @api.post("/documents", response_model=UploadOut, tags=["documents"])
    def upload_document(
        request: Request,
        file: UploadFile = File(...),
    ):
        service = _service(request)
        limit = service.settings.max_upload_mb * 1024 * 1024
        payload = file.file.read(limit + 1)
        try:
            return service.ingest(file.filename or "unnamed", payload)
        finally:
            file.file.close()

    @api.post("/examples", response_model=list[UploadOut], tags=["documents"])
    def import_examples(request: Request):
        return _service(request).import_examples()

    @api.delete("/documents/{doc_id}", response_model=DeleteOut, tags=["documents"])
    def delete_document(doc_id: str, request: Request):
        return {"deleted": _service(request).delete_document(doc_id)}

    @api.post("/chat", response_model=ChatResponse, tags=["chat"])
    def chat(payload: ChatRequest, request: Request):
        service = _service(request)
        result = service.chat(
            question=payload.question,
            session_id=str(payload.session_id) if payload.session_id else None,
            mode=payload.mode,
        )
        return result

    @api.get(
        "/sessions/{session_id}/messages",
        response_model=list[MessageOut],
        tags=["chat"],
    )
    def session_messages(session_id: UUID, request: Request):
        return _service(request).history(str(session_id))

    @api.delete("/sessions/{session_id}", response_model=ClearOut, tags=["chat"])
    def clear_session(session_id: UUID, request: Request):
        service = _service(request)
        service.clear_session(str(session_id))
        return {"cleared": True, "session_id": str(session_id)}

    app.include_router(api)
    return app


app = create_app()
