import json
import logging
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.config import Settings, get_settings
from app.llm import ConfigurationError
from app.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    TranslationRequest,
    TranslationResponse,
)
from app.services import AppServices

logger = logging.getLogger(__name__)


def get_services(request: Request) -> AppServices:
    return request.app.state.services


def create_app(
    settings: Settings | None = None,
    services: AppServices | None = None,
) -> FastAPI:
    active_settings = settings or get_settings()
    app = FastAPI(
        title=active_settings.app_name,
        version=active_settings.app_version,
        description=(
            "基于 LangChain、DeepSeek、LangGraph 和本地知识库的示例 API。"
        ),
    )
    app.state.services = services or AppServices(active_settings)

    @app.exception_handler(ConfigurationError)
    async def configuration_error_handler(
        _request: Request,
        exc: ConfigurationError,
    ) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.get("/")
    def root() -> dict[str, str]:
        return {
            "name": active_settings.app_name,
            "docs": "/docs",
            "health": "/health",
        }

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            app=active_settings.app_name,
            version=active_settings.app_version,
            model=active_settings.deepseek_model,
            deepseek_configured=active_settings.deepseek_configured,
            langsmith_enabled=active_settings.langsmith_enabled,
            knowledge_file_exists=active_settings.knowledge_path.exists(),
        )

    @app.post("/translate", response_model=TranslationResponse)
    def translate(
        payload: TranslationRequest,
        current_services: Annotated[AppServices, Depends(get_services)],
    ) -> TranslationResponse:
        try:
            translation = current_services.translate(payload)
        except ConfigurationError:
            raise
        except Exception as exc:
            logger.exception("Translation request failed")
            raise HTTPException(
                status_code=502,
                detail="模型服务调用失败，请检查 API Key、网络和模型配置。",
            ) from exc

        return TranslationResponse(
            translation=translation,
            target_language=payload.target_language,
            model=active_settings.deepseek_model,
        )

    @app.post("/agent/chat", response_model=ChatResponse)
    def agent_chat(
        payload: ChatRequest,
        current_services: Annotated[AppServices, Depends(get_services)],
    ) -> ChatResponse:
        try:
            reply = current_services.ask(payload.message, payload.session_id)
        except ConfigurationError:
            raise
        except Exception as exc:
            logger.exception("Agent request failed")
            raise HTTPException(
                status_code=502,
                detail="Agent 调用失败，请检查模型配置和网络。",
            ) from exc

        return ChatResponse(
            answer=reply.answer,
            session_id=payload.session_id,
            model=active_settings.deepseek_model,
            sources=list(reply.sources),
        )

    @app.post("/agent/chat/stream")
    async def agent_chat_stream(
        payload: ChatRequest,
        current_services: Annotated[AppServices, Depends(get_services)],
    ) -> StreamingResponse:
        async def event_stream() -> AsyncIterator[str]:
            yield _sse("session", {"session_id": payload.session_id})
            try:
                async for token in current_services.stream_answer(
                    payload.message,
                    payload.session_id,
                ):
                    yield _sse("token", {"text": token})
            except ConfigurationError as exc:
                yield _sse("error", {"detail": str(exc)})
            except Exception:
                logger.exception("Streaming agent request failed")
                yield _sse(
                    "error",
                    {"detail": "流式 Agent 调用失败，请检查服务日志。"},
                )
            else:
                yield _sse("done", {"session_id": payload.session_id})

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app


def _sse(event: str, data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


app = create_app()
