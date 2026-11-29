from collections.abc import AsyncIterator

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.schemas import SourceReference, TranslationRequest
from app.services import AgentReply, AppServices


class FakeServices:
    def translate(self, request: TranslationRequest) -> str:
        return f"[{request.target_language}] {request.text}"

    def ask(self, message: str, session_id: str) -> AgentReply:
        return AgentReply(
            answer=f"回答：{message}",
            sources=(
                SourceReference(
                    title="测试文档",
                    source="tests",
                    snippet="测试来源",
                ),
            ),
        )

    async def stream_answer(
        self,
        message: str,
        session_id: str,
    ) -> AsyncIterator[str]:
        for token in ("流式", "回答", message):
            yield token


def build_test_client() -> TestClient:
    settings = Settings(
        _env_file=None,
        app_name="Test App",
        deepseek_api_key="test-key",
        deepseek_model="test-model",
        langsmith_tracing=False,
    )
    app = create_app(settings=settings, services=FakeServices())  # type: ignore[arg-type]
    return TestClient(app)


def test_health_reports_configuration() -> None:
    response = build_test_client().get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "app": "Test App",
        "version": "1.0.0",
        "model": "test-model",
        "deepseek_configured": True,
        "langsmith_enabled": False,
        "knowledge_file_exists": True,
    }


def test_translate_endpoint() -> None:
    response = build_test_client().post(
        "/translate",
        json={
            "text": "你吃了吗",
            "target_language": "意大利语",
            "history": [],
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "translation": "[意大利语] 你吃了吗",
        "target_language": "意大利语",
        "model": "test-model",
    }


def test_agent_chat_returns_sources() -> None:
    response = build_test_client().post(
        "/agent/chat",
        json={
            "message": "这个项目如何启动？",
            "session_id": "test-session",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "answer": "回答：这个项目如何启动？",
        "session_id": "test-session",
        "model": "test-model",
        "sources": [
            {
                "title": "测试文档",
                "source": "tests",
                "snippet": "测试来源",
            }
        ],
    }


def test_stream_endpoint_emits_sse_events() -> None:
    with build_test_client().stream(
        "POST",
        "/agent/chat/stream",
        json={
            "message": "你好",
            "session_id": "stream-session",
        },
    ) as response:
        body = "".join(response.iter_text())

    assert response.status_code == 200
    assert "event: session" in body
    assert 'data: {"text": "流式"}' in body
    assert "event: done" in body


def test_missing_api_key_returns_503() -> None:
    settings = Settings(
        _env_file=None,
        deepseek_api_key="",
    )
    app = create_app(
        settings=settings,
        services=AppServices(settings),
    )

    response = TestClient(app).post(
        "/translate",
        json={"text": "hello", "target_language": "中文"},
    )

    assert response.status_code == 503
    assert "DEEPSEEK_API_KEY" in response.json()["detail"]


def test_validation_rejects_empty_input() -> None:
    response = build_test_client().post(
        "/translate",
        json={"text": "", "target_language": "中文"},
    )

    assert response.status_code == 422
