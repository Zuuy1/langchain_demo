import asyncio
from collections.abc import AsyncIterator

from langchain_core.messages import AIMessageChunk

from app.services import AgentService


class FakeStreamingAgent:
    async def astream(
        self,
        _input: dict,
        _config: dict,
        *,
        stream_mode: str,
    ) -> AsyncIterator[tuple[AIMessageChunk, dict]]:
        assert stream_mode == "messages"
        yield AIMessageChunk(content="你"), {}
        yield AIMessageChunk(content="好"), {}


def test_agent_stream_reads_message_tuples() -> None:
    service = object.__new__(AgentService)
    service.agent = FakeStreamingAgent()  # type: ignore[assignment]

    async def collect() -> list[str]:
        return [
            token
            async for token in service.stream_answer(
                "hello",
                "test-session",
            )
        ]

    assert asyncio.run(collect()) == ["你", "好"]
