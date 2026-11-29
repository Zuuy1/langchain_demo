import json

import httpx
from langchain.tools import tool
from langchain_core.tools import BaseTool

from app.config import Settings
from app.llm import ConfigurationError


def create_web_search_tool(settings: Settings) -> BaseTool:
    @tool
    def deepseek_search(query: str, count: int | None = None) -> str:
        """Search the web for current information using the DeepSeek Search API."""
        if not settings.deepseek_configured:
            raise ConfigurationError("DEEPSEEK_API_KEY is not configured.")

        assert settings.deepseek_api_key is not None
        result_count = count or settings.deepseek_search_count
        response = httpx.post(
            settings.deepseek_search_url,
            headers={
                "Authorization": (
                    f"Bearer {settings.deepseek_api_key.get_secret_value()}"
                ),
                "Content-Type": "application/json",
            },
            json={
                "query": query,
                "count": result_count,
                "need_content": False,
            },
            timeout=settings.deepseek_timeout_seconds,
        )
        response.raise_for_status()
        return json.dumps(
            response.json().get("results", []),
            ensure_ascii=False,
        )

    return deepseek_search
