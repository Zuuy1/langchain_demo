from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT_DIR / ".env"

load_dotenv(ENV_FILE, override=False)


class Settings(BaseSettings):
    app_name: str = "LangChain DeepSeek Demo"
    app_version: str = "1.0.0"

    deepseek_api_key: SecretStr | None = None
    deepseek_model: str = "deepseek-chat"
    deepseek_api_base: str = "https://api.deepseek.com/v1"
    deepseek_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    deepseek_timeout_seconds: float = Field(default=60.0, gt=0.0)
    deepseek_max_retries: int = Field(default=2, ge=0, le=10)

    knowledge_file: Path = ROOT_DIR / "app" / "data" / "knowledge.jsonl"
    rag_top_k: int = Field(default=3, ge=1, le=10)
    rag_chunk_size: int = Field(default=700, ge=200, le=4000)
    rag_chunk_overlap: int = Field(default=100, ge=0, le=1000)

    deepseek_search_enabled: bool = False
    deepseek_search_url: str = "https://api.deepseek.com/v1/tools/search"
    deepseek_search_count: int = Field(default=5, ge=1, le=10)

    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "langchain-deepseek-demo"
    langsmith_endpoint: str | None = "https://api.smith.langchain.com"

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    @property
    def knowledge_path(self) -> Path:
        path = self.knowledge_file
        return path if path.is_absolute() else ROOT_DIR / path

    @property
    def deepseek_configured(self) -> bool:
        return bool(
            self.deepseek_api_key
            and self.deepseek_api_key.get_secret_value().strip()
        )

    @property
    def langsmith_enabled(self) -> bool:
        return bool(
            self.langsmith_tracing
            and self.langsmith_api_key
            and self.langsmith_api_key.get_secret_value().strip()
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
