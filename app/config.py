"""Application settings, loaded from environment variables / .env."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM: any OpenAI-compatible chat endpoint. provider = groq | openai | ollama | custom
    llm_provider: str = "groq"
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_timeout: float = 60.0
    llm_reasoning_effort: str = ""   # low | medium | high; auto "low" for gpt-oss models
    llm_max_pairs: int = 10          # explain at most this many pairs per request (worst first)
    groq_api_key: str = ""           # legacy name, still honoured
    groq_model: str = "llama-3.3-70b-versatile"

    data_dir: str = "./data"
    index_dir: str = "./index"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_device: str | None = None  # None = auto-detect (cuda if available)

    @property
    def llm_endpoint(self) -> tuple[str, str, str]:
        """(base_url, api_key, model) for the configured provider; empty strings if unusable."""
        defaults = {
            "groq": ("https://api.groq.com/openai/v1", self.groq_model),
            "openai": ("https://api.openai.com/v1", ""),
            "ollama": ("http://localhost:11434/v1", ""),
            "custom": ("", ""),
        }
        base, model = defaults.get(self.llm_provider, ("", ""))
        key = self.llm_api_key or (self.groq_api_key if self.llm_provider == "groq" else "")
        return (self.llm_base_url or base, key, self.llm_model or model)

    @property
    def llm_configured(self) -> bool:
        base, key, model = self.llm_endpoint
        needs_key = self.llm_provider != "ollama" and "localhost" not in base
        return bool(base and model and (key or not needs_key))

    @property
    def db_path(self) -> Path:
        return Path(self.index_dir) / "pharmacheck.db"

    @property
    def chroma_path(self) -> Path:
        return Path(self.index_dir) / "chroma"


@lru_cache
def get_settings() -> Settings:
    return Settings()
