from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings, read from environment variables or a .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # offline needs no key and no network; the others call a real provider.
    llm_provider: Literal["offline", "openai", "anthropic", "azure"] = "offline"
    llm_model: str = "gpt-4o-mini"

    openai_api_key: str = ""
    anthropic_api_key: str = ""
    azure_api_key: str = ""
    azure_base_url: str = ""

    # sample runs against the bundled corpus; pubmed calls NCBI E-utilities.
    source: Literal["sample", "pubmed"] = "sample"
    pubmed_api_key: str = ""
    pubmed_email: str = ""

    max_articles: int = 5
    verification_threshold: float = 0.5
    report_dir: str = "reports"
    verbose: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
