"""Application configuration loaded from environment variables and `.env`."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Centralized configuration for VeriRAG loaded from `.env`."""

    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Secrets / external service credentials
    GROQ_API_KEY: str = Field(default="", repr=False)
    GEMINI_API_KEY: str = Field(default="", repr=False)
    PINECONE_API_KEY: str = Field(default="", repr=False)
    PINECONE_INDEX: str = ""
    TAVILY_API_KEY: str = Field(default="", repr=False)
    COHERE_API_KEY: str = Field(default="", repr=False)
    LANGFUSE_PUBLIC_KEY: str = Field(default="", repr=False)
    LANGFUSE_SECRET_KEY: str = Field(default="", repr=False)
    LANGFUSE_HOST: str = "https://cloud.langfuse.com"

    # Models (prefix with 'groq:' or 'gemini:', e.g. 'gemini:gemini-2.5-flash')
    PIPELINE_MODEL: str = "openai/gpt-oss-20b"
    PIPELINE_REASONING_EFFORT: Literal["low", "medium", "high"] = "low"
    PIPELINE_MAX_COMPLETION_TOKENS: int = 1024
    JUDGE_MODEL: str = "qwen/qwen3.8-27b"
    JUDGE_REASONING_EFFORT: Literal["none", "default", "low", "medium", "high"] = "none"
    JUDGE_MAX_COMPLETION_TOKENS: int = 512
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"

    # Groq rate limits (verified from x-ratelimit-* headers: 8000 TPM, 100 RPD; RPM=0 means unset)
    GROQ_RPM_LIMIT: int = 0
    GROQ_TPM_LIMIT: int = 8000
    GROQ_OUTPUT_TPM_LIMIT: int = 0
    GROQ_RPD_LIMIT: int = 100

    # Gemini free-tier rate limits — FILL IN exact values from your Google AI Studio rate-limit page (0 = unset)
    GEMINI_RPM_LIMIT: int = 0
    GEMINI_TPM_LIMIT: int = 0
    GEMINI_OUTPUT_TPM_LIMIT: int = 0
    GEMINI_RPD_LIMIT: int = 0

    # Optional per-model limit overrides keyed by 'provider:model_id' or 'model_id',
    # e.g. {"gemini:gemini-2.5-flash": {"rpm": 10, "tpm": 250000, "output_tpm": 0, "rpd": 250}}
    MODEL_RATE_LIMITS: dict[str, dict[str, int]] = Field(default_factory=dict)

    PIPELINE_INPUT_COST_PER_1M: float = 0.075
    PIPELINE_OUTPUT_COST_PER_1M: float = 0.30
    JUDGE_INPUT_COST_PER_1M: float = 0.20
    JUDGE_OUTPUT_COST_PER_1M: float = 0.60
    EVAL_DEDUP_THRESHOLD: float = 0.88

    # Chunking & retrieval
    CHUNK_SIZE: int = 600
    CHUNK_OVERLAP: int = 100
    TIKTOKEN_ENCODING: str = "cl100k_base"
    EMBEDDING_BATCH_SIZE: int = 64
    TOP_K_RETRIEVE: int = 20
    TOP_K_RERANK: int = 5
    MAX_RETRIES: int = 2
    PINECONE_NAMESPACE: str = "bge-small_c600_o100"
    PINECONE_CLOUD: str = "aws"
    PINECONE_REGION: str = "us-east-1"
    PINECONE_UPSERT_BATCH_SIZE: int = 100
    RERANKER_PROVIDER: Literal["cohere", "pinecone"] = "cohere"
    COHERE_RERANK_MODEL: str = "rerank-v3.5"
    PINECONE_RERANK_MODEL: str = "bge-reranker-v2-m3"
    REMOVE_REFERENCES: bool = False
    SKIP_FRONT_BACK_MATTER: bool = True
    EMPTY_PAGE_MAX_RATIO: float = 0.10
    MATH_HEAVY_SYMBOL_RATIO: float = 0.22
    LOW_QUALITY_JUNK_RATIO: float = 0.35

    # Agent feature flags
    ENABLE_REWRITE: bool = True
    ENABLE_WEB: bool = True

    # Local paths
    CACHE_DIR: Path = ROOT_DIR / ".diskcache"
    DATA_DIR: Path = ROOT_DIR / "data"
    PROCESSED_DIR: Path = ROOT_DIR / "data" / "processed"

    @field_validator("LANGFUSE_HOST", mode="before")
    @classmethod
    def _default_langfuse_host(cls, value: str | None) -> str:
        """Fallback to Langfuse Cloud URL when host is blank."""
        if not value or not str(value).strip():
            return "https://cloud.langfuse.com"
        return str(value).strip()

    def get_model_rate_limits(self, model_spec: str) -> dict[str, int]:
        """Return `{rpm, tpm, output_tpm, rpd}` limits for `model_spec`."""
        provider, model_id = parse_model_spec(model_spec)
        canonical = f"{provider}:{model_id}"
        if provider == "gemini":
            base = {
                "rpm": self.GEMINI_RPM_LIMIT,
                "tpm": self.GEMINI_TPM_LIMIT,
                "output_tpm": self.GEMINI_OUTPUT_TPM_LIMIT,
                "rpd": self.GEMINI_RPD_LIMIT,
            }
        else:
            base = {
                "rpm": self.GROQ_RPM_LIMIT,
                "tpm": self.GROQ_TPM_LIMIT,
                "output_tpm": self.GROQ_OUTPUT_TPM_LIMIT,
                "rpd": self.GROQ_RPD_LIMIT,
            }
        override = (
            self.MODEL_RATE_LIMITS.get(canonical)
            or self.MODEL_RATE_LIMITS.get(model_id)
            or {}
        )
        for key in ("rpm", "tpm", "output_tpm", "rpd"):
            if key in override:
                base[key] = int(override[key])
        return base


def parse_model_spec(model_spec: str) -> tuple[Literal["groq", "gemini"], str]:
    """Parse `'provider:model_id'` (or bare model ID) into `(provider, model_id)`."""
    raw = (model_spec or "").strip()
    if raw.startswith("gemini:"):
        return "gemini", raw.split(":", 1)[1].strip()
    if raw.startswith("groq:"):
        return "groq", raw.split(":", 1)[1].strip()
    if raw.lower().startswith("gemini-"):
        return "gemini", raw
    return "groq", raw


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
