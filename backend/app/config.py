"""Application configuration loaded from environment variables and `.env`."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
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

    # Models (prefix with 'groq:' or 'gemini:', e.g. 'gemini:gemini-3.8-flash')
    PIPELINE_MODEL: str = "openai/gpt-oss-20b"
    ROUTER_MODEL: str = ""
    GRADER_MODEL: str = ""
    REWRITE_MODEL: str = ""
    GENERATOR_MODEL: str = ""
    FAITHFULNESS_MODEL: str = ""
    GUARD_MODEL: str = ""
    GUARD_MODEL_ENABLED: bool = False
    PIPELINE_REASONING_EFFORT: Literal["low", "medium", "high"] = "low"
    PIPELINE_MAX_COMPLETION_TOKENS: int = 1024
    JUDGE_MODEL: str = "qwen/qwen3.8-27b"
    JUDGE_REASONING_EFFORT: Literal["none", "default", "low", "medium", "high"] = "none"
    JUDGE_MAX_COMPLETION_TOKENS: int = 512
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"

    # Limiter fail-fast threshold: raise QuotaExhausted if daily reset wait exceeds this
    QUOTA_MAX_WAIT_SECONDS: int = 300

    # Groq rate limits (verified from x-ratelimit-* headers: 8000 TPM, 100 RPD; RPM=0 means unset)
    GROQ_RPM_LIMIT: int = 0
    GROQ_TPM_LIMIT: int = 8000
    GROQ_OUTPUT_TPM_LIMIT: int = 0
    GROQ_RPD_LIMIT: int = 100

    # Gemini free-tier rate limits — FILL IN exact values from https://aistudio.google.com/rate-limit (0 = unset)
    GEMINI_RPM_LIMIT: int = 0
    GEMINI_TPM_LIMIT: int = 0
    GEMINI_OUTPUT_TPM_LIMIT: int = 0
    GEMINI_RPD_LIMIT: int = 0

    # Per-model limit overrides keyed by 'provider:model_id' or 'model_id'.
    # Fill gemini:gemini-3.8-flash from AI Studio (0 = unset -> refused unless --allow-unset-limits).
    MODEL_RATE_LIMITS: dict[str, dict[str, int]] = Field(
        default_factory=lambda: {
            "gemini:gemini-3.8-flash": {
                "rpm": 0,  # TODO: fill from aistudio.google.com/rate-limit
                "tpm": 0,  # TODO: fill from aistudio.google.com/rate-limit
                "output_tpm": 0,
                "rpd": 0,  # TODO: fill from aistudio.google.com/rate-limit
            }
        }
    )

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
    RETRIEVAL_MODE: Literal["vector", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    PINECONE_NAMESPACE: str = "bge-small_c600_o100"
    PINECONE_CLOUD: str = "aws"
    PINECONE_REGION: str = "us-east-1"
    PINECONE_UPSERT_BATCH_SIZE: int = 100
    RERANKER_PROVIDER: Literal["cohere", "pinecone"] = "cohere"
    COHERE_RERANK_MODEL: str = "rerank-v3.5"
    COHERE_RPM: int = 10
    PINECONE_RERANK_MODEL: str = "bge-reranker-v2-m3"
    KNOWLEDGE_BASE: Literal["textbook", "open"] = "textbook"
    OPEN_PINECONE_NAMESPACE: str = "open-nist"
    KB_DESCRIPTION: str = ""
    REMOVE_REFERENCES: bool = False
    SKIP_FRONT_BACK_MATTER: bool = True
    EMPTY_PAGE_MAX_RATIO: float = 0.10
    MATH_HEAVY_SYMBOL_RATIO: float = 0.22
    LOW_QUALITY_JUNK_RATIO: float = 0.35

    # Agent & Phase 6 feature flags
    ENABLE_REWRITE: bool = True
    ENABLE_WEB: bool = True
    GUARD_ENABLED: bool = True
    GUARD_MAX_INPUT_CHARS: int = 1000
    SANITIZE_OUTPUT: bool = True
    FAITHFULNESS_ENABLED: bool = True
    CONFIDENCE_ENABLED: bool = True

    # Phase 7+ FastAPI & demo guardrails
    API_MAX_INPUT_CHARS: int = 500
    API_RATE_LIMIT_RPM: int = 10
    TRUST_PROXY: bool = False
    DEMO_DAILY_QUESTION_CAP: int = 50
    SNIPPET_MAX_WORDS: int = 25
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"
    API_MAX_CONCURRENT_REQUESTS: int = 8
    LLM_STUB: bool = False
    LANGFUSE_ENABLED: bool = True
    EXAMPLES_PATH: Path = ROOT_DIR / "backend" / "app" / "examples.json"

    # Phase G1 distilled grader settings
    GRADER_BACKEND: Literal["llm", "distilled"] = "llm"
    DISTILLED_GRADER_MODEL_PATH: Path = ROOT_DIR / "training" / "artifacts" / "distilled_grader"
    DISTILLED_GRADER_THRESHOLD: float = 0.50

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

    @model_validator(mode="after")
    def _default_role_models(self) -> "Settings":
        """Default per-role pipeline models to `PIPELINE_MODEL` when blank."""
        if not self.ROUTER_MODEL.strip():
            self.ROUTER_MODEL = self.PIPELINE_MODEL
        if not self.GRADER_MODEL.strip():
            self.GRADER_MODEL = self.PIPELINE_MODEL
        if not self.REWRITE_MODEL.strip():
            self.REWRITE_MODEL = self.PIPELINE_MODEL
        if not self.GENERATOR_MODEL.strip():
            self.GENERATOR_MODEL = self.PIPELINE_MODEL
        if not self.FAITHFULNESS_MODEL.strip():
            self.FAITHFULNESS_MODEL = self.GRADER_MODEL
        if not self.GUARD_MODEL.strip():
            self.GUARD_MODEL = self.ROUTER_MODEL
        return self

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
            if key in override and int(override[key]) > 0:
                base[key] = int(override[key])
        return base

    def get_missing_limits(self, model_spec: str) -> list[str]:
        """Return list of required rate-limit fields still unset (<= 0) for `model_spec`."""
        provider, _ = parse_model_spec(model_spec)
        limits = self.get_model_rate_limits(model_spec)
        required = ("rpm", "tpm", "rpd") if provider == "gemini" else ("tpm", "rpd")
        return [k.upper() for k in required if int(limits.get(k, 0)) <= 0]


def get_role_model(
    role: Literal[
        "pipeline", "router", "grader", "rewrite", "generator", "judge", "faithfulness", "guard"
    ],
    settings: Settings | None = None,
) -> str:
    """Return the configured model spec for `role`."""
    cfg = settings or get_settings()
    mapping = {
        "pipeline": cfg.PIPELINE_MODEL,
        "router": cfg.ROUTER_MODEL or cfg.PIPELINE_MODEL,
        "grader": cfg.GRADER_MODEL or cfg.PIPELINE_MODEL,
        "rewrite": cfg.REWRITE_MODEL or cfg.PIPELINE_MODEL,
        "generator": cfg.GENERATOR_MODEL or cfg.PIPELINE_MODEL,
        "faithfulness": cfg.FAITHFULNESS_MODEL or cfg.GRADER_MODEL or cfg.PIPELINE_MODEL,
        "guard": cfg.GUARD_MODEL or cfg.ROUTER_MODEL or cfg.PIPELINE_MODEL,
        "judge": cfg.JUDGE_MODEL,
    }
    if role not in mapping:
        raise ValueError(f"Unknown model role '{role}'. Expected one of {sorted(mapping)}.")
    return mapping[role]


def get_role_models_map(settings: Settings | None = None) -> dict[str, str]:
    """Return canonical `'provider:model_id'` strings for every LLM role."""
    cfg = settings or get_settings()
    out: dict[str, str] = {}
    roles = ["pipeline", "router", "grader", "rewrite", "generator", "faithfulness", "judge"]
    if cfg.GUARD_MODEL_ENABLED:
        roles.append("guard")
    for role in roles:
        spec = get_role_model(role, cfg)  # type: ignore[arg-type]
        prov, mid = parse_model_spec(spec)
        out[role] = f"{prov}:{mid}"
    return out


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
