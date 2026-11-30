from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from .seeds import SeedCatalog

PACKAGE = Path(__file__).resolve().parent
DEFAULT_CONFIG = PACKAGE / "configs" / "pilot.yaml"
DEFAULT_DATA = PACKAGE.parent / "data" / "narrative_generator"
OPENAI_ENDPOINT = "https://api.openai.com/v1"
OPENAI_MODEL = "gpt-4.1-mini"
OPENAI_EMBEDDINGS = "text-embedding-3-small"


class Backend(BaseModel):
    provider: Literal["ollama", "openai_compatible", "openai"] = "openai_compatible"
    endpoint: str = "http://127.0.0.1:1234/v1"
    model: str = "google/gemma-4-e4b"
    timeout_seconds: int = Field(default=180, ge=1)
    structured_output: bool = True
    max_output_tokens: int = Field(default=3072, ge=64)
    reasoning_effort: Literal["none", "low", "medium", "high"] | None = None


class Embedding(Backend):
    model: str = "text-embedding-nomic-embed-text-v1.5"
    document_prefix: str = ""
    duplicate_similarity: float = Field(default=.93, ge=0, le=1)
    review_similarity: float = Field(default=.85, ge=0, le=1)


class Generation(BaseModel):
    count: int = Field(default=100, ge=1)
    height: int = Field(default=3, ge=1, le=15)
    branching_max: int = Field(default=3, ge=2, le=8)
    max_nodes: int = Field(default=40, ge=2)
    max_model_calls: int = Field(default=160, ge=4)
    max_generated_tokens: int = Field(default=80_000, ge=64)
    max_retries: int = Field(default=2, ge=0, le=2)
    max_seed_attempts: int = Field(default=3, ge=1, le=5)
    base_temperature: float = Field(default=.7, ge=0, le=2)
    branch_temperature: float = Field(default=.85, ge=0, le=2)
    judge_temperature: float = Field(default=.1, ge=0, le=2)

    @model_validator(mode="after")
    def check_budget(self):
        if self.max_nodes < self.height + 1:
            raise ValueError("max_nodes deve contenere l'intero percorso originale")
        return self


class Config(BaseModel):
    run_id: str = Field(default="gcnt_pilot_v1", pattern=r"^[a-zA-Z0-9_-]+$")
    master_seed: int = 42
    llm: Backend = Field(default_factory=Backend)
    judge: Backend | None = None
    embeddings: Embedding = Field(default_factory=Embedding)
    generation: Generation = Field(default_factory=Generation)
    seed_catalog: SeedCatalog = Field(default_factory=SeedCatalog)


def load_config(path: Path) -> Config:
    with path.open(encoding="utf-8") as stream:
        return Config.model_validate(yaml.safe_load(stream) or {})
