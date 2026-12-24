"""Strict schema for the LLM context signal, defined before prompt/provider code."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from match_engine.domain.models import (
    CONTEXT_SCORE_MAX,
    CONTEXT_SCORE_MIN,
    MAX_CONTEXT_REASONING_LENGTH,
)

CONTEXT_SCHEMA_NAME = "context_signal"


class ContextSignalPayload(BaseModel):
    """The only JSON shape accepted from a model response."""

    model_config = ConfigDict(extra="forbid", strict=True)

    home_score: int = Field(ge=CONTEXT_SCORE_MIN, le=CONTEXT_SCORE_MAX)
    away_score: int = Field(ge=CONTEXT_SCORE_MIN, le=CONTEXT_SCORE_MAX)
    reasoning: str = Field(min_length=1, max_length=MAX_CONTEXT_REASONING_LENGTH)

    @field_validator("reasoning")
    @classmethod
    def _non_blank_reasoning(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("reasoning must not be blank")
        return stripped


def context_output_schema() -> dict[str, Any]:
    """Return the JSON schema sent to structured-output providers."""
    return ContextSignalPayload.model_json_schema()
