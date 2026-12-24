"""Provider-agnostic prompt/scorer adapter implementing the ContextScorer port."""

from pydantic import ValidationError

from match_engine.adapters.llm.prompt import SYSTEM_PROMPT, build_user_prompt
from match_engine.adapters.llm.schema import (
    CONTEXT_SCHEMA_NAME,
    ContextSignalPayload,
    context_output_schema,
)
from match_engine.application.dtos import FixtureNews
from match_engine.application.errors import InvalidContextResponseError
from match_engine.application.ports import Clock, LlmClient
from match_engine.domain.models import ContextSignal, Fixture

RETRY_SUFFIX = (
    "\n\nYour previous reply was not valid JSON matching the required schema. "
    "Reply with one valid JSON object only."
)


class LlmContextScorer:
    """Build the fixed prompt, validate model JSON, retry once, stamp metadata."""

    def __init__(self, *, llm: LlmClient, clock: Clock, max_attempts: int = 2) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self._llm = llm
        self._clock = clock
        self._max_attempts = max_attempts
        self._schema = context_output_schema()

    def score(
        self,
        fixture: Fixture,
        news: FixtureNews,
        *,
        content_hash: str,
    ) -> ContextSignal:
        user_prompt = build_user_prompt(fixture, news.home_items, news.away_items)
        last_error: Exception | None = None
        for attempt in range(self._max_attempts):
            prompt = user_prompt if attempt == 0 else user_prompt + RETRY_SUFFIX
            completion = self._llm.generate_json(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=prompt,
                schema=self._schema,
                schema_name=CONTEXT_SCHEMA_NAME,
            )
            try:
                payload = ContextSignalPayload.model_validate_json(completion.text)
            except (ValidationError, ValueError) as exc:
                last_error = exc
                continue
            return ContextSignal(
                home_score=payload.home_score,
                away_score=payload.away_score,
                reasoning=payload.reasoning,
                source=completion.provider.strip() or "unknown",
                model=completion.model.strip() or "unknown",
                created_at=self._clock.now(),
                content_hash=content_hash,
            )
        raise InvalidContextResponseError(
            f"LLM returned invalid context JSON after {self._max_attempts} attempts: {last_error}"
        ) from last_error
