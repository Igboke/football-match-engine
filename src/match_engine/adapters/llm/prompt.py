"""Fixed rubric and prompt rendering for the context research layer."""

from collections.abc import Sequence

from match_engine.domain.models import Fixture, NewsItem

SYSTEM_PROMPT = """\
You are a football research assistant. Read recent team news for one fixture
and score the context impact for the home team and the away team independently.
Your scores are a small signal that nudges a statistical model; they never
replace it.

Score rubric for each team (integer -3 to +3):
+3  Major confirmed advantage directly affecting this fixture (several key
    players back, opponent in confirmed crisis).
+2  Clear positive (key player returns, key opponent suspended, strong rest).
+1  Mild or uncertain positive (minor boost, positive availability/form note).
 0  No relevant news, balanced news, unreliable/contradictory news, or unsure.
-1  Mild or uncertain negative (minor doubt, one rotation risk).
-2  Clear negative (key player out, manager under pressure, heavy congestion).
-3  Major confirmed negative directly affecting this fixture (multiple key
    absences, manager just sacked, severe off-field disruption).

Rules:
- Use only the news items provided. Do not invent transfers, injuries, or facts.
- Ignore irrelevant or outdated items; focus on what can affect this fixture.
- Score foreign-language news by its meaning, not by the language.
- If no relevant news is available for a team, score that team 0.
- If news is contradictory, score 0 for that team unless one side is clearly
  better supported; explain the uncertainty in the reasoning.
- reasoning must be ONE concise sentence (max 280 characters) explaining the
  scores. If there is no relevant news, say so.
- Return ONLY a JSON object matching the schema. No markdown, no code fences,
  no extra keys, and no text outside the JSON object.
"""


def build_user_prompt(
    fixture: Fixture,
    home_news: Sequence[NewsItem],
    away_news: Sequence[NewsItem],
) -> str:
    """Render fixture metadata plus the dated news items for both teams."""
    lines = [
        f"Fixture date: {fixture.fixture_date.isoformat()}",
        f"League: {fixture.league_code}",
        f"Home team: {fixture.home_team}",
        f"Away team: {fixture.away_team}",
        "",
        f"Recent news for {fixture.home_team} (home):",
    ]
    lines.extend(_render_news(home_news))
    lines.extend(["", f"Recent news for {fixture.away_team} (away):"])
    lines.extend(_render_news(away_news))
    lines.extend(
        [
            "",
            "Score both teams using the rubric. Return JSON only with keys "
            "home_score (int -3..3), away_score (int -3..3), reasoning (one sentence).",
        ]
    )
    return "\n".join(lines)


def _render_news(items: Sequence[NewsItem]) -> list[str]:
    if not items:
        return ["- No relevant recent news found."]
    lines: list[str] = []
    for index, item in enumerate(items, start=1):
        when = (
            item.published_at.date().isoformat()
            if item.published_at is not None
            else "date unknown"
        )
        lines.append(f"{index}. [{when}] {item.source}: {item.title} ({item.url})")
        summary = " ".join(item.summary.split())
        if summary:
            lines.append(f"   Summary: {summary[:300]}")
    return lines
