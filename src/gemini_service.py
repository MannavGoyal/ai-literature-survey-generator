"""Gemini API integration for paper summarization, gap analysis, and survey generation."""

from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd


RATE_LIMIT_MARKERS = (
    "429",
    "resource_exhausted",
    "resource exhausted",
    "quota",
    "rate limit",
    "rate_limit",
    "too many requests",
)


class GeminiServiceError(Exception):
    """Raised when Gemini configuration, API calls, or parsing fail."""


def looks_like_rate_limit(message: str) -> bool:
    """True when a Gemini error message points at quota or rate limiting.

    Used by the app to decide between showing the error and silently falling
    back to the extractive survey, which needs no key at all.
    """
    lowered = (message or "").lower()
    return any(marker in lowered for marker in RATE_LIMIT_MARKERS)


def _get_genai_client(api_key: str) -> Any:
    """Create an authenticated google-genai Client instance."""
    clean_key = api_key.strip()
    if not clean_key:
        raise GeminiServiceError(
            "Gemini API key is required. Add GEMINI_API_KEY to .env or enter it in the sidebar."
        )
    try:
        from google import genai
    except ImportError as exc:
        raise GeminiServiceError(
            "The 'google-genai' package is not installed. Run: pip install google-genai"
        ) from exc

    return genai.Client(api_key=clean_key)


def _format_papers_context(
    papers: list[dict],
    paper_indices: list[int] | None = None,
) -> str:
    """Format selected paper metadata and abstracts into a structured prompt context."""
    blocks: list[str] = []
    for pos, paper in enumerate(papers):
        idx = paper_indices[pos] if paper_indices and pos < len(paper_indices) else pos + 1
        year = paper.get("year")
        year_str = str(int(year)) if pd.notna(year) and year is not None else "n.d."
        blocks.append(
            "\n".join(
                [
                    f"Paper [{idx}]",
                    f"Title: {paper.get('title', 'Untitled')}",
                    f"Authors: {paper.get('authors', 'Unknown')}",
                    f"Year: {year_str}",
                    f"Citations: {paper.get('citations', 0)}",
                    f"Venue: {paper.get('venue', 'Unknown Venue')}",
                    f"URL: {paper.get('url', '')}",
                    f"Abstract: {paper.get('abstract', 'No abstract available.')}",
                ]
            )
        )
    return "\n\n---\n\n".join(blocks)


def _parse_json_response(raw_text: str) -> dict:
    """Parse JSON from Gemini output, stripping optional Markdown fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise GeminiServiceError(
            "Gemini returned a malformed JSON analysis response. Please retry."
        ) from exc

    if not isinstance(parsed, dict):
        raise GeminiServiceError("Expected a JSON object from Gemini analysis.")
    return parsed


def analyze_papers(
    topic: str,
    papers: list[dict],
    api_key: str,
    model: str = "gemini-2.5-flash",
    client: Any = None,
) -> dict:
    """Summarize each paper and extract common themes and research gaps via Gemini."""
    if not papers:
        raise GeminiServiceError("Select at least one paper before running AI analysis.")

    genai_client = client or _get_genai_client(api_key)
    papers_context = _format_papers_context(papers)

    prompt = f"""You are an academic research assistant conducting a systematic literature analysis.

Research Topic: {topic.strip()}

Analyze ONLY the provided papers below. Do not invent facts, metrics, or citations not supported by the abstracts and metadata.

Return strictly valid JSON with this exact schema:
{{
  "paper_summaries": [
    {{
      "paper_index": 1,
      "title": "Exact paper title",
      "objective": "1-2 sentence research objective",
      "methodology": "Key methods/models/datasets mentioned (or 'Not specified in abstract')",
      "key_findings": "Main outcomes or contributions",
      "limitations": "Stated or apparent limitations from the abstract"
    }}
  ],
  "common_themes": [
    {{
      "theme": "Short theme name",
      "description": "2-3 sentence synthesis across papers",
      "supporting_papers": [1, 2]
    }}
  ],
  "research_gaps": [
    {{
      "gap": "Short gap title",
      "explanation": "Why this gap exists based on the reviewed papers",
      "future_direction": "Concrete direction for future research"
    }}
  ]
}}

Provided Papers:
{papers_context}
"""

    try:
        from google.genai import types

        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
        )
        response = genai_client.models.generate_content(
            model=model,
            contents=prompt,
            config=config,
        )
    except ImportError:
        response = genai_client.models.generate_content(
            model=model,
            contents=prompt,
        )
    except Exception as exc:
        raise GeminiServiceError(f"Gemini API error during analysis: {exc}") from exc

    text = getattr(response, "text", None) or ""
    if not text.strip():
        raise GeminiServiceError("Gemini returned an empty response.")

    result = _parse_json_response(text)
    result.setdefault("paper_summaries", [])
    result.setdefault("common_themes", [])
    result.setdefault("research_gaps", [])
    return result


def generate_literature_survey(
    topic: str,
    papers: list[dict],
    api_key: str,
    analysis: dict | None = None,
    survey_style: str = "Academic Survey",
    model: str = "gemini-2.5-flash",
    client: Any = None,
) -> str:
    """Generate a structured academic literature survey in Markdown using Gemini."""
    if not papers:
        raise GeminiServiceError("Select at least one paper before generating the survey.")

    genai_client = client or _get_genai_client(api_key)
    papers_context = _format_papers_context(papers)
    analysis_context = (
        json.dumps(analysis, indent=2) if analysis else "No pre-computed analysis provided."
    )

    style_guidance = {
        "Academic Survey": (
            "Write in formal scholarly prose suitable for a university capstone or journal survey."
        ),
        "Quick Executive Overview": (
            "Write concisely with bullet highlights and crisp takeaways for fast review."
        ),
        "Methodology & Gap Focus": (
            "Emphasize architectures, datasets, evaluation methods, trade-offs, and open challenges."
        ),
    }.get(survey_style, "Write in formal scholarly prose.")

    prompt = f"""You are an expert academic researcher writing a structured literature survey.

Research Topic: {topic.strip()}
Style Guidance: {style_guidance}

Rules:
1. Base all claims strictly on the provided papers and analysis.
2. Cite papers inline using bracketed numbers matching their index (e.g., [1], [2], [1, 3]).
3. Do NOT fabricate authors, years, experimental numbers, or extra papers.
4. Output clean Markdown (starting at ## headings, without a redundant top # title).

Include these exact sections:
## Abstract
## 1. Introduction and Scope
## 2. Thematic Synthesis of Reviewed Literature
## 3. Comparative Summary Table
(Include a Markdown table with columns: Ref, Title, Year, Focus / Methodology, Key Contribution)
## 4. Common Trends and Research Gaps
## 5. Future Research Directions
## 6. Conclusion

Pre-computed Analysis:
{analysis_context}

Source Papers:
{papers_context}
"""

    try:
        response = genai_client.models.generate_content(
            model=model,
            contents=prompt,
        )
    except Exception as exc:
        raise GeminiServiceError(f"Gemini API error during survey generation: {exc}") from exc

    text = getattr(response, "text", None) or ""
    if not text.strip():
        raise GeminiServiceError("Gemini returned an empty survey.")
    return text.strip()


def answer_paper_question(
    topic: str,
    papers: list[dict],
    question: str,
    chat_history: list[dict],
    api_key: str,
    model: str = "gemini-2.5-flash",
    client: Any = None,
    paper_indices: list[int] | None = None,
) -> str:
    """Answer a follow-up question grounded strictly in the selected papers."""
    if not papers:
        raise GeminiServiceError("Select at least one paper to ask questions.")
    clean_question = question.strip()
    if not clean_question:
        raise GeminiServiceError("Please enter a question.")

    genai_client = client or _get_genai_client(api_key)
    papers_context = _format_papers_context(papers, paper_indices=paper_indices)

    recent_turns = chat_history[-6:]
    history_text = "\n".join(
        f"{turn.get('role', 'user').capitalize()}: {turn.get('content', '')}"
        for turn in recent_turns
    ) or "None"

    prompt = f"""You are a helpful academic research assistant answering questions strictly from the provided papers.

Research Topic: {topic.strip()}

Rules:
- Cite supporting papers inline using bracketed numbers like [1], [2].
- If the provided abstracts/metadata do not contain the answer, state that clearly instead of guessing.

Recent Conversation:
{history_text}

User Question: {clean_question}

Provided Papers:
{papers_context}
"""

    try:
        response = genai_client.models.generate_content(
            model=model,
            contents=prompt,
        )
    except Exception as exc:
        raise GeminiServiceError(f"Gemini API error during Q&A: {exc}") from exc

    text = getattr(response, "text", None) or ""
    if not text.strip():
        raise GeminiServiceError("Gemini returned an empty answer.")
    return text.strip()

