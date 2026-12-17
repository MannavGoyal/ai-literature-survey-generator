"""Client utilities for querying the OpenAlex academic works API."""

from __future__ import annotations

import time

import requests

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
OPENALEX_TIMEOUT_SECONDS = 20
RETRY_STATUSES = (429, 500, 502, 503, 504)
DEFAULT_SELECT_FIELDS = (
    "id,title,publication_year,cited_by_count,authorships,"
    "primary_location,doi,abstract_inverted_index"
)


class OpenAlexError(Exception):
    """Raised when an OpenAlex API request fails or returns an invalid response."""


def _get_json(url: str, params: dict, retries: int = 1) -> dict:
    """GET a JSON payload, retrying once on a transient failure before giving up."""
    for attempt in range(retries + 1):
        try:
            response = requests.get(url, params=params, timeout=OPENALEX_TIMEOUT_SECONDS)
            if getattr(response, "status_code", None) in RETRY_STATUSES and attempt < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            response.raise_for_status()
            return response.json()
        except requests.exceptions.Timeout as exc:
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise OpenAlexError(
                f"OpenAlex did not answer within {OPENALEX_TIMEOUT_SECONDS}s. "
                "Try again shortly, ask for fewer papers, or load the offline demo."
            ) from exc
        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status in (401, 403):
                raise OpenAlexError(
                    "OpenAlex rejected the API key (HTTP 401/403). Check or clear your key."
                ) from exc
            if status == 429:
                raise OpenAlexError(
                    "OpenAlex rate limit reached (HTTP 429). Add a free OpenAlex API key or retry shortly."
                ) from exc
            raise OpenAlexError(f"OpenAlex API returned HTTP {status}: {exc}") from exc
        except requests.exceptions.RequestException as exc:
            raise OpenAlexError(f"Error connecting to OpenAlex: {exc}") from exc
        except ValueError as exc:
            raise OpenAlexError("OpenAlex returned invalid JSON.") from exc

    raise OpenAlexError("OpenAlex request failed without a response.")


def reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """Convert OpenAlex's abstract_inverted_index into readable plain text."""
    if not inverted_index:
        return "No abstract available."

    positions = [
        pos
        for pos_list in inverted_index.values()
        if isinstance(pos_list, list)
        for pos in pos_list
        if isinstance(pos, int) and pos >= 0
    ]
    if not positions:
        return "No abstract available."

    words = [""] * (max(positions) + 1)
    for word, pos_list in inverted_index.items():
        if not isinstance(pos_list, list):
            continue
        for pos in pos_list:
            if isinstance(pos, int) and pos >= 0:
                words[pos] = word

    text = " ".join(w for w in words if w).strip()
    return text or "No abstract available."


def _extract_authors(work: dict) -> str:
    """Format up to five author names from an OpenAlex work payload."""
    authorships = work.get("authorships") or []
    authors = [
        (authorship.get("author") or {}).get("display_name") or "Unknown"
        for authorship in authorships[:5]
    ]
    if len(authorships) > 5:
        authors.append("et al.")
    return ", ".join(authors) if authors else "Unknown Authors"


def _extract_venue(work: dict) -> str:
    """Extract the primary publication venue display name."""
    primary_location = work.get("primary_location") or {}
    source = primary_location.get("source") or {}
    return source.get("display_name") or "Unknown Venue"


def search_openalex_papers(
    topic: str,
    max_results: int = 10,
    sort_by: str = "relevance_score:desc",
    year_from: int | None = None,
    year_to: int | None = None,
    api_key: str = "",
) -> list[dict]:
    """Fetch academic papers matching a topic from the OpenAlex Works API."""
    clean_topic = topic.strip()
    if not clean_topic:
        raise ValueError("Research topic must not be empty.")

    params: dict[str, str | int] = {
        "search": clean_topic,
        "per-page": max(1, min(int(max_results), 50)),
        "sort": sort_by,
        "select": DEFAULT_SELECT_FIELDS,
    }

    filters: list[str] = []
    if year_from is not None and year_to is not None:
        filters.append(f"publication_year:{int(year_from)}-{int(year_to)}")
    elif year_from is not None:
        filters.append(f"from_publication_date:{int(year_from)}-01-01")
    elif year_to is not None:
        filters.append(f"to_publication_date:{int(year_to)}-12-31")
    if filters:
        params["filter"] = ",".join(filters)

    if api_key.strip():
        params["api_key"] = api_key.strip()

    data = _get_json(OPENALEX_WORKS_URL, params)
    results = data.get("results")
    if not isinstance(results, list):
        raise OpenAlexError("OpenAlex returned an unexpected payload with no 'results' list.")

    papers: list[dict] = []
    for work in results:
        papers.append(
            {
                "openalex_id": work.get("id") or "",
                "title": (work.get("title") or "Untitled Paper").strip(),
                "authors": _extract_authors(work),
                "year": work.get("publication_year"),
                "citations": work.get("cited_by_count") or 0,
                "venue": _extract_venue(work),
                "url": work.get("doi") or work.get("id") or "",
                "abstract": reconstruct_abstract(work.get("abstract_inverted_index")),
            }
        )

    return papers
