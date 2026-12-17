"""Client utilities for querying the arXiv Atom search API."""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET

import requests

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_TIMEOUT_SECONDS = 20
RETRY_STATUSES = (429, 500, 502, 503, 504)
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


class ArxivError(Exception):
    """Raised when an arXiv API request fails or returns malformed XML."""


def _clean_text(value: str | None) -> str:
    """Collapse internal whitespace and newlines from Atom text fields."""
    if not value:
        return ""
    return " ".join(value.split()).strip()


def _fetch_atom(params: dict, retries: int = 1) -> bytes:
    """Fetch the Atom feed, retrying once on a transient failure."""
    for attempt in range(retries + 1):
        try:
            response = requests.get(ARXIV_API_URL, params=params, timeout=ARXIV_TIMEOUT_SECONDS)
            if getattr(response, "status_code", None) in RETRY_STATUSES and attempt < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            response.raise_for_status()
            return response.content
        except requests.exceptions.Timeout as exc:
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise ArxivError(
                f"arXiv did not answer within {ARXIV_TIMEOUT_SECONDS}s. "
                "Try again shortly, ask for fewer papers, or load the offline demo."
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise ArxivError(f"Error connecting to arXiv: {exc}") from exc

    raise ArxivError("arXiv request failed without a response.")


def search_arxiv_papers(
    topic: str,
    max_results: int = 10,
    year_from: int | None = None,
    year_to: int | None = None,
) -> list[dict]:
    """Fetch academic preprints matching a topic from the arXiv API."""
    clean_topic = topic.strip()
    if not clean_topic:
        raise ValueError("Research topic must not be empty.")

    fetch_count = max(1, min(int(max_results) * 2 if (year_from or year_to) else int(max_results), 50))
    params = {
        "search_query": f"all:{clean_topic}",
        "start": 0,
        "max_results": fetch_count,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }

    payload = _fetch_atom(params)
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as exc:
        raise ArxivError("arXiv returned invalid XML.") from exc
    if root.tag.rsplit("}", 1)[-1] != "feed":
        raise ArxivError("arXiv returned an unexpected document instead of a feed.")

    papers: list[dict] = []
    for entry in root.findall("atom:entry", ATOM_NS):
        title = _clean_text(entry.findtext("atom:title", default="", namespaces=ATOM_NS))
        if not title:
            continue

        published = entry.findtext("atom:published", default="", namespaces=ATOM_NS)
        year: int | None = None
        if len(published) >= 4 and published[:4].isdigit():
            year = int(published[:4])

        if year_from is not None and (year is None or year < int(year_from)):
            continue
        if year_to is not None and (year is None or year > int(year_to)):
            continue

        author_names = [
            _clean_text(author.findtext("atom:name", default="", namespaces=ATOM_NS))
            for author in entry.findall("atom:author", ATOM_NS)
        ]
        author_names = [name for name in author_names if name]
        if len(author_names) > 5:
            authors_str = ", ".join(author_names[:5]) + ", et al."
        elif author_names:
            authors_str = ", ".join(author_names)
        else:
            authors_str = "Unknown Authors"

        primary_cat = entry.find("arxiv:primary_category", ATOM_NS)
        cat_term = primary_cat.attrib.get("term", "") if primary_cat is not None else ""
        venue = f"arXiv ({cat_term})" if cat_term else "arXiv"

        url = _clean_text(entry.findtext("atom:id", default="", namespaces=ATOM_NS))
        abstract = _clean_text(entry.findtext("atom:summary", default="", namespaces=ATOM_NS))

        papers.append(
            {
                "openalex_id": url,
                "title": title,
                "authors": authors_str,
                "year": year,
                "citations": 0,
                "venue": venue,
                "url": url,
                "abstract": abstract or "No abstract available.",
            }
        )

        if len(papers) >= max_results:
            break

    return papers
