"""Pandas-based paper processing, analytics, and citation formatting."""

from __future__ import annotations

import re

import pandas as pd

from src.ml_engine import compute_topic_relevance

NO_ABSTRACT_TEXT = "No abstract available."


def _normalized_title(paper: dict) -> str:
    """Lowercase, whitespace-collapsed title used as a duplicate key."""
    return re.sub(r"\s+", " ", str(paper.get("title") or "")).strip().lower()


def _normalized_link(paper: dict) -> str:
    """Normalise a DOI or arXiv link so the same paper from two sources matches."""
    link = str(paper.get("url") or paper.get("openalex_id") or "").strip().lower()
    if not link:
        return ""
    link = re.sub(r"^https?://", "", link)
    link = re.sub(r"^dx\.doi\.org/", "doi.org/", link)
    link = re.sub(r"v\d+$", "", link)
    return link.split("?")[0].rstrip("/")


def _is_blank(value: object) -> bool:
    text = str(value or "").strip()
    return not text or text.lower() == NO_ABSTRACT_TEXT.lower()


def _merge_paper(target: dict, extra: dict) -> None:
    """Fill gaps in the kept record from a duplicate instead of throwing them away."""
    for field_name in ("title", "authors", "venue", "url", "openalex_id", "year"):
        if _is_blank(target.get(field_name)) and not _is_blank(extra.get(field_name)):
            target[field_name] = extra.get(field_name)
    if _is_blank(extra.get("abstract")):
        pass
    elif _is_blank(target.get("abstract")) or len(str(extra.get("abstract"))) > len(str(target.get("abstract"))):
        target["abstract"] = extra.get("abstract")
    try:
        target["citations"] = max(int(target.get("citations") or 0), int(extra.get("citations") or 0))
    except (TypeError, ValueError):
        pass


def deduplicate_papers(papers: list[dict]) -> list[dict]:
    """Drop duplicate papers across sources, keeping the richest record in search order.

    The same paper can arrive from both OpenAlex and arXiv. Matching on a
    normalised DOI or arXiv id catches those; the normalised title catches the
    rest. The kept record keeps its original rank but borrows any field the
    duplicate filled in, so a paper without an abstract in one source can still
    be summarized from the other.
    """
    kept: list[dict] = []
    seen: dict[str, int] = {}
    for paper in papers:
        keys = [key for key in (_normalized_link(paper), _normalized_title(paper)) if key]
        match = next((seen[key] for key in keys if key in seen), None)
        if match is None:
            for key in keys:
                seen[key] = len(kept)
            kept.append(dict(paper))
            continue
        _merge_paper(kept[match], paper)
        for key in keys:
            seen[key] = match
    return kept


def papers_to_dataframe(papers: list[dict], topic: str = "") -> pd.DataFrame:
    """Convert raw paper dicts into a deduplicated, display-ready DataFrame with ML relevance."""
    columns = [
        "selected",
        "title",
        "authors",
        "year",
        "citations",
        "relevance",
        "venue",
        "url",
        "abstract",
        "openalex_id",
    ]
    unique_papers = deduplicate_papers(papers)
    if not unique_papers:
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame(unique_papers)
    for col in columns:
        if col not in df.columns:
            if col == "selected":
                df[col] = True
            elif col == "relevance":
                df[col] = 0.0
            else:
                df[col] = ""

    df["selected"] = df["selected"].fillna(True).astype(bool)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    df["citations"] = pd.to_numeric(df["citations"], errors="coerce").fillna(0).astype(int)

    # Fill the blanks a partial API record can leave behind, so nothing downstream
    # has to handle None titles or missing abstracts.
    df["title"] = df["title"].astype(object).where(df["title"].notna(), "Untitled Paper")
    df["title"] = df["title"].replace("", "Untitled Paper")
    df["authors"] = df["authors"].astype(object).where(df["authors"].notna(), "Unknown Authors")
    df["authors"] = df["authors"].replace("", "Unknown Authors")
    df["venue"] = df["venue"].astype(object).where(df["venue"].notna(), "Unknown Venue")
    df["venue"] = df["venue"].replace("", "Unknown Venue")
    df["abstract"] = df["abstract"].astype(object).where(df["abstract"].notna(), NO_ABSTRACT_TEXT)
    df["abstract"] = df["abstract"].replace("", NO_ABSTRACT_TEXT)
    df = df.reset_index(drop=True)

    if topic.strip():
        df["relevance"] = compute_topic_relevance(df.to_dict(orient="records"), topic)
    else:
        df["relevance"] = pd.to_numeric(df["relevance"], errors="coerce").fillna(0.0).astype(float)

    df = df[columns]
    return df


def compute_paper_metrics(df: pd.DataFrame) -> dict:
    """Compute summary metrics and breakdown tables for retrieved papers."""
    if df.empty:
        return {
            "total_papers": 0,
            "selected_papers": 0,
            "total_citations": 0,
            "year_span": "N/A",
            "papers_per_year": pd.DataFrame(columns=["Year", "Papers"]),
            "top_venues": pd.DataFrame(columns=["Venue", "Papers"]),
        }

    valid_years = df["year"].dropna()
    if valid_years.empty:
        year_span = "N/A"
        papers_per_year = pd.DataFrame(columns=["Year", "Papers"])
    else:
        min_year = int(valid_years.min())
        max_year = int(valid_years.max())
        year_span = f"{min_year}" if min_year == max_year else f"{min_year}–{max_year}"
        year_counts = valid_years.astype(int).value_counts().sort_index()
        papers_per_year = pd.DataFrame(
            {"Year": year_counts.index.astype(str), "Papers": year_counts.values}
        )

    venue_counts = (
        df[df["venue"].astype(str).str.strip() != ""]
        ["venue"]
        .value_counts()
        .head(8)
    )
    top_venues = pd.DataFrame({"Venue": venue_counts.index, "Papers": venue_counts.values})

    return {
        "total_papers": int(len(df)),
        "selected_papers": int(df["selected"].sum()),
        "total_citations": int(df["citations"].sum()),
        "year_span": year_span,
        "papers_per_year": papers_per_year,
        "top_venues": top_venues,
    }


def format_apa_reference(paper: dict, index: int) -> str:
    """Format a single paper dictionary as a numbered academic reference."""
    authors = paper.get("authors") or "Unknown Authors"
    year = paper.get("year")
    year_str = str(int(year)) if pd.notna(year) and year is not None else "n.d."
    title = (paper.get("title") or "Untitled Paper").rstrip(".")
    venue = paper.get("venue") or "Unknown Venue"
    url = paper.get("url") or ""
    link_part = f" {url}" if url else ""
    return f"[{index}] {authors} ({year_str}). {title}. *{venue}*.{link_part}"


def _bibtex_key(paper: dict, index: int) -> str:
    """Build a clean alphanumeric BibTeX citation key."""
    authors = str(paper.get("authors") or "author")
    first_token = re.sub(r"[^a-zA-Z0-9]", "", authors.split(",")[0].split()[-1]).lower() or "paper"
    year = paper.get("year")
    year_str = str(int(year)) if pd.notna(year) and year is not None else "nd"
    return f"{first_token}{year_str}_{index}"


def papers_to_bibtex(papers: list[dict]) -> str:
    """Export a list of paper dictionaries as a BibTeX bibliography string."""
    entries: list[str] = []
    for idx, paper in enumerate(papers, start=1):
        key = _bibtex_key(paper, idx)
        title = str(paper.get("title") or "Untitled Paper").replace("{", "").replace("}", "")
        authors = str(paper.get("authors") or "Unknown Authors").replace(", et al.", " and others")
        year = paper.get("year")
        year_str = str(int(year)) if pd.notna(year) and year is not None else ""
        venue = str(paper.get("venue") or "Unknown Venue")
        url = str(paper.get("url") or "")

        lines = [
            f"@article{{{key},",
            f"  title = {{{title}}},",
            f"  author = {{{authors}}},",
        ]
        if year_str:
            lines.append(f"  year = {{{year_str}}},")
        lines.append(f"  journal = {{{venue}}},")
        if url:
            if "doi.org/" in url:
                doi = url.split("doi.org/", 1)[1]
                lines.append(f"  doi = {{{doi}}},")
            lines.append(f"  url = {{{url}}},")
        lines.append("}")
        entries.append("\n".join(lines))

    return "\n\n".join(entries)


def papers_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize the papers DataFrame as UTF-8 CSV bytes for download."""
    export_cols = [c for c in ["title", "authors", "year", "citations", "venue", "url", "abstract"] if c in df.columns]
    return df[export_cols].to_csv(index=False).encode("utf-8")
