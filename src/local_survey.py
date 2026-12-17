"""Extractive synthesis: summaries and a survey built only from retrieved abstracts.

This is the mode that runs when no Gemini key is configured, or when the Gemini
call fails (missing key, rate limit, network). No model is involved: every
sentence in the output is lifted word for word from a retrieved abstract and
keeps the citation of the paper it came from, so the result is traceable by
construction and the claim verification step can only pass it.

The trade-off is real and worth stating plainly: the prose is stitched from
abstract sentences, so it reads like a quote collage rather than a written
survey, and it cannot merge two papers into one new sentence the way a model
can. The structure, the citations and the numbers are all real.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from src.ml_engine import rank_papers_for_question

MODE_GEMINI = "gemini"
MODE_EXTRACTIVE = "extractive"
MODE_DEMO = "demo"

MODE_LABELS = {
    MODE_GEMINI: "Gemini (LLM synthesis)",
    MODE_EXTRACTIVE: "Extractive (no model, no API key)",
    MODE_DEMO: "Offline demo dataset",
}

MODE_DESCRIPTIONS = {
    MODE_GEMINI: "Summaries and survey were written by Gemini from the retrieved abstracts, then checked against them.",
    MODE_EXTRACTIVE: "Summaries and survey are sentences lifted from the retrieved abstracts. No model was called.",
    MODE_DEMO: "Pre-written sample analysis and survey shipped with the project for offline demonstrations.",
}

NO_ABSTRACT_TEXT = "No abstract available."
NOT_STATED = {
    "objective": "Not stated in the abstract.",
    "methodology": "Not stated in the abstract.",
    "key_findings": "Not stated in the abstract.",
    "limitations": "Not stated in the abstract.",
    "future_direction": "Not stated in the abstract.",
}

# Cue phrases used to pick which abstract sentence fills which field. Order
# matters only for tie-breaking; every sentence is kept verbatim.
CUE_SETS = {
    "objective": (
        "we propose", "we present", "we introduce", "this paper", "in this work", "we study",
        "we investigate", "we evaluate", "we develop", "aims to", "we describe", "objective",
    ),
    "methodology": (
        "we use", "we used", "we train", "we fine-tune", "dataset", "datasets", "method",
        "methods", "approach", "framework", "architecture", "benchmark", "experiments",
        "we compare", "we apply",
    ),
    "key_findings": (
        "we find", "results show", "our results", "demonstrate", "outperform", "improve",
        "achiev", "show that", "increase", "reduc", "we observe", "reveals",
    ),
    "limitations": (
        "limitation", "limit", "however", "though", "future work", "remain", "restrict",
        "constrain", "fail", "lack", "caveat", "challenge", "not generali", "risk", "gap",
        "unable", "still", "only", "small",
    ),
}

FUTURE_CUES = ("future work", "future research", "should be", "we plan", "next step", "further work")

# Words that carry no thematic signal when picking cluster keywords.
GENERIC_TERMS = frozenset(
    """
    paper papers study studies work works approach approaches method methods model models result results
    dataset datasets experiment experiments performance task tasks data using used based propose proposed
    present presents show shows shown novel new recent large small high low also however thus therefore
    across within towards toward between among current existing different several various many most
    first second third finally moreover furthermore additionally overall specifically
    compared compare comparing comparison including include includes whether while however often
    many much such same other others than then when where which their there these they this that
    with from into over under about between through during before after above below again further
    once here all any both each few more most no nor not only own so too very just now
    one two three four five six seven eight nine ten
    """.split()
)

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


def has_abstract(paper: dict) -> bool:
    """True when a paper has real abstract text to quote from."""
    abstract = str(paper.get("abstract") or "").strip()
    return bool(abstract) and abstract != NO_ABSTRACT_TEXT and abstract.lower() != "no abstract available."


def indexed_papers(papers: list[dict]) -> list[tuple[int, dict]]:
    """Papers with their 1-based citation index, the same numbering the app uses."""
    return list(enumerate(papers, start=1))


def split_papers_by_abstract(papers: list[dict]) -> tuple[list[tuple[int, dict]], list[tuple[int, dict]]]:
    """Split into (papers with an abstract, papers without one), keeping indices."""
    with_abstract: list[tuple[int, dict]] = []
    without_abstract: list[tuple[int, dict]] = []
    for index, paper in indexed_papers(papers):
        (with_abstract if has_abstract(paper) else without_abstract).append((index, paper))
    return with_abstract, without_abstract


def _split_sentences(text: str) -> list[str]:
    """Split abstract text into sentences, keeping each sentence intact."""
    sentences: list[str] = []
    for chunk in SENTENCE_SPLIT_RE.split(" ".join((text or "").split())):
        sentence = chunk.strip()
        if len(sentence.split()) >= 6:
            sentences.append(sentence)
    return sentences


def _content_words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9][a-z0-9\-']*", (text or "").lower())
    return {w for w in words if len(w) > 2 and w not in GENERIC_TERMS}


def _cue_score(sentence: str, cues: tuple[str, ...]) -> int:
    lowered = sentence.lower()
    return sum(1 for cue in cues if cue in lowered)


def _pick_sentence(
    sentences: list[str],
    used: set[str],
    cues: tuple[str, ...],
    topic_terms: set[str],
) -> str | None:
    """Choose the unused sentence that best matches a field's cue phrases."""
    best: tuple[float, str] | None = None
    for position, sentence in enumerate(sentences):
        if sentence in used:
            continue
        cue_hits = _cue_score(sentence, cues)
        topic_hits = len(_content_words(sentence) & topic_terms)
        # Cue phrases first, then topical overlap, then earlier position.
        score = cue_hits * 2.0 + topic_hits * 0.5 - position * 0.05
        if cue_hits == 0 and topic_hits == 0:
            continue
        if best is None or score > best[0]:
            best = (score, sentence)
    return best[1] if best else None


def _first_sentence_with(sentences: list[str], cues: tuple[str, ...]) -> str | None:
    for sentence in sentences:
        if _cue_score(sentence, cues) > 0:
            return sentence
    return None


def _theme_label(terms: list[str]) -> str:
    """Turn a cluster's keywords into a heading that is never a single bare word."""
    pretty = [term.replace("-", " ") for term in terms if term]
    if not pretty:
        return "Recurring topic"
    if len(pretty) == 1:
        return f"{pretty[0].capitalize()} studies"
    if len(pretty) == 2:
        return f"{pretty[0].capitalize()} and {pretty[1]}"
    return f"{pretty[0].capitalize()}, {pretty[1]} and {pretty[2]}"


def _theme_terms(
    primary: str,
    supporting: list[int],
    docs: dict[int, set[str]],
    exclude: frozenset[str] | set[str] = frozenset(),
) -> list[str]:
    """The primary keyword plus up to two more that the supporting papers share.

    Terms already used by an earlier theme are skipped, so the headings describe
    different corners of the corpus instead of repeating the same three words.
    """
    counts: Counter[str] = Counter()
    for index in supporting:
        for term in docs.get(index, set()):
            counts[term] += 1
    def shared_terms(minimum: int) -> list[str]:
        found = [
            (term, count)
            for term, count in counts.items()
            if term != primary and term not in exclude and count >= minimum and len(term) >= 4
        ]
        found.sort(key=lambda item: (-item[1], item[0]))
        return [term for term, _ in found]

    terms = [primary] + shared_terms(min(2, max(1, len(supporting))))[:2]
    if len(terms) < 2:
        # Keep the heading a phrase even when only one keyword is shared by two
        # or more of the supporting papers.
        terms = [primary] + shared_terms(1)[:1]
    return terms[:3]


def _short_title(title: str, limit: int = 70) -> str:
    clean = " ".join((title or "Untitled").split())
    return clean if len(clean) <= limit else clean[: limit - 1].rstrip() + "..."


def build_extractive_analysis(topic: str, papers: list[dict]) -> dict:
    """Build the same analysis structure Gemini returns, from abstract sentences.

    Keys match ``gemini_service.analyze_papers`` so the UI, the exporter and the
    verification step work unchanged for both modes.
    """
    if not papers:
        return {"paper_summaries": [], "common_themes": [], "research_gaps": [], "mode": MODE_EXTRACTIVE}

    topic_terms = _content_words(topic)
    summaries: list[dict] = []
    for index, paper in indexed_papers(papers):
        sentences = _split_sentences(str(paper.get("abstract") or "")) if has_abstract(paper) else []
        used: set[str] = set()
        fields: dict[str, str] = {}
        for field in ("objective", "methodology", "key_findings", "limitations"):
            picked = _pick_sentence(sentences, used, CUE_SETS[field], topic_terms)
            if picked is None and field == "limitations":
                # A sentence can carry both a finding and a limitation, so let the
                # limitations field quote one a previous field already used rather
                # than reporting "not stated" when the abstract does state it.
                picked = _pick_sentence(sentences, set(), CUE_SETS[field], topic_terms)
            fields[field] = picked or NOT_STATED[field]
            if picked:
                used.add(picked)
        summaries.append(
            {
                "paper_index": index,
                "title": str(paper.get("title") or "Untitled Paper"),
                "objective": fields["objective"],
                "methodology": fields["methodology"],
                "key_findings": fields["key_findings"],
                "limitations": fields["limitations"],
                "extractive": True,
            }
        )

    return {
        "paper_summaries": summaries,
        "common_themes": _build_themes(papers),
        "research_gaps": _build_gaps(papers, summaries),
        "mode": MODE_EXTRACTIVE,
    }


def _build_themes(papers: list[dict], max_themes: int = 3) -> list[dict]:
    """Name recurring topics from term overlap, then quote the sentences behind them."""
    with_abstract, _ = split_papers_by_abstract(papers)
    if len(with_abstract) < 2:
        return []

    docs = {
        index: _content_words(str(paper.get("abstract") or ""))
        for index, paper in with_abstract
    }
    n_docs = len(docs)
    document_freq = Counter(term for tokens in docs.values() for term in tokens)

    candidates: list[tuple[float, str, list[int]]] = []
    for term, count in document_freq.items():
        if count < 2 or count > max(2, int(0.75 * n_docs)) or len(term) < 4:
            continue
        supporting = [index for index, tokens in docs.items() if term in tokens]
        # Prefer terms that several papers share but that are not in almost all of them.
        specificity = count * (1.0 - count / n_docs)
        candidates.append((specificity, term, supporting))
    candidates.sort(key=lambda item: (-item[0], item[1]))

    chosen: list[tuple[str, list[int], list[str]]] = []
    used_terms: set[str] = set()
    for _, term, supporting in candidates:
        if len(chosen) >= max_themes:
            break
        if term in used_terms:
            continue
        overlap = any(
            len(set(supporting) & set(existing)) / max(1, len(set(supporting) | set(existing))) > 0.7
            for _, existing, _terms in chosen
        )
        if overlap:
            continue
        terms = _theme_terms(term, supporting, docs, exclude=used_terms)
        used_terms.update(terms)
        chosen.append((term, supporting, terms))

    themes: list[dict] = []
    for term, supporting, terms in chosen:
        quotes: list[str] = []
        for index in supporting[:2]:
            sentences = _split_sentences(str(dict(with_abstract)[index].get("abstract") or ""))
            quoted = next((s for s in sentences if term in s.lower()), None)
            if quoted:
                quotes.append(f"[{index}] {quoted}")
        if not quotes:
            continue
        themes.append(
            {
                "theme": _theme_label(terms),
                "keywords": terms,
                "description": " ".join(quotes),
                "supporting_papers": supporting[:5],
                "extractive": True,
            }
        )
    return themes


def _build_gaps(papers: list[dict], summaries: list[dict], max_gaps: int = 3) -> list[dict]:
    """Quote the limitation and future-work sentences the abstracts actually state."""
    with_abstract, _ = split_papers_by_abstract(papers)
    gaps: list[dict] = []
    for index, paper in with_abstract:
        sentences = _split_sentences(str(paper.get("abstract") or ""))
        limitation = _first_sentence_with(sentences, CUE_SETS["limitations"])
        if not limitation:
            continue
        future = _first_sentence_with(sentences, FUTURE_CUES)
        gaps.append(
            {
                "gap": f"Limitation stated in [{index}]: {_short_title(str(paper.get('title') or ''), 55)}",
                "explanation": f"[{index}] {limitation}",
                "future_direction": f"[{index}] {future}" if future else NOT_STATED["future_direction"],
                "extractive": True,
            }
        )
        if len(gaps) >= max_gaps:
            break

    if not gaps:
        gaps.append(
            {
                "gap": "No limitation statements in the retrieved abstracts",
                "explanation": (
                    "*Note:* none of the retrieved abstracts states a limitation, so this mode "
                    "reports that instead of inventing a gap."
                ),
                "future_direction": NOT_STATED["future_direction"],
                "extractive": True,
            }
        )
    return gaps


def _quotes(papers: list[dict], field: str, limit: int = 2) -> list[str]:
    """Pull the summary sentence for one field from the first few papers."""
    lines: list[str] = []
    for index, paper in indexed_papers(papers):
        sentences = _split_sentences(str(paper.get("abstract") or "")) if has_abstract(paper) else []
        if not sentences:
            continue
        picked = _pick_sentence(sentences, set(), CUE_SETS[field], set())
        if picked:
            lines.append(f"[{index}] {picked}")
        if len(lines) >= limit:
            break
    return lines


def build_extractive_survey(
    topic: str,
    papers: list[dict],
    analysis: dict | None = None,
    survey_style: str = "Academic Survey",
) -> str:
    """Assemble a Markdown survey whose every sentence is quoted from an abstract."""
    clean_topic = topic.strip() or "the retrieved literature"
    if not papers:
        return (
            "## Abstract\n\n"
            "*Note:* no papers were retrieved, so there is nothing to survey. "
            "Broaden the topic or the year filter and search again.\n"
        )

    analysis = analysis or build_extractive_analysis(topic, papers)
    with_abstract, without_abstract = split_papers_by_abstract(papers)
    themes = analysis.get("common_themes") or []
    gaps = analysis.get("research_gaps") or []

    lines: list[str] = []
    lines.append("## Abstract")
    abstract_quotes = _quotes(papers, "key_findings", limit=3)
    if abstract_quotes:
        lines.append(" ".join(abstract_quotes))
    else:
        lines.append("*Note:* none of the retrieved abstracts states a finding to quote.")
    lines.append("")

    lines.append("## 1. Introduction and Scope")
    intro_quotes = _quotes(papers, "objective", limit=3)
    if intro_quotes:
        lines.append(" ".join(intro_quotes))
    else:
        lines.append("*Note:* none of the retrieved abstracts states an objective to quote.")
    lines.append("")
    lines.append(
        f"*Note:* extractive mode keeps the {survey_style} structure but cannot re-style prose; "
        "sentences below are quoted from the abstracts and cited by paper number."
    )
    lines.append("")

    lines.append("## 2. Thematic Synthesis of Reviewed Literature")
    if not themes:
        lines.append("*Note:* no theme is shared by two or more abstracts in this set.")
    for position, theme in enumerate(themes, start=1):
        lines.append(f"### 2.{position} {theme.get('theme', 'Theme')}")
        paper_refs = " ".join(f"[{index}]" for index in theme.get("supporting_papers") or [])
        if paper_refs:
            lines.append(f"*Papers:* {paper_refs}")
            lines.append("")
        lines.append(str(theme.get("description") or "").strip())
        lines.append("")

    lines.append("## 3. Comparative Summary Table")
    lines.append("| Ref | Title | Year | Venue | Key finding (quoted) |")
    lines.append("| :--- | :--- | :--- | :--- | :--- |")
    summaries = {item.get("paper_index"): item for item in analysis.get("paper_summaries") or []}
    for index, paper in indexed_papers(papers):
        summary = summaries.get(index, {})
        finding = str(summary.get("key_findings") or NOT_STATED["key_findings"])
        if finding == NOT_STATED["key_findings"]:
            finding = "No abstract, so no finding to quote."
        year = paper.get("year")
        year_text = str(int(year)) if year not in (None, "") and str(year).isdigit() else "n.d."
        cells = [
            f"[{index}]",
            _short_title(str(paper.get("title") or "Untitled Paper"), 80).replace("|", "/"),
            year_text,
            str(paper.get("venue") or "Unknown Venue").replace("|", "/"),
            finding.replace("|", "/"),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## 4. Common Trends and Research Gaps")
    if not gaps:
        lines.append("*Note:* no gap statements were extracted from these abstracts.")
    for gap in gaps:
        explanation = str(gap.get("explanation") or "").strip()
        if explanation.startswith("*Note"):
            lines.append(explanation)
        else:
            lines.append(f"- **{gap.get('gap', 'Gap')}** {explanation}")
    lines.append("")

    lines.append("## 5. Future Research Directions")
    future_lines = [
        str(gap.get("future_direction") or "").strip()
        for gap in gaps
        if str(gap.get("future_direction") or "").strip() not in ("", NOT_STATED["future_direction"])
    ]
    if future_lines:
        for line in future_lines:
            lines.append(f"- {line}")
    else:
        lines.append("*Note:* none of the retrieved abstracts states future work.")
    lines.append("")

    lines.append("## 6. Conclusion")
    conclusion_quotes = _quotes(papers, "key_findings", limit=2)
    if conclusion_quotes:
        lines.append(" ".join(conclusion_quotes))
    else:
        lines.append("*Note:* no concluding statement could be quoted from the abstracts.")
    lines.append("")

    if without_abstract:
        missing = ", ".join(f"[{index}]" for index, _ in without_abstract)
        lines.append(
            f"*Note:* {len(without_abstract)} retrieved paper(s) have no abstract and are listed "
            f"in the table without quoted findings: {missing}."
        )
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def answer_extractive_question(
    topic: str,
    papers: list[dict],
    question: str,
    paper_indices: list[int] | None = None,
    top_k: int = 2,
) -> str:
    """Answer a question with quoted abstract sentences from the best matching papers."""
    if not papers:
        return "No papers are selected, so there is nothing to quote."

    ranked = rank_papers_for_question(question, papers, top_k=min(top_k, len(papers)))
    question_terms = _content_words(question)
    answers: list[str] = []
    for rank_position, (local_index, paper, score) in enumerate(ranked):
        if not has_abstract(paper):
            continue
        original_index = (
            paper_indices[local_index - 1]
            if paper_indices and 0 <= local_index - 1 < len(paper_indices)
            else local_index
        )
        sentences = _split_sentences(str(paper.get("abstract") or ""))
        best = None
        best_score = 0
        for sentence in sentences:
            hits = len(_content_words(sentence) & question_terms)
            if hits > best_score:
                best, best_score = sentence, hits
        if best:
            answers.append(f"According to [{original_index}], {best} [{original_index}]")
        if len(answers) >= top_k:
            break

    if not answers:
        return (
            "*Note:* the selected abstracts do not contain a sentence that answers this "
            "question, so extractive mode does not guess one."
        )
    return " ".join(answers)
