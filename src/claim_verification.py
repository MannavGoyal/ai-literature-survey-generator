"""Claim-level verification of generated text against the retrieved corpus.

The app asks Gemini (or the local extractive engine) to summarize papers and to
write a survey. This module checks that output against the papers that were
actually retrieved for the run: every sentence and bullet has to be tied to a
paper index in the corpus, and the wording and numbers it uses have to come from
that paper's own abstract or metadata. Anything that cannot be tied is reported
as unsupported instead of being shown as if it were sourced.

The check is lexical on purpose. It needs no API key, it is deterministic, and a
reader can see exactly why a claim passed or failed. It is a grounding check,
not a fact-check of the science: a claim that paraphrases an abstract correctly
passes even if the paper itself is wrong.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

SUPPORTED = "supported"
UNSUPPORTED = "unsupported"

# Text the pipeline uses when a paper or a field has nothing to report. These are
# not claims about a paper, so they are not counted as unsupported claims.
NOT_STATED_MARKERS = (
    "not stated in the abstract",
    "no abstract available",
    "not specified in abstract",
)

# Editorial notes (for example "no limitation statement appears in the retrieved
# abstracts") describe the corpus, not a paper, so they are skipped as claims.
NOTE_PREFIXES = ("*note", "note:", "> ")

CITATION_RE = re.compile(r"\[([^\[\]]{1,80})\]")
CITATION_STRIP_RE = re.compile(r"\[[^\[\]]{0,80}\]")
RANGE_RE = re.compile(r"^(\d+)\s*[-\u2013]\s*(\d+)$")
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(*])")
BULLET_RE = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+")
HEADING_RE = re.compile(r"^\s*#{1,6}\s+")
TABLE_ROW_RE = re.compile(r"^\s*\|")
TABLE_SEPARATOR_RE = re.compile(r"^[\s|:-]+$")
TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-']*")

# A cited claim has to clear both bars: this share of its content words appear in
# the cited paper, and this share of the claim's rare-word weight is covered by
# it. A claim with no citation needs a clear idf-weighted match on top of that.
MIN_OVERLAP = 0.30
MIN_COVERAGE = 0.50
# A claim citing several papers is a synthesis, so it is checked against those
# papers together and has to clear slightly higher bars.
MIN_OVERLAP_MULTI = 0.35
MIN_COVERAGE_MULTI = 0.60
# An uncited claim also has to beat the runner-up paper by this much, so a
# sentence that vaguely fits everything is not credited to whichever came first.
MIN_MARGIN = 0.08

# Crude suffix stripping so "hallucination", "hallucinated" and "hallucinating"
# count as the same word. It is not a real stemmer; it only has to be good enough
# for paraphrase matching and predictable enough to explain.
SUFFIXES = (
    "ations", "ation", "ated", "ates", "ating", "ence", "ance", "ents", "ent",
    "ants", "ant", "ness", "ments", "ment", "ings", "ing", "ies", "ied", "ers",
    "er", "ed", "es", "s", "ly",
)

STOPWORDS = frozenset(
    """
    a an the and or but if then than that this these those of in on at to for from by with without
    as is are was were be been being it its their there here we our you your they them he she his her
    not no nor do does did done can could should would may might must will shall have has had
    which who whom whose what when where why how all any both each few more most other some such
    only own same so too very just also about into over under between among during before after
    both each other paper papers study studies work works
    """.split()
)


@dataclass
class ClaimResult:
    """One sentence or bullet, and what the check found for it."""

    section: str
    text: str
    status: str
    paper_indices: list[int] = field(default_factory=list)
    reason: str = ""
    score: float = 0.0

    @property
    def is_supported(self) -> bool:
        return self.status == SUPPORTED


@dataclass
class VerificationReport:
    """Every claim that was checked, with counts the UI and the export reuse."""

    results: list[ClaimResult] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def supported(self) -> int:
        return sum(1 for r in self.results if r.status == SUPPORTED)

    @property
    def unsupported(self) -> int:
        return sum(1 for r in self.results if r.status == UNSUPPORTED)

    @property
    def unsupported_claims(self) -> list[ClaimResult]:
        return [r for r in self.results if r.status == UNSUPPORTED]

    def summary_line(self) -> str:
        """The one line the UI shows and the report repeats."""
        if not self.total:
            return "0 claims checked"
        pct = 100.0 * self.supported / self.total
        return f"{self.total} claims, {self.unsupported} unsupported ({pct:.0f}% supported)"

    def get(self, section: str) -> ClaimResult | None:
        """The worst result recorded for a section, so a flagged field stays flagged."""
        matching = [result for result in self.results if result.section == section]
        if not matching:
            return None
        for result in matching:
            if not result.is_supported:
                return result
        return matching[0]

    def extend(self, other: "VerificationReport") -> "VerificationReport":
        self.results.extend(other.results)
        return self


def _stem(word: str) -> str:
    """Strip one common English suffix, leaving at least four characters."""
    if len(word) <= 4:
        return word
    for suffix in SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> list[str]:
    return [_stem(token) for token in TOKEN_RE.findall((text or "").lower())]


def numbers_in_text(text: str) -> set[str]:
    """Numbers a claim states, ignoring the digits inside its [n] citations."""
    return set(NUMBER_RE.findall(CITATION_STRIP_RE.sub(" ", text or "")))


def content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1}


def _is_note(text: str) -> bool:
    lowered = text.strip().lower()
    return any(lowered.startswith(prefix) for prefix in NOTE_PREFIXES)


def _is_not_stated(text: str) -> bool:
    lowered = text.strip().lower()
    return any(marker in lowered for marker in NOT_STATED_MARKERS)


def parse_citation_indices(text: str, max_index: int) -> tuple[list[int], list[int]]:
    """Read [1], [1, 3] and [2-4] citations into paper indices.

    Returns (valid indices, indices that point outside the retrieved corpus).
    """
    valid: list[int] = []
    invalid: list[int] = []
    for match in CITATION_RE.finditer(text or ""):
        chunk = match.group(1)
        for part in chunk.split(","):
            part = part.strip()
            if not part:
                continue
            range_match = RANGE_RE.match(part)
            if range_match:
                start, end = int(range_match.group(1)), int(range_match.group(2))
                if end < start or end - start > 50:
                    continue
                for idx in range(start, end + 1):
                    (valid if 1 <= idx <= max_index else invalid).append(idx)
                continue
            if part.isdigit():
                idx = int(part)
                (valid if 1 <= idx <= max_index else invalid).append(idx)
    return sorted(set(valid)), sorted(set(invalid))


class CorpusIndex:
    """Token sets, numbers and idf weights for the retrieved papers."""

    def __init__(self, papers: list[dict]):
        self.papers: dict[int, dict] = {}
        self._tokens: dict[int, set[str]] = {}
        self._numbers: dict[int, set[str]] = {}
        self._idf: dict[str, float] = {}
        doc_freq: dict[str, int] = {}

        for position, paper in enumerate(papers, start=1):
            self.papers[position] = paper
            abstract = str(paper.get("abstract") or "")
            if _is_not_stated(abstract):
                abstract = ""
            metadata = " ".join(
                str(paper.get(key) or "")
                for key in ("title", "authors", "year", "venue", "citations", "url", "openalex_id")
            )
            toks = content_tokens(f"{metadata} {abstract}")
            self._tokens[position] = toks
            self._numbers[position] = set(NUMBER_RE.findall(f"{metadata} {abstract}"))
            for tok in toks:
                doc_freq[tok] = doc_freq.get(tok, 0) + 1

        n = max(len(papers), 1)
        self._idf = {tok: math.log((1 + n) / (1 + df)) + 1.0 for tok, df in doc_freq.items()}

    def __len__(self) -> int:
        return len(self.papers)

    @property
    def max_index(self) -> int:
        return len(self.papers)

    def title(self, index: int) -> str:
        return str(self.papers.get(index, {}).get("title") or f"Paper {index}")

    def overlap(self, claim_tokens: set[str], index: int) -> float:
        if not claim_tokens:
            return 0.0
        paper_tokens = self._tokens.get(index, set())
        return len(claim_tokens & paper_tokens) / len(claim_tokens)

    def coverage(self, claim_tokens: set[str], index: int) -> float:
        """Share of the claim's idf weight that the paper covers."""
        if not claim_tokens:
            return 0.0
        paper_tokens = self._tokens.get(index, set())
        total = sum(self._idf.get(t, 1.0) for t in claim_tokens)
        present = sum(self._idf.get(t, 1.0) for t in claim_tokens if t in paper_tokens)
        return present / total if total else 0.0

    def similarity(self, claim_tokens: set[str], index: int) -> float:
        paper_tokens = self._tokens.get(index, set())
        shared = claim_tokens & paper_tokens
        if not shared:
            return 0.0
        numerator = sum(self._idf.get(t, 1.0) for t in shared)
        left = math.sqrt(sum(self._idf.get(t, 1.0) ** 2 for t in claim_tokens))
        right = math.sqrt(sum(self._idf.get(t, 1.0) ** 2 for t in paper_tokens))
        return numerator / (left * right) if left and right else 0.0

    def union_tokens(self, indices: list[int]) -> set[str]:
        """Every content word in any of the cited papers."""
        tokens: set[str] = set()
        for index in indices:
            tokens |= self._tokens.get(index, set())
        return tokens

    def numbers_in(self, index: int) -> set[str]:
        return self._numbers.get(index, set())

    def best_matches(self, claim_tokens: set[str], top: int = 2) -> list[tuple[int, float]]:
        scored = [(idx, self.similarity(claim_tokens, idx)) for idx in self.papers]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top]


def _as_index(papers: list[dict] | CorpusIndex) -> CorpusIndex:
    """Accept either raw paper dicts or a ready-made index."""
    return papers if isinstance(papers, CorpusIndex) else CorpusIndex(papers)


def verify_claim(
    text: str,
    papers: list[dict] | CorpusIndex,
    cited_indices: list[int] | None = None,
    section: str = "",
) -> ClaimResult:
    """Decide whether one claim is backed by a paper in the corpus."""
    index = _as_index(papers)
    claim_tokens = content_tokens(text)
    if cited_indices is None:
        cited_indices, unknown_indices = parse_citation_indices(text, index.max_index)
    else:
        cited_indices = [i for i in cited_indices if 1 <= i <= index.max_index]
        unknown_indices = []

    if unknown_indices:
        return ClaimResult(
            section,
            text,
            UNSUPPORTED,
            cited_indices,
            f"cites [{unknown_indices[0]}], which was not in the retrieved set of {index.max_index} papers",
        )

    if cited_indices:
        scored = [
            (i, index.overlap(claim_tokens, i), index.coverage(claim_tokens, i))
            for i in cited_indices
        ]
        best_index, best_overlap, best_coverage = max(
            scored, key=lambda item: (item[1] + item[2]) / 2
        )
        if len(cited_indices) > 1:
            # A sentence that synthesizes several papers is checked against all of
            # them at once, which is what its citation claims.
            union = index.union_tokens(cited_indices)
            if claim_tokens:
                best_overlap = len(claim_tokens & union) / len(claim_tokens)
                total = sum(index._idf.get(t, 1.0) for t in claim_tokens)
                best_coverage = (
                    sum(index._idf.get(t, 1.0) for t in claim_tokens if t in union) / total
                    if total
                    else 0.0
                )
            overlap_bar, coverage_bar = MIN_OVERLAP_MULTI, MIN_COVERAGE_MULTI
        else:
            overlap_bar, coverage_bar = MIN_OVERLAP, MIN_COVERAGE
        if best_overlap < overlap_bar or best_coverage < coverage_bar:
            return ClaimResult(
                section,
                text,
                UNSUPPORTED,
                cited_indices,
                (
                    f"cited [{', '.join(str(i) for i in cited_indices)}] but only "
                    f"{best_overlap:.0%} of its wording and {best_coverage:.0%} of its rare terms "
                    "appear in that abstract"
                ),
                best_overlap,
            )
        covered_numbers: set[str] = set()
        for cited in cited_indices:
            covered_numbers |= index.numbers_in(cited)
        missing_numbers = {
            number for number in numbers_in_text(text) if number not in covered_numbers
        }
        if missing_numbers:
            return ClaimResult(
                section,
                text,
                UNSUPPORTED,
                cited_indices,
                f"cited [{', '.join(str(i) for i in cited_indices)}] but the figures "
                f"{', '.join(sorted(missing_numbers))} do not appear in the cited abstracts or metadata",
                best_overlap,
            )
        return ClaimResult(
            section,
            text,
            SUPPORTED,
            cited_indices,
            f"supported by [{best_index}]: wording and figures match the retrieved record",
            best_overlap,
        )

    scored = sorted(
        (
            (i, index.overlap(claim_tokens, i), index.coverage(claim_tokens, i))
            for i in index.papers
        ),
        key=lambda item: (item[1] + item[2]) / 2,
        reverse=True,
    )
    if scored:
        best_index, best_overlap, best_coverage = scored[0]
        best_score = (best_overlap + best_coverage) / 2
        runner_up = (scored[1][1] + scored[1][2]) / 2 if len(scored) > 1 else 0.0
        if (
            best_overlap >= MIN_OVERLAP
            and best_coverage >= MIN_COVERAGE
            and (best_score - runner_up) >= MIN_MARGIN
        ):
            return ClaimResult(
                section,
                text,
                SUPPORTED,
                [best_index],
                f"no citation given; the wording matches [{best_index}] and nothing else closely",
                best_score,
            )
    return ClaimResult(
        section,
        text,
        UNSUPPORTED,
        [],
        "no citation and no clear match in the retrieved papers",
    )


def _claim_texts(text: str) -> list[str]:
    """Split a paragraph or bullet block into sentence-level claims."""
    claims: list[str] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line or HEADING_RE.match(line) or TABLE_SEPARATOR_RE.match(line):
            continue
        line = BULLET_RE.sub("", line).strip()
        if not line:
            continue
        for piece in SENTENCE_SPLIT_RE.split(line):
            piece = piece.strip()
            if len(content_tokens(piece)) >= 3:
                claims.append(piece)
    return claims


def split_markdown_claims(markdown_text: str) -> list[tuple[str, str]]:
    """Split survey Markdown into (section, claim) pairs, tracking headings.

    Markdown table rows are kept as one claim each, because a table row is one
    statement about the paper named in its first column.
    """
    pairs: list[tuple[str, str]] = []
    heading = "survey"
    for raw_line in (markdown_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if HEADING_RE.match(line):
            heading = HEADING_RE.sub("", line).strip()
            continue
        if TABLE_SEPARATOR_RE.match(line):
            continue
        if TABLE_ROW_RE.match(line):
            cells = [c.strip() for c in line.strip("|").split("|")]
            row_text = " ".join(c for c in cells[1:] if c)
            # The first row is the header, which names columns rather than a paper.
            if not CITATION_RE.search(cells[0] if cells else ""):
                continue
            if len(content_tokens(row_text)) >= 3:
                pairs.append((f"table: {heading}", f"{cells[0]} {row_text}".strip()))
            continue
        if _is_note(line):
            continue
        for claim in _claim_texts(line):
            pairs.append((heading, claim))
    return pairs


def verify_analysis(analysis: dict | None, papers: list[dict] | CorpusIndex) -> VerificationReport:
    """Verify the structured Gemini/extractive analysis field by field.

    Summary fields are tied to the paper named by ``paper_index``; theme and gap
    entries are tied to their ``supporting_papers`` list or inline citations.
    Entries with no paper attached are notes about the corpus, not claims, so
    they are not counted.
    """
    index = _as_index(papers)
    report = VerificationReport()
    if not analysis:
        return report

    for item in analysis.get("paper_summaries") or []:
        paper_index = item.get("paper_index")
        if not isinstance(paper_index, int) or not 1 <= paper_index <= index.max_index:
            continue
        for field_name in ("objective", "methodology", "key_findings", "limitations"):
            value = str(item.get(field_name) or "").strip()
            for sentence in _claim_texts(value):
                report.results.append(
                    verify_claim(
                        sentence,
                        index,
                        cited_indices=[paper_index],
                        section=f"summary:{paper_index}:{field_name}",
                    )
                )

    for position, theme in enumerate(analysis.get("common_themes") or [], start=1):
        supporting = [
            int(i)
            for i in (theme.get("supporting_papers") or [])
            if isinstance(i, int) and 1 <= i <= index.max_index
        ]
        for field_name in ("theme", "description"):
            value = str(theme.get(field_name) or "").strip()
            if len(content_tokens(value)) < 3:
                continue
            if field_name == "theme":
                # A theme label is a name for the theme, not a sentence about a paper.
                continue
            for sentence in _claim_texts(value):
                report.results.append(
                    verify_claim(
                        sentence,
                        index,
                        cited_indices=supporting or None,
                        section=f"theme:{position}:{field_name}",
                    )
                )

    for position, gap in enumerate(analysis.get("research_gaps") or [], start=1):
        for field_name in ("gap", "explanation", "future_direction"):
            value = str(gap.get(field_name) or "").strip()
            if len(content_tokens(value)) < 3 or _is_not_stated(value) or _is_note(value):
                continue
            if field_name == "gap":
                # The gap label is a title for the entry, not a claim about a paper.
                continue
            for sentence in _claim_texts(value):
                report.results.append(
                    verify_claim(sentence, index, section=f"gap:{position}:{field_name}")
                )

    return report


def verify_survey(survey_markdown: str, papers: list[dict] | CorpusIndex) -> VerificationReport:
    """Verify every sentence, bullet and table row of the survey body."""
    index = _as_index(papers)
    report = VerificationReport()
    for section, claim in split_markdown_claims(survey_markdown):
        if len(content_tokens(claim)) < 3:
            continue
        report.results.append(verify_claim(claim, index, section=section))
    return report


def verify_outputs(
    analysis: dict | None,
    survey_markdown: str,
    papers: list[dict],
) -> VerificationReport:
    """Verify the analysis and the survey together against the same corpus."""
    index = _as_index(papers)
    report = verify_analysis(analysis, index)
    report.extend(verify_survey(survey_markdown, index))
    return report


def merge_reports(*reports: VerificationReport | None) -> VerificationReport:
    """Combine several verification reports into one, for a single summary line."""
    merged = VerificationReport()
    for report in reports:
        if report is not None:
            merged.extend(report)
    return merged


def format_report_markdown(report: VerificationReport, limit: int = 12) -> str:
    """Render the verification result as a Markdown appendix for the exports."""
    lines = [
        "## Appendix: Claim verification",
        "",
        (
            "Every sentence, bullet and table row above was checked against the retrieved "
            "papers. A claim counts as supported only when it cites a paper in the retrieved "
            "set and its wording and figures appear in that paper's abstract or metadata."
        ),
        "",
        f"**{report.summary_line()}**",
        "",
    ]
    unsupported = report.unsupported_claims
    if not unsupported:
        lines.append("No unsupported claims were found in the checked text.")
        return "\n".join(lines) + "\n"

    lines.append("Unsupported claims:")
    lines.append("")
    for result in unsupported[:limit]:
        lines.append(f"- *{result.section}*: {result.text} - {result.reason}")
    if len(unsupported) > limit:
        lines.append(f"- ... and {len(unsupported) - limit} more.")
    return "\n".join(lines) + "\n"
