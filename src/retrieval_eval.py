"""Offline retrieval evaluation: precision@k and recall@k on a small labelled set.

The app ranks papers with TF-IDF cosine similarity, which is a lexical retriever:
it can only match the words that appear in a title or abstract. This module
measures how well that retriever does on a fixed corpus with hand-labelled
queries, so the claim "traceable references" rests on numbers instead of hope.

The numbers are reported as they come out. The set is small (about ten queries
against a few dozen abstracts, labelled by one person from titles and abstracts),
so treat them as indicative, not as a benchmark result.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from src.ml_engine import rank_papers_for_question

DEFAULT_EVAL_PATH = Path(__file__).resolve().parent.parent / "eval" / "retrieval_queries.json"
DEFAULT_K = 5


class RetrievalEvalError(Exception):
    """Raised when the evaluation set is missing or malformed."""


@dataclass
class EvalQueryResult:
    query: str
    relevant: list[str]
    retrieved: list[str]
    hits: int
    precision: float
    recall: float

    @property
    def missed(self) -> list[str]:
        return [paper_id for paper_id in self.relevant if paper_id not in self.retrieved]


@dataclass
class EvalReport:
    k: int
    corpus_size: int
    results: list[EvalQueryResult] = field(default_factory=list)
    source: str = ""

    @property
    def scored_queries(self) -> list[EvalQueryResult]:
        return [result for result in self.results if result.relevant]

    @property
    def precision(self) -> float:
        scored = self.scored_queries
        return sum(r.precision for r in scored) / len(scored) if scored else 0.0

    @property
    def recall(self) -> float:
        scored = self.scored_queries
        return sum(r.recall for r in scored) / len(scored) if scored else 0.0

    def summary_line(self) -> str:
        scored = len(self.scored_queries)
        if not scored:
            return f"No scored queries in {self.source or 'the evaluation set'}"
        return (
            f"precision@{self.k} {self.precision:.2f}, recall@{self.k} {self.recall:.2f} "
            f"over {scored} queries on {self.corpus_size} papers"
        )


def precision_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    """Share of the top-k slots that hold a relevant paper."""
    if k <= 0:
        return 0.0
    top = retrieved[:k]
    relevant_set = set(relevant)
    return len([paper_id for paper_id in top if paper_id in relevant_set]) / k


def recall_at_k(retrieved: list[str], relevant: list[str], k: int) -> float:
    """Share of the relevant papers that made it into the top k."""
    if not relevant:
        return 0.0
    top = set(retrieved[:k])
    return len([paper_id for paper_id in set(relevant) if paper_id in top]) / len(set(relevant))


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def tfidf_retriever(corpus: list[dict]):
    """The app's own retriever, wrapped as ``(query, k) -> paper ids``."""

    def retrieve(query: str, k: int) -> list[str]:
        if not corpus:
            return []
        ranked = rank_papers_for_question(query, corpus, top_k=max(1, min(k, len(corpus))))
        return _dedupe([str(paper.get("openalex_id") or f"paper-{local_index}") for local_index, paper, _ in ranked])

    return retrieve


def load_eval_set(path: str | Path | None = None) -> dict:
    """Read the evaluation JSON: a fixed corpus plus queries with expected ids."""
    eval_path = Path(path) if path else DEFAULT_EVAL_PATH
    if not eval_path.exists():
        raise RetrievalEvalError(
            f"Retrieval evaluation set not found at {eval_path}. "
            "Restore eval/retrieval_queries.json to run the evaluation."
        )
    try:
        payload = json.loads(eval_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RetrievalEvalError(f"{eval_path.name} is not valid JSON: {exc}") from exc

    if not payload.get("corpus") or not payload.get("queries"):
        raise RetrievalEvalError(f"{eval_path.name} needs a non-empty 'corpus' and 'queries' list.")
    return payload


def evaluate(
    corpus: list[dict],
    queries: list[dict],
    k: int = DEFAULT_K,
    retriever=None,
    source: str = "",
) -> EvalReport:
    """Score a retriever on the labelled queries."""
    retrieve = retriever or tfidf_retriever(corpus)
    report = EvalReport(k=k, corpus_size=len(corpus), source=source)
    for item in queries:
        query = str(item.get("query") or "").strip()
        if not query:
            continue
        relevant = _dedupe([str(paper_id) for paper_id in item.get("relevant") or []])
        retrieved = _dedupe([str(paper_id) for paper_id in retrieve(query, k)])
        hits = len([paper_id for paper_id in retrieved[:k] if paper_id in set(relevant)])
        report.results.append(
            EvalQueryResult(
                query=query,
                relevant=relevant,
                retrieved=retrieved[:k],
                hits=hits,
                precision=precision_at_k(retrieved, relevant, k),
                recall=recall_at_k(retrieved, relevant, k),
            )
        )
    return report


def run_retrieval_eval(path: str | Path | None = None, k: int | None = None) -> EvalReport:
    """Load the packaged evaluation set and score the app's retriever on it."""
    payload = load_eval_set(path)
    eval_k = int(k or payload.get("k") or DEFAULT_K)
    eval_path = Path(path) if path else DEFAULT_EVAL_PATH
    return evaluate(
        corpus=payload["corpus"],
        queries=payload["queries"],
        k=eval_k,
        source=eval_path.name,
    )


def format_eval_markdown(report: EvalReport) -> str:
    """Render the evaluation as a Markdown section for the exported report."""
    lines = [
        "## Appendix: Retrieval evaluation",
        "",
        (
            "The retriever under test is the app's own TF-IDF cosine ranking, scored against "
            f"a fixed corpus of {report.corpus_size} abstracts and hand-labelled queries "
            f"({len(report.scored_queries)} scored, single annotator)."
        ),
        "",
        f"**{report.summary_line()}**",
        "",
        f"| Query | Precision@{report.k} | Recall@{report.k} | Retrieved relevant | Relevant |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for result in report.results:
        if not result.relevant:
            continue
        lines.append(
            f"| {result.query} | {result.precision:.2f} | {result.recall:.2f} | "
            f"{result.hits} | {len(result.relevant)} |"
        )
    lines.append("")
    lines.append(
        "*Note:* these numbers measure lexical retrieval on a small labelled set. They are "
        "indicative of behaviour, not a benchmark result, and they are reported as measured."
    )
    return "\n".join(lines) + "\n"
