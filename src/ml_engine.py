"""Local ML/NLP capabilities using scikit-learn (TF-IDF, cosine similarity, K-Means, LSA)."""

from __future__ import annotations

import os

# Avoid joblib's wmic physical-core lookup warning on newer Windows builds.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity


def _build_paper_corpus(papers: list[dict]) -> list[str]:
    """Combine title and abstract into clean text documents for vectorization."""
    docs: list[str] = []
    for paper in papers:
        title = str(paper.get("title") or "").strip()
        abstract = str(paper.get("abstract") or "").strip()
        if abstract == "No abstract available.":
            abstract = ""
        docs.append(f"{title}. {abstract}".strip())
    return docs


def _build_tfidf_matrix(docs: list[str]) -> tuple[TfidfVectorizer, object]:
    """Fit a TF-IDF vectorizer with sensible defaults for small paper sets."""
    non_empty = [d if d.strip() else "untitled" for d in docs]
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=1500,
    )
    try:
        matrix = vectorizer.fit_transform(non_empty)
    except ValueError:
        # Fallback if all tokens are stop words
        vectorizer = TfidfVectorizer(max_features=1500)
        try:
            matrix = vectorizer.fit_transform(non_empty)
        except ValueError:
            # Every document was empty after cleaning (for example papers whose
            # abstract is missing): fall back to one placeholder token so the
            # rest of the pipeline still runs instead of raising.
            vectorizer = TfidfVectorizer(max_features=1500)
            matrix = vectorizer.fit_transform(["untitled document"] * len(non_empty))
    return vectorizer, matrix


def compute_topic_relevance(papers: list[dict], topic: str) -> list[float]:
    """Score each paper (0.0–1.0) against the search topic using TF-IDF cosine similarity."""
    if not papers:
        return []
    clean_topic = topic.strip()
    if not clean_topic:
        return [0.0] * len(papers)

    docs = _build_paper_corpus(papers)
    vectorizer, doc_matrix = _build_tfidf_matrix(docs)
    query_vec = vectorizer.transform([clean_topic])
    sims = cosine_similarity(query_vec, doc_matrix).ravel()
    return [round(float(np.clip(score, 0.0, 1.0)), 4) for score in sims]


def rank_papers_for_question(
    question: str,
    papers: list[dict],
    top_k: int = 5,
) -> list[tuple[int, dict, float]]:
    """Retrieve and rank papers most relevant to a user Q&A question.

    Returns a list of (1-based paper_index, paper_dict, similarity_score) tuples
    ordered from highest to lowest similarity.
    """
    if not papers:
        return []
    clean_q = question.strip()
    if not clean_q:
        return [(idx, paper, 0.0) for idx, paper in enumerate(papers[:top_k], start=1)]

    docs = _build_paper_corpus(papers)
    vectorizer, doc_matrix = _build_tfidf_matrix(docs)
    query_vec = vectorizer.transform([clean_q])
    sims = cosine_similarity(query_vec, doc_matrix).ravel()

    ranked = [
        (idx, paper, round(float(np.clip(sims[idx - 1], 0.0, 1.0)), 4))
        for idx, paper in enumerate(papers, start=1)
    ]
    ranked.sort(key=lambda item: item[2], reverse=True)
    return ranked[: max(1, min(top_k, len(ranked)))]


def cluster_papers(papers: list[dict], n_clusters: int | None = None) -> dict:
    """Cluster papers using TF-IDF + K-Means and project to 2D via LSA (TruncatedSVD).

    Returns:
        dict with keys:
          - points_df: DataFrame with title, year, citations, cluster_id, cluster_label, x, y
          - clusters: list of dicts with cluster_id, label, paper_count, top_terms
          - silhouette: float | None (cluster separation metric when valid)
    """
    if not papers:
        return {
            "points_df": pd.DataFrame(
                columns=["title", "year", "citations", "cluster_id", "cluster_label", "x", "y"]
            ),
            "clusters": [],
            "silhouette": None,
        }

    n_docs = len(papers)
    docs = _build_paper_corpus(papers)
    vectorizer, tfidf_matrix = _build_tfidf_matrix(docs)
    feature_names = np.array(vectorizer.get_feature_names_out())

    if n_docs < 2 or tfidf_matrix.shape[1] == 0:
        labels = np.zeros(n_docs, dtype=int)
        k = 1
    else:
        default_k = min(4, max(2, round(np.sqrt(n_docs))))
        k = min(n_clusters or default_k, n_docs)
        k = max(1, k)
        if k == 1:
            labels = np.zeros(n_docs, dtype=int)
        else:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = km.fit_predict(tfidf_matrix)

    # Extract top keywords per cluster from cluster centroids.
    clusters_meta: list[dict] = []
    cluster_label_map: dict[int, str] = {}
    dense_matrix = tfidf_matrix.toarray()

    for cid in sorted(set(int(x) for x in labels)):
        member_idx = np.where(labels == cid)[0]
        centroid = dense_matrix[member_idx].mean(axis=0)
        top_indices = np.argsort(centroid)[::-1][:4]
        top_terms = [
            str(feature_names[i])
            for i in top_indices
            if i < len(feature_names) and centroid[i] > 0
        ]
        label = (
            f"Cluster {cid + 1}: {', '.join(top_terms[:2])}"
            if top_terms
            else f"Cluster {cid + 1}"
        )
        cluster_label_map[cid] = label
        clusters_meta.append(
            {
                "cluster_id": cid + 1,
                "label": label,
                "paper_count": int(len(member_idx)),
                "top_terms": top_terms,
            }
        )

    # 2D LSA projection for visualization.
    n_features = tfidf_matrix.shape[1]
    if n_docs >= 3 and n_features >= 2:
        svd = TruncatedSVD(n_components=2, random_state=42)
        coords = svd.fit_transform(tfidf_matrix)
    elif n_docs >= 2 and n_features >= 1:
        svd = TruncatedSVD(n_components=1, random_state=42)
        x_vals = svd.fit_transform(tfidf_matrix).ravel()
        y_vals = np.linspace(-0.2, 0.2, n_docs)
        coords = np.column_stack([x_vals, y_vals])
    else:
        coords = np.zeros((n_docs, 2), dtype=float)

    # Silhouette score requires 2 <= n_unique_labels < n_docs.
    unique_labels = len(set(int(x) for x in labels))
    sil_score: float | None = None
    if 2 <= unique_labels < n_docs:
        try:
            sil_score = round(float(silhouette_score(tfidf_matrix, labels)), 3)
        except Exception:
            sil_score = None

    rows: list[dict] = []
    for idx, paper in enumerate(papers):
        cid = int(labels[idx])
        rows.append(
            {
                "title": str(paper.get("title") or "Untitled"),
                "year": paper.get("year") if pd.notna(paper.get("year")) else "N/A",
                "citations": int(paper.get("citations") or 0),
                "cluster_id": cid + 1,
                "cluster_label": cluster_label_map[cid],
                "x": round(float(coords[idx, 0]), 4),
                "y": round(float(coords[idx, 1]), 4),
            }
        )

    return {
        "points_df": pd.DataFrame(rows),
        "clusters": clusters_meta,
        "silhouette": sil_score,
    }
