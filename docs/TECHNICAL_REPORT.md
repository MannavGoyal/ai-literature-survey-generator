# Technical Report: AI Research Literature Survey Generator

**Course / Lab:** `<Course Name & Lab Section>`  
**Date:** `2026-12-16`  
**Team Members:** `<Member 1 Name (ID)>`, `<Member 2 Name (ID)>`  
**GitHub Repository:** `<GitHub Repository URL>`  
**Live Application URL:** `<Streamlit Community Cloud URL>`

---

## 1. Problem Statement

Conducting an academic literature survey requires querying multiple publication repositories, deduplicating overlapping entries, screening abstracts for relevance, identifying thematic clusters and open research gaps, and formatting citations across multiple document formats. Standard chatbot interfaces only forward user prompts to an LLM without live scholarly retrieval, structured data preprocessing, or verifiable source grounding—making them prone to fabricated citations.

This project addresses that gap by building a **hybrid Machine Learning + LLM** web application that integrates multi-source scholarly APIs (**OpenAlex** and **arXiv**), local **scikit-learn** NLP/ML modeling, interactive **Pandas** analytics, grounded **Google Gemini** synthesis, and automated multi-format export.

---

## 2. System Architecture & Workflow

```mermaid
flowchart LR
    A["User Query & Filters (Streamlit UI)"] --> B["Cached Retrieval (OpenAlex + arXiv)"]
    B --> C["Preprocessing & Deduplication (Pandas)"]
    C --> D["Local ML Engine (TF-IDF, K-Means, LSA)"]
    D --> E["Interactive Curation & Cluster Analytics"]
    E --> F{"Synthesis mode"}
    F -->|"key works"| G["Stage 1: Structured JSON Analysis (Gemini)"]
    F -->|"no key / error / rate limit"| H["Extractive Engine (src/local_survey.py)"]
    G --> I["Stage 2: Literature Survey & Ranked Q&A"]
    H --> I
    I --> J["Claim Verification (src/claim_verification.py)"]
    D --> K["Retrieval Evaluation (src/retrieval_eval.py)"]
    J --> L["Export (.docx, .md, .html, .bib, .csv)"]
    K --> L
```

### Core Pipeline Stages
1. **Multi-Source Retrieval (`src/openalex_client.py`, `src/arxiv_client.py`):** Queries OpenAlex Works API (JSON) and arXiv Atom API (XML), cached for 15 minutes (`@st.cache_data(ttl="15m", max_entries=30)`).
2. **Preprocessing (`src/paper_processor.py`):** Reconstructs OpenAlex inverted-index abstracts into plain text, normalizes author/venue/year fields, and deduplicates overlapping papers by stripped lowercase title.
3. **Local ML Modeling (`src/ml_engine.py`):** Computes TF-IDF topic relevance scores (`0.0–1.0`), clusters papers with K-Means, computes the **Silhouette Score**, projects embeddings to 2D via `TruncatedSVD` (LSA), and ranks papers for each Q&A prompt.
4. **Two-Stage LLM Synthesis (`src/gemini_service.py`):**
   - *Stage 1 (`analyze_papers`):* Extracts structured JSON (`paper_summaries`, `common_themes`, `research_gaps`) at `temperature=0.2`.
   - *Stage 2 (`generate_literature_survey`, `answer_paper_question`):* Synthesizes a 6-section Markdown survey and answers follow-up questions grounded strictly in retrieved abstracts with inline `[1]` citations.
5. **Synthesis with a Fallback (`app.py`, `src/local_survey.py`):** the sidebar selects `Auto`, `Gemini only` or `Extractive only`. In `Auto`, a missing key, a rate limit or any Gemini error falls back to the extractive engine, which builds the same JSON analysis structure and the same six-section survey out of sentences lifted from the abstracts, each keeping its `[n]` citation. The UI shows which engine ran and why it fell back.
6. **Claim Verification (`src/claim_verification.py`):** every sentence, bullet and table row in the analysis and the survey is checked against the retrieved corpus. A claim is supported only when it cites a paper index present in the retrieved set and its content words and figures appear in that paper's abstract or metadata. Unsupported claims are flagged in the UI, listed with a reason, counted in one line, and appended to the export.
7. **Retrieval Evaluation (`src/retrieval_eval.py`):** scores the app's own TF-IDF retriever on a fixed corpus of 32 cached arXiv abstracts and 10 hand-labelled queries (`eval/retrieval_queries.json`), reporting precision@5 and recall@5 in the app and in the export.
8. **Multi-Format Export (`src/report_exporter.py`):** Builds Word (`.docx` via `python-docx` with pure-stdlib OpenXML zip fallback), Markdown (`.md`), printable HTML (`.html`), BibTeX (`.bib`), and CSV (`.csv`).

---

## 3. Datasets, Preprocessing & Model Licenses

| Asset | Source / Library | Usage | License / Terms |
| :--- | :--- | :--- | :--- |
| **OpenAlex Works** | `api.openalex.org/works` | Peer-reviewed & preprint metadata + inverted-index abstracts | CC0 1.0 Public Domain |
| **arXiv Atom Feed** | `export.arxiv.org/api/query` | Preprint metadata, categories, and abstracts | arXiv API Terms of Use |
| **Offline Demo Dataset** | `src/demo_data.py` | 5 clinical-LLM papers (2023–2025) for offline evaluation | Project repository asset |
| **Local ML Models** | `scikit-learn` (`TfidfVectorizer`, `KMeans`, `TruncatedSVD`) | Relevance scoring, clustering, LSA projection, Q&A ranking | BSD-3-Clause (local CPU) |
| **Retrieval Evaluation Set** | `eval/retrieval_queries.json` | 32 cached arXiv abstracts + 10 hand-labelled queries for precision@k / recall@k | arXiv metadata; labels authored for this project |
| **Hosted LLM** | `gemini-2.5-flash` / `gemini-2.5-pro` (`google-genai`) | Structured JSON extraction, survey synthesis, grounded Q&A | Google Gemini API Terms (Apache-2.0 SDK) |

**Preprocessing Pipeline:**
- **Text normalization:** Inverted-index position mapping for OpenAlex; whitespace collapsing for arXiv XML.
- **Type coercion & deduplication:** Nullable `Int64` years, integer citation counts, and case-insensitive title deduplication.
- **TF-IDF representation:** English stop-word removal, unigram + bigram features (`ngram_range=(1, 2)`), capped at `1500` features.

---

## 4. Evaluation Methodology, Test Examples & Results

### 4.1 Automated Unit & Integration Tests (`tests/test_core.py`)
All 12 unit tests run offline using `unittest.mock` to validate parsing, ML math, error handling, and document serialization without external network flakiness:

| Test Suite | Verified Behaviors | Outcome |
| :--- | :--- | :--- |
| `TestOpenAlexClient` | Inverted-index reconstruction, null nested fields, HTTP `429` error handling | 4 / 4 passed |
| `TestPaperProcessor` | Title deduplication, KPI metrics, relevance attachment, APA/BibTeX/CSV export | 2 / 2 passed |
| `TestMLEngine` | TF-IDF relevance ranking, K-Means + 2D LSA + Silhouette score, Q&A index preservation | 3 / 3 passed |
| `TestGeminiAndReportExporter` | Missing key guard, mocked JSON/survey/Q&A, arXiv XML parse, HTML & `.docx` zip output | 3 / 3 passed |
| `TestClaimVerification` | Supported claim, wrong citation, citation outside the corpus, fabricated figure, uncited match and miss, citation-range parsing, summary line, heading/note/table-header handling, per-field flags, report merging | 10 / 10 passed |
| `TestExtractiveSurvey` | Schema parity with the Gemini analysis, every claim cited, zero unsupported claims, paper without an abstract, empty corpus, extractive Q&A | 6 / 6 passed |
| `TestRetrievalEval` | precision@k / recall@k maths, perfect and empty retrievers, missing eval file, packaged set end to end | 4 / 4 passed |
| `TestRobustness` | Cross-source DOI/arXiv merge, missing abstract, one retry on HTTP `429`, timeout message, invalid arXiv XML, clustering without abstracts, rate-limit detection, report appendices | 8 / 8 passed |
| **Total** | `python -m unittest discover -s tests -v` | **41 / 41 passed (0.3s)** |

### 4.2 Quantitative ML Evaluation on Demo Corpus
Evaluated on the 5-paper demo dataset (`"Large Language Models in Clinical Diagnosis"`):
- **Topic Relevance Scores (`compute_topic_relevance`):** `[0.2640, 0.0275, 0.1829, 0.2454, 0.0109]` — Paper `[1]` (*"Large Language Models Encode Clinical Knowledge"*) scored highest (`0.2640`).
- **Q&A Retrieval (`rank_papers_for_question`):**
  - Query *"retrieval augmented generation clinical guidelines"* ranked Paper `[3]` (`Retrieval-Augmented Generation for Clinical Decision Support`) #1.
  - Query *"radiology chest radiograph workflow"* ranked Paper `[5]` (`Prospective Evaluation of Multimodal LLMs in Radiology Reporting`) #1.
- **Unsupervised Clustering (`cluster_papers`, `k=2`):**
  - **Cluster 1 (`gpt, usmle`):** 2 papers (keywords: `gpt`, `usmle`, `multimodal`, `llms`).
  - **Cluster 2 (`language, clinical`):** 3 papers (keywords: `language`, `clinical`, `models`, `language models`).
  - **Silhouette Score:** `0.017` (reflecting high lexical overlap across 5 narrow-domain clinical LLM papers).

### 4.3 Claim Verification Results

`src/claim_verification.py` was run over both synthesis paths on the 5-paper demo corpus:

| Text checked | Claims | Unsupported | Outcome |
| :--- | :--- | :--- | :--- |
| Extractive analysis + survey (no key) | 48 | 0 | Every sentence is quoted from an abstract, so verification passes by construction. |
| Hand-written demo analysis + survey | 52 | 20 | The flagged sentences are mostly framing statements with no citation ("This review examines five studies...") and inferences the abstracts do not state ("Evaluated on simulated vignettes rather than live electronic health record workflows"). |

Verification rules: a cited claim needs at least 30% of its content words in the cited abstract and 50% of its idf-weighted terms covered by it; a claim citing several papers is checked against those papers together at 35% / 60%; every figure in a claim must appear in the cited abstracts or metadata; a claim with no citation must clear the same bars against one paper and beat the runner-up by 0.08. Tokens pass through crude suffix stripping so "hallucination" and "hallucinated" match. The thresholds were set against a measured separation: paraphrases the abstracts do support land at 0.42-0.87 coverage, deliberately fabricated claims ("99.4% diagnostic accuracy on 50,000 ICU patients", "FDA approved for autonomous radiology") land at 0.18-0.42, and the figure check catches the fabricated numbers regardless of coverage.

### 4.4 Retrieval Evaluation Results

`src/retrieval_eval.py` scores the app's own TF-IDF cosine retriever on `eval/retrieval_queries.json` (32 arXiv abstracts, 10 queries, k=5):

| Metric | Value |
| :--- | :--- |
| Precision@5 | **0.50** |
| Recall@5 | **0.88** |
| Queries scored | 10 |
| Worst query | "explainable AI for clinical decision support" - 0.00 (the corpus writes "XAI"; lexical matching misses the abbreviation) |

The numbers are reported as measured. Recall is high because relevant papers usually land somewhere in the top five; precision is middling because the remaining slots fill with lexically similar but off-topic papers. This is the expected behaviour of a lexical retriever and the reason the report does not claim semantic retrieval.

### 4.5 What Is Verified and What Is Not

- **Verified:** every generated sentence is tied to a retrieved paper and its wording and figures are present there; duplicates across sources are merged on DOI/arXiv id and title; the retriever's precision and recall are measured on a fixed labelled set; 41 unit tests pass offline.
- **Not verified:** scientific correctness of the papers themselves; paraphrase equivalence (lexical matching can flag a faithful rewrite); full-text claims (only abstracts are retrieved); the live Gemini path (tested against a mocked client, no key available in the build environment); retrieval quality at benchmark scale (10 queries, single annotator).

---

## 5. Limitations & Future Work

1. **Abstract-Only Context:** Public metadata APIs provide abstracts rather than full-text PDFs; granular experimental tables inside paper bodies are not ingested.
2. **Lexical vs. Dense Embeddings:** TF-IDF is fast, transparent, and zero-GPU, but relies on lexical overlap rather than dense neural embeddings (future work: optional `sentence-transformers` backend).
3. **Small-Corpus Clustering:** K-Means on `5–10` closely related abstracts produces modest Silhouette separation; larger searches (`20–30` papers) yield cleaner clusters.
4. **API Quotas:** Unauthenticated OpenAlex queries share public rate limits, and Gemini requires a valid API key. A missing key, a rate limit or any Gemini error now degrades to extractive mode with a visible label instead of ending the run, and OpenAlex/arXiv are queried independently so one failing source returns partial results plus a warning.
5. **Lexical Verification:** the claim checker compares wording and figures. It catches invented citations and invented numbers; it cannot judge whether the underlying paper is right, and a correct paraphrase in different vocabulary can be flagged as unsupported.
6. **Extractive Prose Quality:** with no model, the survey is a collage of abstract sentences. Structure, citations and numbers are real; the writing is not synthesized.
7. **Evaluation Set Size:** 10 queries and 32 abstracts labelled by one annotator. The numbers show behaviour, not benchmark performance.

---

## 6. Deployment & Hosting Summary

- **Runtime:** Python 3.10+, CPU-only, ~250–500 MB RAM, stateless Streamlit server.
- **Deployment:** Run locally via `streamlit run app.py` or deploy to **Streamlit Community Cloud** with `GEMINI_API_KEY` configured in **App Settings → Secrets**.

---

## 7. Team Contributions & AI Assistant Disclosure

- `<Member 1 Name>`: `<List specific modules/tasks contributed>`
- `<Member 2 Name>`: `<List specific modules/tasks contributed>`
- **AI Coding Assistant Disclosure:** An AI coding assistant (**Antigravity / Gemini**) was used to assist with boilerplate code structuring, refactoring suggestions, unit test scaffolding, and documentation formatting. All generated code and outputs were reviewed, executed, and verified by the team.
