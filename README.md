# AI Research Literature Survey Generator

> **Submission Links & Team Info (fill before submitting):**
> - **Team Members:** `<Add member names / student IDs here>`
> - **GitHub Repository:** `<Add GitHub repository URL here>`
> - **Live Deployment URL:** `<Add Streamlit Community Cloud URL here>`
> - **Demo Video URL:** `<Add screen-recording / YouTube / Drive link here>`

## Problem Statement & Overview

Academic literature reviews require searching multiple scholarly databases, filtering noisy results, identifying recurring research themes, spotting unresolved gaps, and compiling properly cited reports—a process that typically takes days of manual effort.

The **AI Research Literature Survey Generator** is a hybrid **Machine Learning + LLM** Streamlit web application that streamlines this end-to-end workflow. It retrieves papers from **OpenAlex** and **arXiv**, cleans and deduplicates metadata with **Pandas**, applies **local `scikit-learn` NLP models** (TF-IDF, cosine similarity, K-Means, and LSA/`TruncatedSVD`) for relevance scoring, unsupervised topic clustering, and semantic Q&A retrieval, and uses the **Google Gemini API** (`google-genai`) to generate structured paper summaries, research-gap analyses, grounded Q&A responses, and exportable multi-format academic surveys.

## Features

- **Multi-Source Academic Search:** Retrieve papers from **OpenAlex**, **arXiv**, or both combined, with configurable paper count (`5–30`), OpenAlex sort order (`Relevance`, `Citations`, `Newest`), and publication year range filtering (`2000–2026`).
- **Local ML/NLP Pipeline (`scikit-learn`):**
  - **Semantic Topic Relevance Scoring:** Fits a unigram/bigram TF-IDF model over retrieved titles and abstracts and computes cosine similarity against the search topic (`Topic match` progress bar & `Top 5 relevant` selection).
  - **Unsupervised Topic Clustering & LSA Projection:** Groups papers into `k` clusters via K-Means, extracts top representative TF-IDF keywords per cluster, computes the **Silhouette Score**, and projects documents into 2D via `TruncatedSVD` (Latent Semantic Analysis) for interactive Altair scatter visualization.
  - **Hybrid RAG Retrieval for Q&A:** Ranks selected papers against each follow-up question via TF-IDF cosine similarity and passes the top-$k$ matches (preserving original `[1]..[N]` citation indices) into Gemini.
- **No-Key Extractive Mode:** If no Gemini key is configured, or the Gemini call fails or is rate limited, the app falls back to an extractive engine (`src/local_survey.py`) that builds the per-paper summaries, themes, gaps and survey out of sentences lifted from the retrieved abstracts, each keeping its `[n]` citation. The UI labels which engine produced the output and says why it fell back.
- **Claim Verification:** `src/claim_verification.py` checks every sentence, bullet and table row of the analysis and the survey against the retrieved corpus. A claim counts as supported only when it cites a paper that was retrieved and its wording and figures appear in that paper's abstract or metadata. Unsupported claims are flagged in the UI, listed with the reason, counted in one line (`52 claims, 20 unsupported`) and appended to the exported report.
- **Retrieval Evaluation:** `src/retrieval_eval.py` scores the app's own TF-IDF retriever against a fixed corpus of 32 arXiv abstracts and 10 hand-labelled queries (`eval/retrieval_queries.json`), reporting **precision@5** and **recall@5** in the app and in the exported report.
- **Offline Demo Mode:** One-click sample dataset (`src/demo_data.py`) and pre-generated survey in the sidebar so the full UI (including live local ML scoring, clustering, and TF-IDF Q&A ranking) can be demonstrated without internet or API keys.
- **Interactive Paper Selection & Analytics (Pandas + Streamlit):** Deduplicate and inspect retrieved papers in `st.data_editor`, toggle included papers, and view KPI metrics, publication year trends, top venues, citation leaders, and ML cluster plots.
- **AI Summarization & Gap Analysis (Gemini):** Generate structured per-paper summaries (objective, methodology, key findings, limitations), common themes, and open research gaps.
- **Structured Survey & Multi-Format Export:** Compile a complete academic literature survey with formatted references and download as:
  - Microsoft Word (`.docx`)
  - Markdown (`.md`)
  - Printable HTML report (`.html`, ready for browser Print-to-PDF)
  - BibTeX references (`.bib`)
  - Paper dataset (`.csv`)

## Technology Stack

- **Frontend / Web App:** Streamlit (`>=1.50.0`), Altair (bundled interactive charts), custom light theme (`.streamlit/config.toml`)
- **Data Processing:** Pandas (`>=2.2.0`), NumPy (`>=1.26.0`)
- **Local Machine Learning / NLP:** `scikit-learn` (`>=1.4.0`) — `TfidfVectorizer`, `cosine_similarity`, `KMeans`, `TruncatedSVD`, `silhouette_score`
- **Hosted LLM API:** Google Gemini API via `google-genai` (`>=1.0.0`) (`gemini-2.5-flash`, `gemini-2.5-pro`)
- **Academic APIs & HTTP:** `requests` (`>=2.31.0`), `xml.etree.ElementTree` (Python stdlib)
- **Export & Configuration:** `python-docx` (`>=1.1.0`) with pure-stdlib OpenXML zip fallback, `python-dotenv` (`>=1.0.0`)

## System Architecture & Main Workflow

```mermaid
flowchart TD
    U["User (Streamlit UI - app.py)"] -->|"1. Topic & Filters"| Cache["15-min Cache (cached_search_papers)"]
    Cache -->|"REST JSON"| OA["OpenAlex Works API (openalex_client.py)"]
    Cache -->|"Atom XML"| AX["arXiv API (arxiv_client.py)"]
    OA -->|"Inverted Index -> Plain Text"| Proc["Pandas Processor (paper_processor.py)"]
    AX -->|"XML Parse & Year Filter"| Proc
    Demo["Offline Demo Data (demo_data.py)"] --> Proc
    Proc -->|"Deduplicated Corpus"| ML["Local ML Engine (ml_engine.py)"]
    ML -->|"TF-IDF Topic Match"| Table["Interactive Paper Editor & KPIs"]
    ML -->|"K-Means + LSA + Silhouette"| Charts["Analytics & Cluster Scatter Plot"]
    Table -->|"Selected Papers"| AI["Gemini Service (gemini_service.py)"]
    ML -->|"Top-k TF-IDF Q&A Retrieval"| AI
    AI -->|"Stage 1 JSON: Summaries, Themes, Gaps"| Survey["Stage 2: Survey & Grounded Q&A"]
    Survey --> Export["Report Exporter (report_exporter.py)"]
    Export --> Files["Downloads (.docx, .md, .html, .bib, .csv)"]
```

**Main Workflow:**
1. **Retrieve & Preprocess:** User enters a topic and filters in the sidebar; OpenAlex and/or arXiv APIs are queried (cached for 15 minutes), abstracts are reconstructed/cleaned, and papers are normalized and deduplicated by title.
2. **Score & Cluster (Local ML):** `ml_engine.py` vectorizes titles + abstracts with TF-IDF (`ngram_range=(1, 2)`), scores relevance against the query, and clusters the corpus with K-Means + 2D LSA (`TruncatedSVD`).
3. **Curate & Explore:** User filters papers in `st.data_editor` (`Select all`, `Top 5 relevant`, `Top 5 cited`, `Clear`) and inspects year trends, top venues, and the cluster scatter plot.
4. **Analyze & Synthesize (Gemini):** Stage 1 extracts strict JSON (`paper_summaries`, `common_themes`, `research_gaps` at `temperature=0.2`); Stage 2 compiles a 6-section Markdown survey with inline `[1]` citations.
5. **Grounded Q&A & Export:** User asks follow-up questions ranked locally via TF-IDF before Gemini synthesis, or downloads `.docx`, `.md`, `.html`, `.bib`, and `.csv` deliverables.

## Dataset Sources, Preprocessing & Model Licenses

### 1. Dataset Sources & Data Licenses

| Source | Endpoint / Location | Data Used | License / Terms |
| :--- | :--- | :--- | :--- |
| **OpenAlex Works API** | `https://api.openalex.org/works` | Titles, authors, publication years, citation counts, venues, DOIs, inverted-index abstracts | **CC0 1.0 Public Domain Dedication** (OpenAlex metadata) |
| **arXiv Atom API** | `https://export.arxiv.org/api/query` | Preprint titles, authors, publication dates, primary categories, abstracts, arXiv URLs | **arXiv API Terms of Use**; metadata under CC0 / respective arXiv author licenses |
| **Offline Demo Dataset** | `src/demo_data.py` | 5 curated clinical-LLM paper records (2023–2025) & pre-computed outputs | Included in project repository for offline lab demonstration |

### 2. Preprocessing Steps

1. **Abstract Reconstruction & Cleaning:** Rebuilds plain-text abstracts from OpenAlex's `abstract_inverted_index` word-position dictionary (`reconstruct_abstract`); collapses Atom XML whitespace and newlines in arXiv abstracts (`_clean_text`).
2. **Schema Normalization & Type Coercion:** Standardizes fields across sources, caps author lists at 5 authors + `et al.`, coerces `year` to nullable `Int64` and `citations` to `int`, and converts missing nested metadata to safe defaults.
3. **Title Deduplication:** Normalizes titles (`strip().lower()`) and drops duplicate papers while preserving search rank (`keep="first"`).
4. **NLP Feature Engineering:** Combines `title + abstract`, removes English stop words, extracts unigrams and bigrams (`TfidfVectorizer(max_features=1500)`), and L2-normalizes vectors for cosine similarity and K-Means clustering.

### 3. AI/ML Models & Licenses

| Component | Model / Algorithm | Execution Mode | License / Terms |
| :--- | :--- | :--- | :--- |
| **Topic Relevance & Q&A Retrieval** | `TfidfVectorizer` (1–2 n-grams) + Cosine Similarity (`scikit-learn`) | Local CPU (in-process) | **BSD-3-Clause** (open-source, no external model weights) |
| **Topic Clustering & 2D Projection** | `KMeans` + `TruncatedSVD` (LSA) + `silhouette_score` (`scikit-learn`) | Local CPU (in-process) | **BSD-3-Clause** (open-source, no external model weights) |
| **Summarization, Gap Detection & Survey** | `gemini-2.5-flash` / `gemini-2.5-pro` via `google-genai` SDK | Hosted API (Google Gemini) | **Google Gemini API Terms of Service** (proprietary hosted model; SDK is Apache-2.0) |

### 4. API Dependencies & Expected Hosting Requirements

- **External APIs:** Google Gemini API (`GEMINI_API_KEY` required for live AI features), OpenAlex API (`OPENALEX_API_KEY` optional to avoid HTTP 429 rate limits), arXiv Export API (no key required).
- **Hosting & Runtime:** Python 3.10+ (tested on Python 3.14), stateless Streamlit web server, **CPU-only** (~250–500 MB RAM for 5–30 papers), outbound HTTPS (port 443) for live mode, zero database setup. Suitable for local execution or **Streamlit Community Cloud** (1 GB RAM tier).

## Evaluation Methodology, Results & Limitations

- **Automated Unit Testing (`tests/test_core.py`):** 41 `unittest` cases (**41/41 passing in 0.3s**), offline, no network. The original 12 cover OpenAlex inverted-index reconstruction and HTTP 429 handling, arXiv Atom XML parsing, Pandas deduplication/metrics/BibTeX/APA/CSV serialization, local ML relevance scoring/K-Means/LSA/Q&A index preservation, mocked Gemini JSON/Markdown/Q&A flows, and `.html`/`.docx` export integrity. The 29 new cases cover claim verification (supported, wrong citation, citation outside the corpus, fabricated figure, uncited match, uncited miss, table/heading/note handling, summary line, per-field flags), the extractive engine (schema parity with Gemini, every sentence cited, zero unsupported claims, paper without an abstract, empty corpus, Q&A), the retrieval evaluation (metric maths, perfect and empty retrievers, missing eval file, packaged set), and robustness (cross-source DOI/arXiv merge, missing abstract, one retry on HTTP 429, timeout message, invalid arXiv XML, clustering with no abstracts, rate-limit detection, report appendices).
- **Claim Verification Result (demo corpus, 5 papers):** the extractive survey produced **48 claims, 0 unsupported** by construction. The hand-written demo survey produced **52 claims, 20 unsupported (62% supported)** - the flagged ones are mostly framing sentences with no citation and a few inferences the abstracts do not state. That is the checker working, not a regression.
- **Retrieval Evaluation Result (`eval/retrieval_queries.json`, k=5):** **precision@5 0.50, recall@5 0.88** over 10 queries on 32 abstracts. Recall is high because the relevant papers usually land somewhere in the top five; precision is middling because the remaining slots are filled with lexically similar but off-topic papers. One query ("explainable AI for clinical decision support") scores **0.00**: the corpus writes "XAI" and the TF-IDF retriever does not match the abbreviation. These numbers are reported as measured.
- **Quantitative Clustering & Retrieval Validation (Demo Dataset):** On the 5 offline clinical-LLM demo papers (`DEMO_TOPIC = "Large Language Models in Clinical Diagnosis"`), local TF-IDF relevance scores ranged from `0.0109` to `0.2640`, K-Means (`k=2`) achieved a **Silhouette Score of `0.017`** (separating `Cluster 1: gpt, usmle` [2 papers] from `Cluster 2: language, clinical` [3 papers]), and TF-IDF Q&A retrieval ranked paper `[5]` #1 for `"radiology chest radiograph workflow"` and paper `[3]` #1 for `"retrieval augmented generation clinical guidelines"`.
- **Known Limitations:**
  - *Abstract-only scope:* OpenAlex and arXiv APIs provide abstracts and metadata rather than full PDF body text, so methodology details missing from abstracts are omitted.
  - *Small-sample clustering:* Silhouette scores on small corpora (`5–10` papers) are naturally low because narrow-topic abstracts share overlapping vocabulary.
  - *API rate limits & non-determinism:* Unauthenticated OpenAlex requests may hit HTTP 429; Gemini survey phrasing varies slightly across runs despite `temperature=0.2` in Stage 1 analysis.
  - *Verification is lexical:* the claim checker compares wording and figures, so it catches invented citations and invented numbers, but it cannot tell whether the underlying paper is correct, and a correct paraphrase using different vocabulary can be flagged as unsupported.
  - *Extractive prose reads like a quote collage:* no model means no rewriting, so the no-key survey stitches abstract sentences together instead of synthesizing them.

## What Is Verified and What Is Not

**Verified automatically, on every run:**
1. Every sentence, bullet and table row in the analysis and the survey is checked against the retrieved papers (`src/claim_verification.py`). It must cite a paper index that exists in the retrieved set, and its content words and figures must appear in that paper's abstract or metadata. The result is one summary line plus a reason for each unsupported claim.
2. The retriever is scored on a fixed, offline, hand-labelled query set, so its quality is a measured number rather than an impression (`src/retrieval_eval.py`, `eval/retrieval_queries.json`).
3. Duplicate papers from OpenAlex and arXiv are matched on DOI/arXiv id and title and merged rather than double-counted.
4. 41 unit tests run offline, including the mocked Gemini path, the extractive path, the verification rules and the evaluation maths.

**Not verified:**
1. **Scientific correctness.** The checker confirms that a sentence is grounded in the retrieved abstract, not that the abstract is right or that the survey's conclusions follow.
2. **Paraphrase equivalence.** Matching is lexical with crude suffix stripping. A faithful paraphrase in different words can be marked unsupported; a copy of abstract wording is always supported.
3. **Full text.** Only titles, metadata and abstracts are retrieved, so anything a paper states in its body is invisible to both the summary and the checker.
4. **The Gemini path itself.** This repository was tested with a mocked Gemini client, because no API key was available in the build environment. The fallback, the extractive engine and the verification logic are exercised for real.
5. **Retrieval quality at scale.** The evaluation corpus is 32 abstracts and 10 queries labelled by one annotator. It shows the retriever's behaviour, not its performance on a large benchmark.

## Project Structure

```text
ai-literature-survey-generator/
├── app.py                              # Main Streamlit application & UI orchestration
├── requirements.txt                    # Python dependencies
├── SUBMISSION_CHECKLIST.md             # Final submission tracker mapped to deliverables
├── .env.example                        # Environment variable template
├── .gitignore
├── .streamlit/
│   └── config.toml                     # Streamlit UI theme configuration
├── docs/
│   ├── TECHNICAL_REPORT.md             # Short academic technical report
│   └── PRESENTATION_AND_DEMO_SCRIPT.md # Slide deck outline & demo/video walkthrough script
├── src/
│   ├── __init__.py
│   ├── openalex_client.py              # OpenAlex API client & abstract reconstruction
│   ├── arxiv_client.py                 # arXiv Atom API client
│   ├── ml_engine.py                    # Local TF-IDF relevance, K-Means clustering, LSA, & Q&A ranking
│   ├── paper_processor.py              # Pandas processing, metrics, APA & BibTeX formatting
│   ├── gemini_service.py               # Gemini summarization, survey synthesis, & grounded Q&A
│   ├── report_exporter.py              # Word (.docx), Markdown, & printable HTML builders
│   ├── local_survey.py                 # No-key extractive summaries, themes, gaps & survey
│   ├── claim_verification.py           # Sentence-level grounding check against retrieved papers
│   ├── retrieval_eval.py               # precision@k / recall@k against a labelled query set
│   └── demo_data.py                    # Offline sample dataset for live presentations
├── eval/
│   └── retrieval_queries.json          # 32 cached abstracts + 10 hand-labelled queries
└── tests/
    └── test_core.py                    # Unit tests (local ML + mocked external APIs)
```

## Setup & Running Locally

### 1. Install dependencies

```powershell
C:\Users\acer\AppData\Local\Python\bin\python.exe -m pip install -r requirements.txt
```

### 2. Configure API keys (optional - the app runs without any)

With no key at all the app still runs end to end: search, analytics, clustering, the extractive survey, claim verification and the retrieval evaluation. Add a Gemini key only if you want model-written prose.

Copy `.env.example` to `.env` and add your **Gemini API key** (or paste it directly into the app sidebar):

- **Gemini API Key (optional - without it the app uses extractive mode):** [Google AI Studio](https://aistudio.google.com/apikey)
- **OpenAlex API Key (optional, recommended):** [OpenAlex](https://openalex.org/)

### 3. Launch the Streamlit app

```powershell
C:\Users\acer\AppData\Local\Python\bin\python.exe -m streamlit run app.py
```

### 4. Run unit tests

```powershell
C:\Users\acer\AppData\Local\Python\bin\python.exe -m unittest discover -s tests -v
```

## Deploying to Streamlit Community Cloud

1. Push this folder to a GitHub repository (`.gitignore` prevents `.env` from being uploaded).
2. Create a new app on [Streamlit Community Cloud](https://share.streamlit.io/) pointing to `app.py`.
3. Add `GEMINI_API_KEY` (and optionally `OPENALEX_API_KEY`) under **App Settings → Secrets**.
4. Open the deployed URL, test **Load offline sample demo** and a live search, and record the verified URL at the top of this README.

## Team Contributions & AI Coding Assistant Disclosure

> *Edit the table below with your actual team members and roles before final submission.*

| Team Member | Responsibilities / Modules Owned |
| :--- | :--- |
| `<Member 1 Name>` | `<e.g., Streamlit UI, OpenAlex/arXiv retrieval clients, Pandas analytics>` |
| `<Member 2 Name>` | `<e.g., Local ML engine (TF-IDF/K-Means/LSA), Gemini service, export & testing>` |

**AI Coding Assistant Disclosure:**
Portions of the application boilerplate, modular refactoring, unit test scaffolding, and technical documentation were drafted with assistance from an AI coding assistant (**Antigravity / Gemini**), and were reviewed, tested, and verified locally by the team.
