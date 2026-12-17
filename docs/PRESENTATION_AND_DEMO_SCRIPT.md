# Presentation Deck Outline & Demo Video Script

Use this outline for your project slides (8 slides) and your 2–3 minute demonstration / video recording.

---

## Part A: Presentation Slide Outline

### Slide 1 — Title & Problem Statement
- **Title:** AI Research Literature Survey Generator
- **Team Members:** `<Member Names & IDs>`
- **Problem:** Manual literature reviews across multiple databases are slow, repetitive, and prone to missed themes; plain LLM chat interfaces lack live scholarly retrieval and invent citations.
- **Goal:** Build a hybrid **ML + LLM** assistant that retrieves real papers, analyzes them locally with ML, synthesizes grounded surveys, and exports academic deliverables.

### Slide 2 — System Architecture (Hybrid Local ML + Hosted LLM)
- Insert the Mermaid diagram from `README.md` or `docs/TECHNICAL_REPORT.md`.
- Highlight separation of concerns:
  - **Retrieval:** `openalex_client.py` + `arxiv_client.py`
  - **Data & Local ML:** `paper_processor.py` + `ml_engine.py` (`scikit-learn`)
  - **Generative AI & Export:** `gemini_service.py` + `report_exporter.py`

### Slide 3 — Data Sources & Preprocessing
- **OpenAlex Works API** (CC0 1.0) + **arXiv Atom API** (Terms of Use) + **Offline Demo Mode**.
- Key preprocessing steps:
  - Reconstructing plain-text abstracts from OpenAlex inverted indices.
  - Author/venue normalization and nullable type coercion in Pandas.
  - Case-insensitive title deduplication.
  - English stop-word filtering & 1–2 n-gram TF-IDF vectorization.

### Slide 4 — Local Machine Learning Pipeline (`ml_engine.py`)
- **Topic Relevance Scoring:** TF-IDF cosine similarity (`0.0–1.0`) shown directly in the paper selection table.
- **Topic Clustering & Visualization:** K-Means clustering + 2D LSA (`TruncatedSVD`) scatter plot + **Silhouette Score** quality metric.
- **Hybrid RAG Retrieval:** Ranks papers locally by cosine similarity before each Q&A prompt while preserving original `[1]..[N]` citation numbers.

### Slide 5 — Two-Stage Gemini Synthesis & Grounded Q&A
- **Stage 1 (JSON Analysis, `temperature=0.2`):** Extracts structured per-paper summaries, cross-paper themes, and research gaps.
- **Stage 2 (Survey & Q&A):** Generates a 6-section survey (`Academic Survey`, `Executive Overview`, or `Methodology & Gap Focus`) with inline `[n]` citations.

### Slide 6 — Evaluation & Test Results
- **41 / 41 unit tests passing** in `0.3s` (`tests/test_core.py`): the original 12 plus 29 for claim verification, the extractive engine, the retrieval evaluation and the robustness paths.
- **Claim verification:** 48 claims / 0 unsupported on the extractive survey; 52 claims / 20 unsupported on the hand-written demo survey, each with a reason.
- **Retrieval evaluation:** precision@5 `0.50`, recall@5 `0.88` over 10 hand-labelled queries on 32 abstracts - reported as measured, including the query that scores zero.
- Demo corpus metrics: Topic relevance `[0.011 – 0.264]`, K-Means (`k=2`) Silhouette `0.017`, accurate top-1 retrieval for RAG and radiology Q&A queries.

### Slide 7 — Limitations & Hosting Requirements
- **Limitations:** Abstract-only scope (no PDF full text), lexical TF-IDF vs. dense embeddings, small-sample Silhouette sensitivity, API rate limits.
- **Hosting:** CPU-only, ~250–500 MB RAM, stateless Streamlit server (runs locally or on Streamlit Community Cloud).

### Slide 8 — Live Demo / Conclusion & Contributions
- Live app URL + GitHub repository link.
- Team member contributions & AI assistant disclosure.

---

## Part B: 2–3 Minute Demo / Video Recording Script

1. **0:00 – 0:25 | Intro & Search (`app.py` sidebar + search bar)**
   - *"Hi, we built the AI Research Literature Survey Generator—a hybrid scikit-learn and Gemini web app."*
   - Show the sidebar settings (OpenAlex / arXiv / Both, year filter, Gemini model, survey style).
   - Either run a live search (e.g., `"Large language models in clinical diagnosis"`) or click **Load offline sample demo** for guaranteed speed.

2. **0:25 – 0:55 | Tab 1: Papers & Selection**
   - Point out the top KPI cards (`Papers retrieved`, `Selected for survey`, `Total citations`, `Publication span`).
   - Highlight the **Topic match** column (computed locally via TF-IDF cosine similarity) and click **Top 5 relevant** or toggle checkboxes in `st.data_editor`.
   - Expand one paper card to show the reconstructed abstract and metadata.

3. **0:55 – 1:25 | Tab 2: Trends & Analytics + ML Clustering**
   - Show **Publications by year**, **Top publication venues**, and **Most cited papers**.
   - Scroll to **ML topic clustering (TF-IDF + K-Means + LSA)**, adjust the `Clusters (k)` slider, and hover over points in the interactive Altair 2D scatter plot while pointing out the **Silhouette score** and cluster keywords.

4. **1:25 – 1:55 | Tab 3: AI Summaries & Gaps**
   - Click **Analyze selected papers** (or show loaded demo analysis).
   - Show **Common themes** with `[1]` badges, **Research gaps & future directions**, and expand an individual paper summary (`Objective`, `Methodology`, `Key findings`, `Limitations`).

5. **1:55 – 2:25 | Tab 4: Literature Survey & Multi-Format Export**
   - Click **Generate literature survey**, scroll through the 6 structured sections + APA references, and highlight the 5 download buttons (`.docx`, `.md`, `.html`, `.bib`, `.csv`).

6. **2:25 – 2:40 | Tab: Retrieval evaluation**
   - Click **Run retrieval evaluation**. Read the numbers out: *"precision at five is 0.50, recall at five is 0.88, and this one query scores zero because the corpus says XAI and the retriever only matches words."*
   - Point at the mode badge and the claim-verification line on the survey tab: *"whichever engine wrote this, every sentence is checked against the papers, and the failures are listed with the reason."*

7. **2:40 – 2:50 | Tab 6: Ask AI About Papers & Wrap-Up**
   - Click a suggested prompt or ask a question (e.g., *"What are the main limitations and research gaps?"*).
   - Point out the grounded `[1]..[5]` citations and the `TF-IDF top matches` footer showing which papers the local ML retriever matched highest.
