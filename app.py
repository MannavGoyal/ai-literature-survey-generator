"""Streamlit web application for AI Research Literature Survey Generation."""

from __future__ import annotations

import os
import re

import altair as alt
import pandas as pd
import streamlit as st

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional fallback if dotenv is not yet installed
    def load_dotenv() -> bool:
        return False

from src.arxiv_client import ArxivError, search_arxiv_papers
from src.claim_verification import (
    VerificationReport,
    format_report_markdown as format_verification_markdown,
    merge_reports,
    verify_analysis,
    verify_survey,
)
from src.ml_engine import cluster_papers, rank_papers_for_question
from src.demo_data import (
    DEMO_TOPIC,
    answer_demo_question,
    get_demo_analysis,
    get_demo_papers,
    get_demo_survey_markdown,
)
from src.gemini_service import (
    GeminiServiceError,
    analyze_papers,
    answer_paper_question,
    generate_literature_survey,
)
from src.local_survey import (
    MODE_DEMO,
    MODE_EXTRACTIVE,
    MODE_GEMINI,
    MODE_DESCRIPTIONS,
    MODE_LABELS,
    answer_extractive_question,
    build_extractive_analysis,
    build_extractive_survey,
    split_papers_by_abstract,
)
from src.openalex_client import OpenAlexError, search_openalex_papers
from src.paper_processor import (
    compute_paper_metrics,
    format_apa_reference,
    papers_to_bibtex,
    papers_to_csv_bytes,
    papers_to_dataframe,
)
from src.report_exporter import (
    build_full_markdown_report,
    markdown_to_docx_bytes,
    markdown_to_printable_html,
)
from src.retrieval_eval import (
    RetrievalEvalError,
    format_eval_markdown,
    run_retrieval_eval,
)

load_dotenv()

st.set_page_config(
    page_title="AI Research Literature Survey Generator",
    page_icon=":material/library_books:",
    layout="wide",
)

EXAMPLE_TOPICS = [
    "Large language models in clinical diagnosis",
    "Federated learning for healthcare privacy",
    "Graph neural networks in drug discovery",
    "Retrieval-augmented generation evaluation",
]

QA_SUGGESTIONS = [
    "Compare the methodologies across these papers",
    "What are the main limitations and research gaps?",
    "Which datasets or benchmarks are used most?",
]


def _get_secret_or_env(key: str) -> str:
    """Read a configuration value from environment variables or st.secrets safely."""
    env_val = os.getenv(key, "")
    if env_val:
        return env_val
    try:
        return str(st.secrets.get(key, ""))
    except Exception:
        return ""


@st.cache_data(ttl="15m", max_entries=30, show_spinner=False)
def cached_search_papers(
    source: str,
    topic: str,
    max_results: int,
    sort_by: str,
    year_from: int | None,
    year_to: int | None,
    api_key: str,
) -> tuple[list[dict], list[str]]:
    """Cache academic paper retrieval across OpenAlex and arXiv for 15 minutes.

    Each source is queried on its own, so one API being down or rate limited
    returns partial results plus a warning instead of losing the whole search.
    """
    papers: list[dict] = []
    warnings: list[str] = []
    if source in ("OpenAlex", "Both"):
        per_source = max(1, max_results // 2) if source == "Both" else max_results
        try:
            papers.extend(
                search_openalex_papers(
                    topic=topic,
                    max_results=per_source,
                    sort_by=sort_by,
                    year_from=year_from,
                    year_to=year_to,
                    api_key=api_key,
                )
            )
        except OpenAlexError as exc:
            warnings.append(f"OpenAlex: {exc}")
    if source in ("arXiv", "Both"):
        per_source = max(1, max_results - len(papers)) if source == "Both" else max_results
        try:
            papers.extend(
                search_arxiv_papers(
                    topic=topic,
                    max_results=per_source,
                    year_from=year_from,
                    year_to=year_to,
                )
            )
        except ArxivError as exc:
            warnings.append(f"arXiv: {exc}")
    return papers, warnings


@st.cache_data(ttl="15m", max_entries=20, show_spinner=False)
def cached_cluster_papers(papers_key: tuple[tuple[str, str], ...], papers: list[dict], n_clusters: int) -> dict:
    """Cache local TF-IDF + K-Means + LSA topic clustering results."""
    return cluster_papers(papers, n_clusters=n_clusters)


def _slugify(text: str) -> str:
    """Create a filesystem-safe slug for exported filenames."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return slug[:50] or "literature_survey"


def _run_live_search(
    topic_query: str,
    source: str,
    max_results: int,
    sort_by: str,
    year_from: int | None,
    year_to: int | None,
    api_key: str,
) -> None:
    """Execute live paper retrieval and update session state."""
    clean_topic = topic_query.strip()
    if not clean_topic:
        st.warning("Please enter a research topic before searching.", icon=":material/warning:")
        return

    st.session_state["demo_mode"] = False
    st.session_state["topic"] = clean_topic
    st.session_state["search_failed"] = False
    with st.spinner(f"Retrieving papers from {source} for '{clean_topic}'..."):
        raw_papers, source_warnings = cached_search_papers(
            source=source,
            topic=clean_topic,
            max_results=max_results,
            sort_by=sort_by,
            year_from=year_from,
            year_to=year_to,
            api_key=api_key,
        )
        for warning in source_warnings:
            st.warning(warning, icon=":material/warning:")

        df = papers_to_dataframe(raw_papers, topic=clean_topic)
        st.session_state["papers_df"] = df
        st.session_state["editor_nonce"] += 1
        st.session_state["analysis"] = None
        st.session_state["survey_markdown"] = ""
        st.session_state["survey_topic"] = clean_topic
        st.session_state["survey_papers"] = []
        st.session_state["qa_messages"] = []
        st.session_state["analysis_verification"] = None
        st.session_state["survey_verification"] = None
        st.session_state["synthesis_mode_used"] = ""
        st.session_state["synthesis_notice"] = ""

        if df.empty:
            st.session_state["search_failed"] = bool(source_warnings)
            if source_warnings:
                st.error(
                    "No papers came back. The source problems are listed above, so this is a "
                    "network or rate-limit problem rather than an empty topic.",
                    icon=":material/cloud_off:",
                )
            else:
                st.info(
                    f"No papers matched '{clean_topic}'. Try broader keywords or widen the year filter.",
                    icon=":material/search_off:",
                )
            return
        st.toast(f"Retrieved {len(df)} papers.", icon=":material/check_circle:")


def _load_demo_workspace() -> None:
    """Populate session state with offline demo papers, analysis, and survey."""
    demo_papers = get_demo_papers()
    st.session_state["demo_mode"] = True
    st.session_state["topic"] = DEMO_TOPIC
    st.session_state["papers_df"] = papers_to_dataframe(demo_papers, topic=DEMO_TOPIC)
    st.session_state["editor_nonce"] += 1
    st.session_state["analysis"] = get_demo_analysis()
    st.session_state["survey_markdown"] = get_demo_survey_markdown()
    st.session_state["survey_topic"] = DEMO_TOPIC
    st.session_state["survey_papers"] = demo_papers
    st.session_state["qa_messages"] = []
    st.session_state["synthesis_mode_used"] = MODE_DEMO
    st.session_state["synthesis_notice"] = ""
    st.session_state["analysis_verification"] = verify_analysis(st.session_state["analysis"], demo_papers)
    st.session_state["survey_verification"] = verify_survey(
        st.session_state["survey_markdown"], demo_papers
    )


def _synthesize_analysis(
    topic: str,
    papers: list[dict],
    mode_choice: str,
    gemini_key: str,
    model: str,
) -> tuple[dict | None, str, str]:
    """Build the structured analysis, falling back to extractive mode when Gemini cannot run.

    Returns (analysis, mode_used, notice). A missing key, a rate limit or any
    other Gemini error degrades to the extractive engine instead of ending the run.
    """
    wants_gemini = mode_choice != "Extractive only"
    if wants_gemini and gemini_key.strip():
        try:
            analysis = analyze_papers(topic=topic, papers=papers, api_key=gemini_key, model=model)
            return analysis, MODE_GEMINI, ""
        except GeminiServiceError as exc:
            if mode_choice == "Gemini only":
                st.error(str(exc), icon=":material/error:")
                return None, "", ""
            return (
                build_extractive_analysis(topic, papers),
                MODE_EXTRACTIVE,
                f"Gemini did not answer ({exc}). This run used extractive mode instead.",
            )
    if mode_choice == "Gemini only":
        st.error(
            "Gemini only mode needs a working API key. Add one in the sidebar or switch to Auto.",
            icon=":material/key:",
        )
        return None, "", ""
    notice = (
        "No Gemini key configured, so the analysis quotes the abstracts directly."
        if not gemini_key.strip()
        else ""
    )
    return build_extractive_analysis(topic, papers), MODE_EXTRACTIVE, notice


def _synthesize_survey(
    topic: str,
    papers: list[dict],
    analysis: dict | None,
    mode_choice: str,
    gemini_key: str,
    model: str,
    survey_style: str,
) -> tuple[dict | None, str, str, str]:
    """Build the survey, falling back to the extractive survey when Gemini cannot run.

    Returns (analysis, survey_markdown, mode_used, notice).
    """
    wants_gemini = mode_choice != "Extractive only"
    if wants_gemini and gemini_key.strip():
        try:
            if analysis is None:
                analysis = analyze_papers(topic=topic, papers=papers, api_key=gemini_key, model=model)
            survey_md = generate_literature_survey(
                topic=topic,
                papers=papers,
                api_key=gemini_key,
                analysis=analysis,
                survey_style=survey_style,
                model=model,
            )
            return analysis, survey_md, MODE_GEMINI, ""
        except GeminiServiceError as exc:
            if mode_choice == "Gemini only":
                st.error(str(exc), icon=":material/error:")
                return analysis, "", "", ""
            extractive_analysis = build_extractive_analysis(topic, papers)
            return (
                extractive_analysis,
                build_extractive_survey(topic, papers, extractive_analysis, survey_style),
                MODE_EXTRACTIVE,
                f"Gemini did not answer ({exc}). This run used extractive mode instead.",
            )
    if mode_choice == "Gemini only":
        st.error(
            "Gemini only mode needs a working API key. Add one in the sidebar or switch to Auto.",
            icon=":material/key:",
        )
        return analysis, "", "", ""
    notice = (
        "No Gemini key configured, so the survey quotes the abstracts directly."
        if not gemini_key.strip()
        else ""
    )
    # Extractive mode always writes from a fresh extractive analysis, never from a
    # model-written one left over in the session: every sentence has to be a quote.
    extractive_analysis = build_extractive_analysis(topic, papers)
    return (
        extractive_analysis,
        build_extractive_survey(topic, papers, extractive_analysis, survey_style),
        MODE_EXTRACTIVE,
        notice,
    )


def _current_verification() -> VerificationReport:
    """Combine the analysis and survey checks into one report for the summary line."""
    return merge_reports(
        st.session_state.get("analysis_verification"),
        st.session_state.get("survey_verification"),
    )


def _render_mode_badge(mode_used: str, notice: str = "") -> None:
    """Say which engine produced the output, and why it changed mode if it did."""
    if not mode_used:
        return
    color = {MODE_GEMINI: "green", MODE_EXTRACTIVE: "orange", MODE_DEMO: "blue"}.get(mode_used, "gray")
    with st.container(horizontal=True, vertical_alignment="center"):
        st.badge(f"Mode: {MODE_LABELS.get(mode_used, mode_used)}", color=color)
        st.caption(MODE_DESCRIPTIONS.get(mode_used, ""))
    if notice:
        st.info(notice, icon=":material/info:")


def _render_verification(report: VerificationReport) -> None:
    """Show the claim count, the unsupported claims and why each one failed."""
    if report.total == 0:
        return
    color = "green" if report.unsupported == 0 else "orange"
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown("**:material/fact_check: Claim verification**")
            st.badge(report.summary_line(), color=color)
        st.caption(
            "Every sentence, bullet and table row above is tied to a paper in the retrieved set. "
            "A claim is unsupported when it cites a paper that was not retrieved, or when its "
            "wording or figures are not in that paper's abstract or metadata."
        )
        if report.unsupported_claims:
            with st.expander(
                f"Show the {len(report.unsupported_claims)} unsupported claim(s)",
                icon=":material/report:",
            ):
                for claim in report.unsupported_claims:
                    st.markdown(f"**{claim.section}** - {claim.text}")
                    st.caption(f"Why: {claim.reason}")


def _analysis_field(report: VerificationReport, section: str, label: str, value: str) -> None:
    """Render one analysis field, flagged when verification could not support it."""
    result = report.get(section)
    prefix = f"**{label}:** " if label else ""
    if result is not None and not result.is_supported:
        st.markdown(f":orange-badge[unsupported] {prefix}{value}")
        st.caption(f"Not supported by the cited paper: {result.reason}")
    else:
        st.markdown(f"{prefix}{value}")


# Initialize session state in one place.
st.session_state.setdefault("topic", "")
st.session_state.setdefault("papers_df", papers_to_dataframe([]))
st.session_state.setdefault("editor_nonce", 0)
st.session_state.setdefault("analysis", None)
st.session_state.setdefault("survey_markdown", "")
st.session_state.setdefault("survey_topic", "")
st.session_state.setdefault("survey_papers", [])
st.session_state.setdefault("qa_messages", [])
st.session_state.setdefault("demo_mode", False)
st.session_state.setdefault("synthesis_mode_used", "")
st.session_state.setdefault("synthesis_notice", "")
st.session_state.setdefault("analysis_verification", None)
st.session_state.setdefault("survey_verification", None)
st.session_state.setdefault("retrieval_eval", None)
st.session_state.setdefault("search_failed", False)

# Sidebar configuration
with st.sidebar:
    st.header("Settings", anchor=False)

    with st.container(border=True):
        st.markdown("**Quick demo**")
        st.caption("Load sample clinical LLM papers and a ready survey offline.")
        if st.button(
            "Load offline sample demo",
            icon=":material/play_circle:",
            width="stretch",
        ):
            _load_demo_workspace()
            st.rerun()

    st.subheader("Literature search", anchor=False)
    data_source = st.segmented_control(
        "Paper source",
        options=["OpenAlex", "arXiv", "Both"],
        default="OpenAlex",
    ) or "OpenAlex"

    num_papers = st.slider(
        "Papers to fetch",
        min_value=5,
        max_value=30,
        value=10,
    )

    sort_label = st.segmented_control(
        "Sort OpenAlex by",
        options=["Relevance", "Citations", "Newest"],
        default="Relevance",
    ) or "Relevance"
    sort_map = {
        "Relevance": "relevance_score:desc",
        "Citations": "cited_by_count:desc",
        "Newest": "publication_year:desc",
    }

    filter_years = st.toggle("Filter by publication year", value=False)
    year_from: int | None = None
    year_to: int | None = None
    if filter_years:
        year_from, year_to = st.slider(
            "Year range",
            min_value=2000,
            max_value=2026,
            value=(2020, 2026),
        )

    st.subheader("AI synthesis", anchor=False)
    synthesis_choice = st.segmented_control(
        "Synthesis mode",
        options=["Auto", "Gemini only", "Extractive only"],
        default="Auto",
        help=(
            "Auto uses Gemini when the key works and falls back to an extractive survey built "
            "from the abstracts when the key is missing or rate limited."
        ),
    ) or "Auto"

    gemini_model = st.segmented_control(
        "Gemini model",
    options=["gemini-3.5-flash-lite", "gemini-3.8-flash"],
    default="gemini-3.5-flash-lite",
) or "gemini-3.5-flash-lite"

    survey_style = st.selectbox(
        "Survey writing style",
        options=[
            "Academic Survey",
            "Quick Executive Overview",
            "Methodology & Gap Focus",
        ],
        index=0,
    )

    with st.expander("API keys", icon=":material/key:"):
        gemini_key = st.text_input(
            "Gemini API key",
            value=_get_secret_or_env("GEMINI_API_KEY"),
            type="password",
            help="Free key from Google AI Studio (aistudio.google.com).",
        )
        openalex_key = st.text_input(
            "OpenAlex API key (optional)",
            value=_get_secret_or_env("OPENALEX_API_KEY"),
            type="password",
            help="Free key from openalex.org increases your daily request limit.",
        )

    if gemini_key.strip():
        st.badge("Gemini key ready", icon=":material/check_circle:", color="green")
    else:
        st.badge("Gemini key missing", icon=":material/key:", color="orange")

# Page header
with st.container(horizontal=True, vertical_alignment="center"):
    st.title(":material/library_books: AI research literature survey generator", anchor=False)
    if st.session_state.get("demo_mode"):
        st.badge("Offline demo", icon=":material/science:", color="blue")

st.write(
    "Search peer-reviewed papers and preprints, explore trends with Pandas, and generate a "
    "structured literature survey with citations - with Gemini, or with a no-key extractive "
    "mode when no key is available. Every claim in the output is checked against the retrieved papers."
)

# Search bar
with st.container(border=True):
    with st.form("topic_search_form", border=False):
        with st.container(horizontal=True, vertical_alignment="bottom"):
            topic_input = st.text_input(
                "Research topic",
                value=st.session_state["topic"],
                placeholder="Enter a research topic (e.g., Large language models in clinical diagnosis)",
                label_visibility="collapsed",
            )
            submitted = st.form_submit_button(
                "Search papers",
                type="primary",
                icon=":material/search:",
                width="content",
            )

if submitted:
    _run_live_search(
        topic_query=topic_input,
        source=data_source,
        max_results=num_papers,
        sort_by=sort_map[sort_label],
        year_from=year_from,
        year_to=year_to,
        api_key=openalex_key,
    )

papers_df: pd.DataFrame = st.session_state["papers_df"]

if papers_df.empty:
    if st.session_state["topic"] and st.session_state.get("search_failed"):
        st.error(
            "The search did not come back. The source problems are listed above, so retry in a "
            "moment or load the offline sample demo from the sidebar.",
            icon=":material/cloud_off:",
        )
    elif st.session_state["topic"]:
        st.info(
            "No papers matched that query. Try broader keywords or adjust the year filter.",
            icon=":material/search_off:",
        )
    else:
        st.caption("Try an example topic or load the offline sample demo from the sidebar:")
        picked_example = st.pills(
            "Example topics",
            options=EXAMPLE_TOPICS,
            label_visibility="collapsed",
        )
        if picked_example:
            _run_live_search(
                topic_query=picked_example,
                source=data_source,
                max_results=num_papers,
                sort_by=sort_map[sort_label],
                year_from=year_from,
                year_to=year_to,
                api_key=openalex_key,
            )
            st.rerun()

        c1, c2, c3 = st.columns(3)
        with c1:
            with st.container(border=True):
                st.markdown("**:material/search: 1. Retrieve & filter**")
                st.caption("Query OpenAlex and arXiv, deduplicate results, and curate papers.")
        with c2:
            with st.container(border=True):
                st.markdown("**:material/psychology: 2. Summarize & spot gaps**")
                st.caption("Extract objectives, methods, themes, and open research gaps with Gemini.")
        with c3:
            with st.container(border=True):
                st.markdown("**:material/download: 3. Export survey**")
                st.caption("Download formatted reports in Word (.docx), Markdown, HTML, BibTeX, and CSV.")
    st.stop()

# Persistent KPI row across all tabs (populated after data_editor evaluates selections)
kpi_slot = st.empty()

# Main workspace tabs
tab_papers, tab_analytics, tab_eval, tab_ai, tab_survey, tab_qa = st.tabs(
    [
        ":material/article: Papers & selection",
        ":material/analytics: Trends & analytics",
        ":material/rule: Retrieval evaluation",
        ":material/psychology: AI summaries & gaps",
        ":material/description: Literature survey & export",
        ":material/chat: Ask AI about papers",
    ]
)

with tab_papers:
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption("Toggle checkboxes in the table to choose which papers feed into AI analysis and the survey.")
        with st.container(horizontal=True, horizontal_alignment="right"):
            if st.button("Select all", icon=":material/select_all:", width="content"):
                st.session_state["papers_df"]["selected"] = True
                st.session_state["editor_nonce"] += 1
                st.rerun()
            if st.button("Top 5 relevant", icon=":material/target:", width="content"):
                top_idx = st.session_state["papers_df"]["relevance"].nlargest(5).index
                st.session_state["papers_df"]["selected"] = False
                st.session_state["papers_df"].loc[top_idx, "selected"] = True
                st.session_state["editor_nonce"] += 1
                st.rerun()
            if st.button("Top 5 cited", icon=":material/trending_up:", width="content"):
                top_idx = st.session_state["papers_df"]["citations"].nlargest(5).index
                st.session_state["papers_df"]["selected"] = False
                st.session_state["papers_df"].loc[top_idx, "selected"] = True
                st.session_state["editor_nonce"] += 1
                st.rerun()
            if st.button("Clear", icon=":material/deselect:", width="content"):
                st.session_state["papers_df"]["selected"] = False
                st.session_state["editor_nonce"] += 1
                st.rerun()

    edited_df = st.data_editor(
        st.session_state["papers_df"],
        key=f"papers_editor_{st.session_state['editor_nonce']}",
        hide_index=True,
        column_config={
            "selected": st.column_config.CheckboxColumn(
                "Include",
                help="Select papers to include in AI analysis and the survey",
                default=True,
            ),
            "title": st.column_config.TextColumn("Title", width="large"),
            "authors": st.column_config.TextColumn("Authors", width="medium"),
            "year": st.column_config.NumberColumn("Year", format="%d"),
            "citations": st.column_config.NumberColumn("Citations", format="%d"),
            "relevance": st.column_config.ProgressColumn(
                "Topic match",
                help="Local TF-IDF cosine similarity score against the search topic",
                min_value=0.0,
                max_value=1.0,
                format="%.2f",
            ),
            "venue": st.column_config.TextColumn("Venue", width="medium"),
            "url": st.column_config.LinkColumn("Link", display_text="Open paper"),
            "abstract": None,
            "openalex_id": None,
        },
        disabled=["title", "authors", "year", "citations", "relevance", "venue", "url"],
    )

    _, papers_without_abstract = split_papers_by_abstract(
        st.session_state["papers_df"].to_dict(orient="records")
    )
    if papers_without_abstract:
        st.caption(
            f"{len(papers_without_abstract)} of {len(st.session_state['papers_df'])} papers have no "
            "abstract. They stay in the table and the references, but no summary, theme or claim is "
            "written about them."
        )

    st.subheader("Paper abstracts & metadata", anchor=False)
    for idx, row in edited_df.iterrows():
        year_label = int(row["year"]) if pd.notna(row["year"]) else "N/A"
        status_tag = "Included" if row["selected"] else "Excluded"
        with st.expander(
            f"{idx + 1}. {row['title']} ({year_label}) — {row['citations']} citations",
            expanded=(idx < 2),
            icon=":material/check_circle:" if row["selected"] else ":material/radio_button_unchecked:",
        ):
            with st.container(horizontal=True):
                st.badge(status_tag, color="green" if row["selected"] else "gray")
                st.badge(f"{row['venue']}", color="blue")
            st.markdown(f"**Authors:** {row['authors']}")
            if row["url"]:
                st.markdown(f"**Source link:** [{row['url']}]({row['url']})")
            st.write(row["abstract"])

selected_papers = edited_df[edited_df["selected"]].to_dict(orient="records")
edited_metrics = compute_paper_metrics(edited_df)
year_sparkline = (
    edited_metrics["papers_per_year"]["Papers"].tolist()
    if len(edited_metrics["papers_per_year"]) >= 2
    else None
)

with kpi_slot.container(horizontal=True):
    st.metric(
        "Papers retrieved",
        edited_metrics["total_papers"],
        border=True,
        chart_data=year_sparkline,
        chart_type="bar" if year_sparkline else "line",
    )
    st.metric(
        "Selected for survey",
        edited_metrics["selected_papers"],
        border=True,
    )
    st.metric(
        "Total citations",
        f"{edited_metrics['total_citations']:,}",
        border=True,
    )
    st.metric(
        "Publication span",
        edited_metrics["year_span"],
        border=True,
    )

with tab_analytics:
    chart_left, chart_right = st.columns(2)

    with chart_left:
        with st.container(border=True):
            st.subheader("Publications by year", anchor=False)
            year_df = edited_metrics["papers_per_year"]
            if year_df.empty:
                st.caption("No publication year data available.")
            else:
                st.bar_chart(year_df, x="Year", y="Papers")

    with chart_right:
        with st.container(border=True):
            st.subheader("Top publication venues", anchor=False)
            venue_df = edited_metrics["top_venues"]
            if venue_df.empty:
                st.caption("No venue metadata available.")
            else:
                st.bar_chart(venue_df, x="Venue", y="Papers", horizontal=True)

    with st.container(border=True):
        st.subheader("Most cited papers in retrieved set", anchor=False)
        top_cited = (
            edited_df[["title", "year", "citations", "venue"]]
            .sort_values(by="citations", ascending=False)
            .head(10)
        )
        st.dataframe(
            top_cited,
            hide_index=True,
            column_config={
                "title": st.column_config.TextColumn("Title", width="large"),
                "year": st.column_config.NumberColumn("Year", format="%d"),
                "citations": st.column_config.NumberColumn("Citations", format="%d"),
                "venue": st.column_config.TextColumn("Venue"),
            },
        )

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader(":material/bubble_chart: ML topic clustering (TF-IDF + K-Means + LSA)", anchor=False)
            if len(edited_df) >= 3:
                max_k = min(5, len(edited_df))
                k_clusters = st.slider(
                    "Clusters (k)",
                    min_value=2,
                    max_value=max_k,
                    value=min(3, max_k),
                    width=180,
                )
            else:
                k_clusters = max(1, len(edited_df))

        if len(edited_df) < 2:
            st.caption("Retrieve at least 2 papers to run unsupervised topic clustering.")
        else:
            cluster_records = edited_df.to_dict(orient="records")
            papers_key = tuple((str(p.get("title", "")), str(p.get("abstract", ""))) for p in cluster_records)
            cluster_res = cached_cluster_papers(papers_key, cluster_records, k_clusters)
            points_df = cluster_res["points_df"]
            clusters_meta = cluster_res["clusters"]
            silhouette = cluster_res["silhouette"]

            m_col1, m_col2 = st.columns([1, 3])
            with m_col1:
                st.metric(
                    "Silhouette score",
                    f"{silhouette:.3f}" if silhouette is not None else "N/A",
                    help="Measures how well-separated the TF-IDF K-Means clusters are (-1 to 1).",
                    border=True,
                )
            with m_col2:
                for cm in clusters_meta:
                    terms_text = ", ".join(cm["top_terms"]) if cm["top_terms"] else "No distinct keywords"
                    st.markdown(f":blue-badge[{cm['label']}] ({cm['paper_count']} papers) — *{terms_text}*")

            scatter_chart = (
                alt.Chart(points_df)
                .mark_circle(size=120, opacity=0.85)
                .encode(
                    x=alt.X("x:Q", title="LSA Component 1"),
                    y=alt.Y("y:Q", title="LSA Component 2"),
                    color=alt.Color("cluster_label:N", title="Topic cluster"),
                    tooltip=["title:N", "cluster_label:N", "year:N", "citations:Q"],
                )
                .interactive()
            )
            st.altair_chart(scatter_chart)

with tab_eval:
    with st.container(border=True):
        st.subheader(":material/rule: Retrieval evaluation (precision@k / recall@k)", anchor=False)
        st.caption(
            "Scores the app's own TF-IDF retriever against a fixed corpus and a small hand-labelled "
            "query set in `eval/retrieval_queries.json`. The numbers are reported exactly as measured, "
            "including the queries it gets wrong."
        )
        if st.button(
            "Run retrieval evaluation",
            type="primary",
            icon=":material/play_arrow:",
            width="content",
        ):
            try:
                st.session_state["retrieval_eval"] = run_retrieval_eval()
                st.toast("Retrieval evaluation finished.", icon=":material/check_circle:")
            except RetrievalEvalError as exc:
                st.error(str(exc), icon=":material/error:")

        eval_report = st.session_state.get("retrieval_eval")
        if eval_report is None:
            st.caption("Run the evaluation to compute the numbers for this report.")
        else:
            with st.container(horizontal=True):
                st.metric(f"Precision@{eval_report.k}", f"{eval_report.precision:.2f}", border=True)
                st.metric(f"Recall@{eval_report.k}", f"{eval_report.recall:.2f}", border=True)
                st.metric("Queries scored", len(eval_report.scored_queries), border=True)
                st.metric("Corpus size", eval_report.corpus_size, border=True)
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Query": result.query,
                            "Precision@k": round(result.precision, 2),
                            "Recall@k": round(result.recall, 2),
                            "Relevant found": result.hits,
                            "Relevant total": len(result.relevant),
                        }
                        for result in eval_report.results
                    ]
                ),
                hide_index=True,
            )
            st.caption(
                "Ground truth is about ten queries labelled by one annotator from titles and "
                "abstracts, so read these as indicative rather than a benchmark result. The same "
                "table is appended to the exported report once the evaluation has been run."
            )

with tab_ai:
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(
            f"Analyzing {len(selected_papers)} of {len(edited_df)} retrieved papers."
        )
        with st.container(horizontal=True, horizontal_alignment="right"):
            run_analysis_btn = st.button(
                "Analyze selected papers",
                type="primary",
                icon=":material/auto_awesome:",
                disabled=len(selected_papers) == 0,
                width="content",
            )

    if run_analysis_btn:
        if (
            st.session_state.get("demo_mode")
            and not gemini_key.strip()
            and synthesis_choice == "Auto"
        ):
            st.session_state["analysis"] = get_demo_analysis()
            st.session_state["synthesis_mode_used"] = MODE_DEMO
            st.session_state["synthesis_notice"] = ""
            st.session_state["analysis_verification"] = verify_analysis(
                st.session_state["analysis"], selected_papers
            )
            st.toast("Loaded demo analysis.", icon=":material/check_circle:")
        else:
            with st.spinner("Summarizing papers and identifying themes & research gaps..."):
                analysis_result, mode_used, notice = _synthesize_analysis(
                    topic=st.session_state["topic"],
                    papers=selected_papers,
                    mode_choice=synthesis_choice,
                    gemini_key=gemini_key,
                    model=gemini_model,
                )
                if analysis_result is not None:
                    st.session_state["analysis"] = analysis_result
                    st.session_state["synthesis_mode_used"] = mode_used
                    st.session_state["synthesis_notice"] = notice
                    st.session_state["analysis_verification"] = verify_analysis(
                        analysis_result, selected_papers
                    )
                    st.toast(
                        f"Analysis ready - {MODE_LABELS.get(mode_used, mode_used)}.",
                        icon=":material/check_circle:",
                    )

    analysis = st.session_state.get("analysis")
    if analysis:
        themes = analysis.get("common_themes") or []
        gaps = analysis.get("research_gaps") or []
        summaries = analysis.get("paper_summaries") or []
        analysis_report = st.session_state.get("analysis_verification") or VerificationReport()

        _render_mode_badge(
            st.session_state.get("synthesis_mode_used", ""),
            st.session_state.get("synthesis_notice", ""),
        )
        _render_verification(analysis_report)

        col_themes, col_gaps = st.columns(2)
        with col_themes:
            with st.container(border=True):
                st.subheader(":material/hub: Common themes", anchor=False)
                if not themes:
                    st.caption("No themes returned.")
                for position, theme in enumerate(themes, start=1):
                    refs = theme.get("supporting_papers") or []
                    ref_str = " ".join(f":blue-badge[[{r}]]" for r in refs)
                    st.markdown(f"**{theme.get('theme', 'Theme')}** {ref_str}")
                    _analysis_field(
                        analysis_report,
                        f"theme:{position}:description",
                        "",
                        theme.get("description", ""),
                    )

        with col_gaps:
            with st.container(border=True):
                st.subheader(":material/lightbulb: Research gaps & future directions", anchor=False)
                if not gaps:
                    st.caption("No research gaps returned.")
                for position, gap in enumerate(gaps, start=1):
                    st.markdown(f"**{gap.get('gap', 'Gap')}**")
                    _analysis_field(
                        analysis_report,
                        f"gap:{position}:explanation",
                        "",
                        gap.get("explanation", ""),
                    )
                    if gap.get("future_direction"):
                        _analysis_field(
                            analysis_report,
                            f"gap:{position}:future_direction",
                            "Future direction",
                            gap["future_direction"],
                        )

        st.subheader(":material/summarize: Individual paper summaries", anchor=False)
        for item in summaries:
            idx = item.get("paper_index", "?")
            title = item.get("title", "Untitled Paper")
            with st.expander(f"[{idx}] {title}", expanded=False):
                for field_name, field_label in (
                    ("objective", "Objective"),
                    ("methodology", "Methodology"),
                    ("key_findings", "Key findings"),
                    ("limitations", "Limitations"),
                ):
                    _analysis_field(
                        analysis_report,
                        f"summary:{idx}:{field_name}",
                        field_label,
                        str(item.get(field_name, "N/A")),
                    )
    else:
        with st.container(border=True):
            st.caption(
                "Click **Analyze selected papers** to generate per-paper summaries, "
                "cross-paper themes, and research gaps."
            )

with tab_survey:
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(
            f"Style: {survey_style} • Selected papers: {len(selected_papers)}"
        )
        with st.container(horizontal=True, horizontal_alignment="right"):
            run_survey_btn = st.button(
                "Generate literature survey",
                type="primary",
                icon=":material/edit_document:",
                disabled=len(selected_papers) == 0,
                width="content",
            )

    if run_survey_btn:
        if (
            st.session_state.get("demo_mode")
            and not gemini_key.strip()
            and synthesis_choice == "Auto"
        ):
            st.session_state["analysis"] = get_demo_analysis()
            st.session_state["survey_markdown"] = get_demo_survey_markdown()
            st.session_state["survey_topic"] = DEMO_TOPIC
            st.session_state["survey_papers"] = selected_papers
            st.session_state["synthesis_mode_used"] = MODE_DEMO
            st.session_state["synthesis_notice"] = ""
            st.session_state["analysis_verification"] = verify_analysis(
                st.session_state["analysis"], selected_papers
            )
            st.session_state["survey_verification"] = verify_survey(
                st.session_state["survey_markdown"], selected_papers
            )
            st.toast("Loaded demo literature survey.", icon=":material/check_circle:")
        else:
            with st.spinner("Generating structured literature survey..."):
                analysis_result, survey_md, mode_used, notice = _synthesize_survey(
                    topic=st.session_state["topic"],
                    papers=selected_papers,
                    analysis=st.session_state.get("analysis"),
                    mode_choice=synthesis_choice,
                    gemini_key=gemini_key,
                    model=gemini_model,
                    survey_style=survey_style,
                )
                if survey_md:
                    st.session_state["analysis"] = analysis_result
                    st.session_state["survey_markdown"] = survey_md
                    st.session_state["survey_topic"] = st.session_state["topic"]
                    st.session_state["survey_papers"] = selected_papers
                    st.session_state["synthesis_mode_used"] = mode_used
                    st.session_state["synthesis_notice"] = notice
                    st.session_state["analysis_verification"] = verify_analysis(
                        analysis_result, selected_papers
                    )
                    st.session_state["survey_verification"] = verify_survey(
                        survey_md, selected_papers
                    )
                    st.toast(
                        f"Survey ready - {MODE_LABELS.get(mode_used, mode_used)}.",
                        icon=":material/check_circle:",
                    )

    survey_md = st.session_state.get("survey_markdown", "")
    if survey_md:
        survey_papers = st.session_state.get("survey_papers") or selected_papers
        verification = _current_verification()
        eval_report = st.session_state.get("retrieval_eval")

        _render_mode_badge(
            st.session_state.get("synthesis_mode_used", ""),
            st.session_state.get("synthesis_notice", ""),
        )
        _render_verification(verification)

        full_markdown = build_full_markdown_report(
            topic=st.session_state["survey_topic"] or st.session_state["topic"],
            survey_markdown=survey_md,
            papers=survey_papers,
            analysis=st.session_state.get("analysis"),
            verification_markdown=(
                format_verification_markdown(verification) if verification.total else ""
            ),
            retrieval_eval_markdown=(format_eval_markdown(eval_report) if eval_report else ""),
        )
        html_report = markdown_to_printable_html(
            full_markdown,
            title=f"Literature Survey - {st.session_state['topic']}",
        )
        docx_bytes = markdown_to_docx_bytes(
            full_markdown,
            title=f"Literature Survey - {st.session_state['topic']}",
        )
        bibtex_text = papers_to_bibtex(survey_papers)
        csv_bytes = papers_to_csv_bytes(pd.DataFrame(survey_papers))
        slug = _slugify(st.session_state["topic"])

        with st.container(border=True):
            st.caption("Export report & bibliography")
            with st.container(horizontal=True):
                st.download_button(
                    "Word (.docx)",
                    data=docx_bytes,
                    file_name=f"{slug}_survey.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    icon=":material/docs:",
                    type="primary",
                )
                st.download_button(
                    "Markdown (.md)",
                    data=full_markdown.encode("utf-8"),
                    file_name=f"{slug}_survey.md",
                    mime="text/markdown",
                    icon=":material/download:",
                )
                st.download_button(
                    "Printable HTML",
                    data=html_report.encode("utf-8"),
                    file_name=f"{slug}_survey.html",
                    mime="text/html",
                    icon=":material/print:",
                )
                st.download_button(
                    "BibTeX (.bib)",
                    data=bibtex_text.encode("utf-8"),
                    file_name=f"{slug}_references.bib",
                    mime="application/x-bibtex",
                    icon=":material/format_quote:",
                )
                st.download_button(
                    "Dataset (.csv)",
                    data=csv_bytes,
                    file_name=f"{slug}_papers.csv",
                    mime="text/csv",
                    icon=":material/table_view:",
                )

        with st.container(border=True):
            st.markdown(survey_md)
            if verification.total:
                with st.expander("Claim-by-claim view", icon=":material/fact_check:"):
                    st.caption(
                        "Every claim the checker saw, in order. Orange entries are the ones it "
                        "could not tie to a retrieved paper."
                    )
                    for claim in verification.results:
                        badge = (
                            ":green-badge[supported]"
                            if claim.is_supported
                            else ":orange-badge[unsupported]"
                        )
                        st.markdown(f"{badge} {claim.text}")
                        if not claim.is_supported:
                            st.caption(f"Why: {claim.reason}")
            st.markdown("## References")
            for idx, paper in enumerate(survey_papers, start=1):
                st.markdown(format_apa_reference(paper, idx))
    else:
        with st.container(border=True):
            st.caption(
                "Click **Generate literature survey** above to synthesize your selected papers "
                "into a complete report with formatted references and downloadable exports."
            )

with tab_qa:
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(f"Grounded Q&A across {len(selected_papers)} selected papers.")
        if st.session_state["qa_messages"]:
            with st.container(horizontal=True, horizontal_alignment="right"):
                if st.button("Clear chat", icon=":material/delete:", width="content"):
                    st.session_state["qa_messages"] = []
                    st.rerun()

    if not selected_papers:
        st.warning(
            "Select at least one paper in **Papers & selection** to ask questions.",
            icon=":material/warning:",
        )
    else:
        suggested_prompt: str | None = None
        if not st.session_state["qa_messages"]:
            suggested_prompt = st.pills(
                "Suggested questions",
                options=QA_SUGGESTIONS,
                label_visibility="collapsed",
            )

        chat_box = st.container(height=360, border=True)
        with chat_box:
            if not st.session_state["qa_messages"]:
                st.caption("Ask a question below or pick a suggested prompt above.")
            for msg in st.session_state["qa_messages"]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

        typed_question = st.chat_input(
            "Ask a question about the selected papers...",
            key="paper_qa_input",
        )
        active_question = typed_question or suggested_prompt

        if active_question:
            st.session_state["qa_messages"].append({"role": "user", "content": active_question})
            with chat_box:
                with st.chat_message("user"):
                    st.markdown(active_question)
                with st.chat_message("assistant"):
                    ranked_matches = rank_papers_for_question(
                        active_question,
                        selected_papers,
                        top_k=min(5, len(selected_papers)),
                    )
                    match_summary = ", ".join(
                        f"[{idx}] ({score:.2f})" for idx, _, score in ranked_matches if score > 0
                    )
                    if (
                        st.session_state.get("demo_mode")
                        and not gemini_key.strip()
                        and synthesis_choice == "Auto"
                    ):
                        reply = answer_demo_question(active_question)
                        if match_summary:
                            reply = f"{reply}\n\n*TF-IDF top matches: {match_summary}*"
                        st.markdown(reply)
                        st.session_state["qa_messages"].append({"role": "assistant", "content": reply})
                    elif synthesis_choice == "Extractive only" or not gemini_key.strip():
                        reply = answer_extractive_question(
                            topic=st.session_state["topic"],
                            papers=selected_papers,
                            question=active_question,
                            paper_indices=[idx for idx, _, _ in ranked_matches],
                        )
                        if match_summary:
                            reply = f"{reply}\n\n*TF-IDF top matches: {match_summary}*"
                        st.markdown(reply)
                        st.caption(
                            "Extractive mode: this answer is quoted from the abstracts, not written by a model."
                        )
                        st.session_state["qa_messages"].append({"role": "assistant", "content": reply})
                    else:
                        with st.spinner("Ranking relevant papers and thinking..."):
                            try:
                                top_papers = [paper for _, paper, _ in ranked_matches]
                                top_indices = [idx for idx, _, _ in ranked_matches]
                                reply = answer_paper_question(
                                    topic=st.session_state["topic"],
                                    papers=top_papers,
                                    question=active_question,
                                    chat_history=st.session_state["qa_messages"][:-1],
                                    api_key=gemini_key,
                                    model=gemini_model,
                                    paper_indices=top_indices,
                                )
                                if match_summary:
                                    reply = f"{reply}\n\n*TF-IDF top matches: {match_summary}*"
                                st.markdown(reply)
                                st.session_state["qa_messages"].append(
                                    {"role": "assistant", "content": reply}
                                )
                            except GeminiServiceError as exc:
                                reply = answer_extractive_question(
                                    topic=st.session_state["topic"],
                                    papers=selected_papers,
                                    question=active_question,
                                    paper_indices=[idx for idx, _, _ in ranked_matches],
                                )
                                if match_summary:
                                    reply = f"{reply}\n\n*TF-IDF top matches: {match_summary}*"
                                st.warning(
                                    f"Gemini did not answer ({exc}). Quoting the abstracts instead.",
                                    icon=":material/warning:",
                                )
                                st.markdown(reply)
                                st.session_state["qa_messages"].append(
                                    {"role": "assistant", "content": reply}
                                )
