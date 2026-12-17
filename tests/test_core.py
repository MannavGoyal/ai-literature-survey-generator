"""Unit tests for the retrieval clients, Pandas processor, ML engine, Gemini service,
extractive survey engine, claim verification, retrieval evaluation, and report exporter."""

from __future__ import annotations

import io
import json
import unittest
import zipfile
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import requests

from src.arxiv_client import ArxivError, search_arxiv_papers
from src.claim_verification import (
    SUPPORTED,
    UNSUPPORTED,
    merge_reports,
    parse_citation_indices,
    split_markdown_claims,
    verify_analysis,
    verify_claim,
    verify_outputs,
    verify_survey,
)
from src.ml_engine import (
    cluster_papers,
    compute_topic_relevance,
    rank_papers_for_question,
)
from src.demo_data import (
    DEMO_TOPIC,
    get_demo_analysis,
    get_demo_papers,
    get_demo_survey_markdown,
)
from src.gemini_service import (
    GeminiServiceError,
    analyze_papers,
    answer_paper_question,
    generate_literature_survey,
    looks_like_rate_limit,
)
from src.local_survey import (
    NOT_STATED,
    answer_extractive_question,
    build_extractive_analysis,
    build_extractive_survey,
    has_abstract,
    split_papers_by_abstract,
)
from src.openalex_client import (
    OpenAlexError,
    reconstruct_abstract,
    search_openalex_papers,
)
from src.paper_processor import (
    compute_paper_metrics,
    deduplicate_papers,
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
    evaluate,
    load_eval_set,
    precision_at_k,
    recall_at_k,
    run_retrieval_eval,
)


class TestOpenAlexClient(unittest.TestCase):
    def test_reconstruct_abstract_normal(self) -> None:
        idx = {"AI": [0], "improves": [1], "medical": [2], "diagnosis": [3]}
        self.assertEqual(reconstruct_abstract(idx), "AI improves medical diagnosis")

    def test_reconstruct_abstract_handles_none_and_empty_positions(self) -> None:
        self.assertEqual(reconstruct_abstract(None), "No abstract available.")
        self.assertEqual(reconstruct_abstract({}), "No abstract available.")
        self.assertEqual(reconstruct_abstract({"word": []}), "No abstract available.")

    @patch("src.openalex_client.requests.get")
    def test_search_openalex_handles_null_nested_fields(self, mock_get: MagicMock) -> None:
        mock_response = MagicMock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            "results": [
                {
                    "id": "https://openalex.org/W123",
                    "title": "Robust Clinical NLP",
                    "publication_year": 2024,
                    "cited_by_count": None,
                    "authorships": [
                        {"author": None},
                        {"author": {"display_name": "Jane Doe"}},
                    ],
                    "primary_location": {"source": None},
                    "doi": None,
                    "abstract_inverted_index": {"Clinical": [0], "NLP": [1]},
                }
            ]
        }
        mock_get.return_value = mock_response

        papers = search_openalex_papers("clinical nlp", max_results=5)
        self.assertEqual(len(papers), 1)
        self.assertEqual(papers[0]["authors"], "Unknown, Jane Doe")
        self.assertEqual(papers[0]["venue"], "Unknown Venue")
        self.assertEqual(papers[0]["citations"], 0)
        self.assertEqual(papers[0]["url"], "https://openalex.org/W123")
        self.assertEqual(papers[0]["abstract"], "Clinical NLP")

    @patch("src.openalex_client.requests.get")
    def test_search_openalex_rate_limit_error(self, mock_get: MagicMock) -> None:
        err_response = MagicMock(status_code=429)
        http_err = requests.exceptions.HTTPError("Too Many Requests", response=err_response)
        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = http_err
        mock_get.return_value = mock_response

        with self.assertRaises(OpenAlexError) as ctx:
            search_openalex_papers("ai")
        self.assertIn("429", str(ctx.exception))


class TestPaperProcessor(unittest.TestCase):
    def test_dataframe_deduplication_and_metrics(self) -> None:
        papers = [
            {
                "title": "Paper A",
                "authors": "Alice Smith",
                "year": 2023,
                "citations": 40,
                "venue": "NeurIPS",
                "url": "https://doi.org/10.1000/a",
                "abstract": "Abstract A",
                "openalex_id": "W1",
            },
            {
                "title": "paper a ",
                "authors": "Alice Smith",
                "year": 2023,
                "citations": 40,
                "venue": "NeurIPS",
                "url": "https://doi.org/10.1000/a",
                "abstract": "Duplicate",
                "openalex_id": "W1",
            },
            {
                "title": "Paper B",
                "authors": "Bob Lee",
                "year": 2025,
                "citations": 15,
                "venue": "ICML",
                "url": "https://doi.org/10.1000/b",
                "abstract": "Abstract B",
                "openalex_id": "W2",
            },
        ]
        df = papers_to_dataframe(papers, topic="Paper A")
        self.assertEqual(len(df), 2)
        self.assertIn("relevance", df.columns)
        self.assertTrue((df["relevance"] > 0).all())
        metrics = compute_paper_metrics(df)
        self.assertEqual(metrics["total_papers"], 2)
        self.assertEqual(metrics["selected_papers"], 2)
        self.assertEqual(metrics["total_citations"], 55)
        self.assertEqual(metrics["year_span"], "2023–2025")

    def test_bibtex_apa_and_csv_exports(self) -> None:
        papers = [
            {
                "title": "Survey on Transformers.",
                "authors": "Ada Lovelace, Alan Turing",
                "year": 2024,
                "citations": 12,
                "venue": "IEEE Access",
                "url": "https://doi.org/10.1109/example",
                "abstract": "Transformer review.",
            }
        ]
        ref = format_apa_reference(papers[0], 1)
        self.assertIn("[1] Ada Lovelace, Alan Turing (2024).", ref)
        bib = papers_to_bibtex(papers)
        self.assertIn("@article{lovelace2024_1,", bib)
        self.assertIn("doi = {10.1109/example},", bib)
        csv_data = papers_to_csv_bytes(papers_to_dataframe(papers))
        self.assertIn(b"Survey on Transformers.", csv_data)


class TestGeminiAndReportExporter(unittest.TestCase):
    def test_missing_api_key_raises_error(self) -> None:
        with self.assertRaises(GeminiServiceError):
            analyze_papers("Healthcare AI", [{"title": "Paper 1"}], api_key="")

    def test_analyze_and_generate_with_mock_client(self) -> None:
        mock_payload = {
            "paper_summaries": [
                {
                    "paper_index": 1,
                    "title": "Paper 1",
                    "objective": "Test objective",
                    "methodology": "CNN",
                    "key_findings": "95% accuracy",
                    "limitations": "Small dataset",
                }
            ],
            "common_themes": [
                {
                    "theme": "Deep Learning",
                    "description": "Widely adopted.",
                    "supporting_papers": [1],
                }
            ],
            "research_gaps": [
                {
                    "gap": "External validation",
                    "explanation": "Lacks multi-center trials.",
                    "future_direction": "Run prospective studies.",
                }
            ],
        }
        fake_client = MagicMock()
        fake_client.models.generate_content.side_effect = [
            SimpleNamespace(text=f"```json\n{json.dumps(mock_payload)}\n```"),
            SimpleNamespace(text="## Abstract\nA concise survey [1]."),
        ]

        papers = [
            {
                "title": "Paper 1",
                "authors": "A. Researcher",
                "year": 2024,
                "citations": 10,
                "venue": "Nature Medicine",
                "url": "https://doi.org/10.1000/1",
                "abstract": "Study on medical imaging.",
            }
        ]

        analysis = analyze_papers("Medical AI", papers, api_key="test", client=fake_client)
        self.assertEqual(analysis["common_themes"][0]["theme"], "Deep Learning")

        survey = generate_literature_survey(
            "Medical AI", papers, api_key="test", analysis=analysis, client=fake_client
        )
        self.assertIn("## Abstract", survey)

        report_md = build_full_markdown_report("Medical AI", survey, papers, analysis)
        self.assertIn("# Literature Survey: Medical AI", report_md)
        self.assertIn("## References", report_md)

        report_html = markdown_to_printable_html(report_md, title="Medical AI Survey")
        self.assertIn("<!DOCTYPE html>", report_html)
        self.assertIn("<h1>Literature Survey: Medical AI</h1>", report_html)

        docx_bytes = markdown_to_docx_bytes(report_md, title="Medical AI Survey")
        with zipfile.ZipFile(io.BytesIO(docx_bytes), "r") as zf:
            self.assertIn("word/document.xml", zf.namelist())

    def test_qa_and_demo_data_and_arxiv_client(self) -> None:
        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = SimpleNamespace(
            text="Paper [1] uses CNNs."
        )
        papers = get_demo_papers()
        answer = answer_paper_question(
            "Clinical LLMs",
            papers,
            "What methods are used?",
            [],
            api_key="test",
            client=fake_client,
        )
        self.assertIn("[1]", answer)
        self.assertGreaterEqual(len(get_demo_analysis()["paper_summaries"]), 1)
        self.assertIn("## Abstract", get_demo_survey_markdown())

        sample_atom = b"""<?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
          <entry>
            <id>http://arxiv.org/abs/2401.00001v1</id>
            <published>2024-01-10T00:00:00Z</published>
            <title>Sample arXiv Paper</title>
            <summary>Sample summary text.</summary>
            <author><name>Alice Researcher</name></author>
            <arxiv:primary_category term="cs.CL"/>
          </entry>
        </feed>"""
        with patch("src.arxiv_client.requests.get") as mock_get:
            mock_resp = MagicMock()
            mock_resp.raise_for_status.return_value = None
            mock_resp.content = sample_atom
            mock_get.return_value = mock_resp
            arxiv_papers = search_arxiv_papers("llm", max_results=5)
            self.assertEqual(len(arxiv_papers), 1)
            self.assertEqual(arxiv_papers[0]["venue"], "arXiv (cs.CL)")
            self.assertEqual(arxiv_papers[0]["year"], 2024)


class TestMLEngine(unittest.TestCase):
    def test_topic_relevance_and_qa_ranking(self) -> None:
        papers = get_demo_papers()
        scores = compute_topic_relevance(papers, "retrieval augmented generation clinical guidelines")
        self.assertEqual(len(scores), len(papers))
        # Demo paper [3] (index 2) is specifically about RAG for clinical decision support.
        self.assertEqual(scores.index(max(scores)), 2)

        ranked = rank_papers_for_question("radiology chest radiograph workflow", papers, top_k=2)
        self.assertEqual(len(ranked), 2)
        # Demo paper [5] (1-based index 5) is specifically about prospective radiology reporting.
        self.assertEqual(ranked[0][0], 5)
        self.assertGreater(ranked[0][2], ranked[1][2])

    def test_cluster_papers_produces_clusters_and_2d_projection(self) -> None:
        papers = get_demo_papers()
        res = cluster_papers(papers, n_clusters=2)
        points_df = res["points_df"]
        self.assertEqual(len(points_df), len(papers))
        self.assertEqual(len(res["clusters"]), 2)
        self.assertIn("x", points_df.columns)
        self.assertIn("y", points_df.columns)
        self.assertIsNotNone(res["silhouette"])

    def test_qa_preserves_original_paper_indices(self) -> None:
        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = SimpleNamespace(
            text="Grounded in [5]."
        )
        papers = get_demo_papers()
        answer_paper_question(
            "Clinical LLMs",
            [papers[4]],
            "What happened in radiology?",
            [],
            api_key="test",
            client=fake_client,
            paper_indices=[5],
        )
        sent_prompt = fake_client.models.generate_content.call_args.kwargs["contents"]
        self.assertIn("Paper [5]", sent_prompt)


def _corpus() -> list[dict]:
    """Three small papers used across the verification tests."""
    return [
        {
            "openalex_id": "W1",
            "title": "Retrieval Augmented Clinical Triage",
            "authors": "A. Researcher",
            "year": 2024,
            "citations": 12,
            "venue": "Journal of Clinical AI",
            "url": "https://doi.org/10.1000/one",
            "abstract": (
                "Hallucinations limit standalone language models in clinical triage. We evaluate "
                "retrieval-augmented generation grounded in hospital guidelines across 1,200 "
                "simulated vignettes. Grounded retrieval reduced unsupported clinical claims by "
                "62% compared with zero-shot prompting."
            ),
        },
        {
            "openalex_id": "W2",
            "title": "Benchmarking Medical Question Answering",
            "authors": "B. Researcher",
            "year": 2023,
            "citations": 90,
            "venue": "Medical AI Letters",
            "url": "https://doi.org/10.1000/two",
            "abstract": (
                "We curate a benchmark of six medical question answering datasets and propose a "
                "clinician evaluation framework covering scientific consensus and potential harm. "
                "Instruction tuning improves exam accuracy yet performance still trails clinicians."
            ),
        },
        {
            "openalex_id": "W3",
            "title": "A Paper Without An Abstract",
            "authors": "C. Researcher",
            "year": 2022,
            "citations": 3,
            "venue": "Unknown Venue",
            "url": "https://arxiv.org/abs/2201.00001",
            "abstract": "No abstract available.",
        },
    ]


class TestClaimVerification(unittest.TestCase):
    def test_claim_quoting_the_cited_abstract_is_supported(self) -> None:
        result = verify_claim(
            "Grounded retrieval reduced unsupported clinical claims by 62% compared with zero-shot "
            "prompting [1].",
            _corpus(),
        )
        self.assertEqual(result.status, SUPPORTED)
        self.assertEqual(result.paper_indices, [1])

    def test_citation_outside_the_retrieved_corpus_is_unsupported(self) -> None:
        result = verify_claim("Instruction tuning improves exam accuracy [7].", _corpus())
        self.assertEqual(result.status, UNSUPPORTED)
        self.assertIn("7", result.reason)
        self.assertIn("was not in the retrieved set", result.reason)

    def test_citation_to_the_wrong_paper_is_unsupported(self) -> None:
        result = verify_claim(
            "We curate a benchmark of six medical question answering datasets and propose a "
            "clinician evaluation framework [1].",
            _corpus(),
        )
        self.assertEqual(result.status, UNSUPPORTED)

    def test_fabricated_figure_is_unsupported_even_with_a_good_citation(self) -> None:
        result = verify_claim(
            "Grounded retrieval reduced unsupported clinical claims by 94% compared with zero-shot "
            "prompting [1].",
            _corpus(),
        )
        self.assertEqual(result.status, UNSUPPORTED)
        self.assertIn("94", result.reason)

    def test_uncited_claim_that_matches_one_paper_is_supported(self) -> None:
        result = verify_claim(
            "Grounded retrieval reduced unsupported clinical claims by 62% compared with zero-shot "
            "prompting.",
            _corpus(),
        )
        self.assertEqual(result.status, SUPPORTED)

    def test_uncited_claim_with_no_match_is_unsupported(self) -> None:
        result = verify_claim("Quantum annealing improves rice yields in flooded paddies.", _corpus())
        self.assertEqual(result.status, UNSUPPORTED)
        self.assertIn("no citation", result.reason)

    def test_citation_ranges_and_lists_are_parsed(self) -> None:
        valid, invalid = parse_citation_indices("As shown [1, 3] and [2-3] but not [9].", 3)
        self.assertEqual(valid, [1, 2, 3])
        self.assertEqual(invalid, [9])

    def test_summary_line_counts_claims_and_failures(self) -> None:
        report = verify_survey(
            "Grounded retrieval reduced unsupported clinical claims by 62% [1].\n"
            "Quantum annealing improves rice yields [2].\n",
            _corpus(),
        )
        self.assertEqual(report.total, 2)
        self.assertEqual(report.unsupported, 1)
        self.assertIn("2 claims, 1 unsupported", report.summary_line())

    def test_headings_notes_and_table_headers_are_not_claims(self) -> None:
        pairs = split_markdown_claims(
            "## Abstract\n"
            "*Note:* none of the abstracts states a limitation.\n"
            "| Ref | Title | Year |\n"
            "| :--- | :--- | :--- |\n"
            "| [1] | Retrieval Augmented Clinical Triage | 2024 |\n"
        )
        self.assertEqual(len(pairs), 1)
        self.assertTrue(pairs[0][1].startswith("[1]"))

    def test_analysis_field_with_unsupported_text_is_flagged(self) -> None:
        analysis = {
            "paper_summaries": [
                {
                    "paper_index": 1,
                    "title": "Retrieval Augmented Clinical Triage",
                    "objective": "Evaluate retrieval-augmented generation grounded in hospital guidelines.",
                    "methodology": "Evaluated on 50,000 intensive care admissions at a national registry.",
                    "key_findings": "Reduced unsupported clinical claims by 62%.",
                    "limitations": "Not stated in the abstract.",
                }
            ],
            "common_themes": [],
            "research_gaps": [],
        }
        report = verify_analysis(analysis, _corpus())
        self.assertEqual(report.get("summary:1:methodology").status, UNSUPPORTED)
        self.assertEqual(report.get("summary:1:objective").status, SUPPORTED)
        self.assertIsNone(report.get("summary:1:limitations"))

    def test_merge_reports_adds_up(self) -> None:
        first = verify_survey(
            "Grounded retrieval reduced unsupported clinical claims by 62% [1].", _corpus()
        )
        second = verify_survey("Quantum annealing improves rice yields [2].", _corpus())
        merged = merge_reports(first, second, None)
        self.assertEqual(merged.total, 2)
        self.assertEqual(merged.unsupported, 1)


class TestExtractiveSurvey(unittest.TestCase):
    def test_analysis_schema_matches_the_gemini_schema(self) -> None:
        analysis = build_extractive_analysis("clinical language models", get_demo_papers())
        for key in ("paper_summaries", "common_themes", "research_gaps"):
            self.assertIn(key, analysis)
        summary = analysis["paper_summaries"][0]
        for field_name in (
            "paper_index",
            "title",
            "objective",
            "methodology",
            "key_findings",
            "limitations",
        ):
            self.assertIn(field_name, summary)

    def test_every_survey_claim_carries_a_citation(self) -> None:
        papers = get_demo_papers()
        survey = build_extractive_survey("clinical language models", papers)
        for _section, claim in split_markdown_claims(survey):
            self.assertRegex(claim, r"\[\d", f"claim without a citation: {claim}")

    def test_extractive_output_has_no_unsupported_claims(self) -> None:
        papers = get_demo_papers()
        analysis = build_extractive_analysis("clinical language models", papers)
        survey = build_extractive_survey("clinical language models", papers, analysis)
        report = verify_outputs(analysis, survey, papers)
        self.assertGreater(report.total, 10)
        self.assertEqual(report.unsupported, 0, [c.text for c in report.unsupported_claims])

    def test_paper_without_an_abstract_is_flagged_and_not_quoted(self) -> None:
        papers = _corpus()
        _with_abstract, without_abstract = split_papers_by_abstract(papers)
        self.assertEqual([index for index, _ in without_abstract], [3])
        self.assertFalse(has_abstract(papers[2]))
        analysis = build_extractive_analysis("clinical triage", papers)
        self.assertEqual(analysis["paper_summaries"][2]["key_findings"], NOT_STATED["key_findings"])
        survey = build_extractive_survey("clinical triage", papers, analysis)
        self.assertIn("no abstract", survey.lower())

    def test_empty_corpus_returns_a_note_instead_of_raising(self) -> None:
        survey = build_extractive_survey("clinical triage", [])
        self.assertIn("no papers were retrieved", survey)
        self.assertEqual(build_extractive_analysis("clinical triage", [])["paper_summaries"], [])

    def test_theme_headings_are_phrases_with_their_papers(self) -> None:
        analysis = build_extractive_analysis(DEMO_TOPIC, get_demo_papers())
        self.assertTrue(analysis["common_themes"])
        for theme in analysis["common_themes"]:
            self.assertGreaterEqual(len(str(theme["theme"]).split()), 2, theme["theme"])
            self.assertTrue(theme.get("supporting_papers"))

    def test_extractive_question_answers_quote_a_cited_paper(self) -> None:
        answer = answer_extractive_question(
            "clinical triage",
            get_demo_papers(),
            "How much did grounded retrieval reduce unsupported claims?",
        )
        self.assertIn("[3]", answer)


class TestRetrievalEval(unittest.TestCase):
    def test_precision_and_recall_math(self) -> None:
        self.assertEqual(precision_at_k(["a", "b", "c"], ["a", "c"], 2), 0.5)
        self.assertEqual(recall_at_k(["a", "b", "c"], ["a", "c"], 2), 0.5)
        self.assertEqual(precision_at_k([], ["a"], 5), 0.0)
        self.assertEqual(recall_at_k(["a"], [], 5), 0.0)

    def test_evaluate_scores_a_retriever(self) -> None:
        corpus = [
            {"openalex_id": f"P{i}", "title": f"Paper {i}", "abstract": "text"} for i in range(1, 6)
        ]
        queries = [{"query": "q", "relevant": ["P1", "P2"]}]
        perfect = evaluate(corpus, queries, k=2, retriever=lambda query, k: ["P1", "P2"])
        self.assertAlmostEqual(perfect.precision, 1.0)
        self.assertAlmostEqual(perfect.recall, 1.0)
        empty = evaluate(corpus, queries, k=2, retriever=lambda query, k: [])
        self.assertAlmostEqual(empty.precision, 0.0)
        self.assertAlmostEqual(empty.recall, 0.0)
        self.assertEqual(empty.results[0].missed, ["P1", "P2"])

    def test_missing_eval_file_raises_a_clear_error(self) -> None:
        with self.assertRaises(RetrievalEvalError) as ctx:
            load_eval_set("/tmp/definitely-not-here/retrieval_queries.json")
        self.assertIn("not found", str(ctx.exception))

    def test_packaged_eval_set_runs_on_the_current_retriever(self) -> None:
        report = run_retrieval_eval()
        self.assertGreaterEqual(report.corpus_size, 20)
        self.assertEqual(len(report.scored_queries), 10)
        self.assertGreaterEqual(report.precision, 0.0)
        self.assertLessEqual(report.precision, 1.0)
        self.assertGreaterEqual(report.recall, 0.0)
        self.assertLessEqual(report.recall, 1.0)
        self.assertIn("precision@", report.summary_line())


class TestRobustness(unittest.TestCase):
    def test_same_paper_from_two_sources_is_merged_not_dropped(self) -> None:
        papers = [
            {
                "title": "Clinical RAG",
                "url": "https://doi.org/10.1000/xyz",
                "abstract": "No abstract available.",
                "citations": 2,
                "year": 2024,
                "authors": "A. Author",
                "venue": "Journal",
                "openalex_id": "W1",
            },
            {
                "title": "Clinical RAG",
                "url": "https://arxiv.org/abs/2401.00001v2",
                "abstract": "Grounded retrieval reduces unsupported claims by 62%.",
                "citations": 9,
                "year": 2024,
                "authors": "A. Author",
                "venue": "arXiv (cs.CL)",
                "openalex_id": "http://arxiv.org/abs/2401.00001v2",
            },
        ]
        merged = deduplicate_papers(papers)
        self.assertEqual(len(merged), 1)
        self.assertIn("62%", merged[0]["abstract"])
        self.assertEqual(merged[0]["citations"], 9)

    def test_paper_without_abstract_survives_the_dataframe(self) -> None:
        df = papers_to_dataframe([{"title": "Bare paper", "abstract": None}], topic="bare paper")
        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]["abstract"], "No abstract available.")
        self.assertEqual(df.iloc[0]["authors"], "Unknown Authors")

    @patch("src.openalex_client.time.sleep", return_value=None)
    @patch("src.openalex_client.requests.get")
    def test_openalex_retries_once_on_rate_limit(self, mock_get: MagicMock, _sleep: MagicMock) -> None:
        limited = MagicMock(status_code=429)
        ok = MagicMock(status_code=200)
        ok.raise_for_status.return_value = None
        ok.json.return_value = {"results": []}
        mock_get.side_effect = [limited, ok]
        self.assertEqual(search_openalex_papers("ai"), [])
        self.assertEqual(mock_get.call_count, 2)

    @patch("src.openalex_client.time.sleep", return_value=None)
    @patch("src.openalex_client.requests.get")
    def test_openalex_timeout_gives_a_readable_error(self, mock_get: MagicMock, _sleep: MagicMock) -> None:
        mock_get.side_effect = requests.exceptions.Timeout("timed out")
        with self.assertRaises(OpenAlexError) as ctx:
            search_openalex_papers("ai")
        self.assertIn("did not answer", str(ctx.exception))

    @patch("src.arxiv_client.requests.get")
    def test_arxiv_invalid_xml_raises_arxiv_error(self, mock_get: MagicMock) -> None:
        bad = MagicMock(status_code=200)
        bad.raise_for_status.return_value = None
        bad.content = b"<not-a-feed>"
        mock_get.return_value = bad
        with self.assertRaises(ArxivError):
            search_arxiv_papers("ai")

    def test_clustering_survives_papers_without_abstracts(self) -> None:
        papers = [
            {"title": "Alpha", "abstract": "No abstract available."},
            {"title": "Beta", "abstract": "No abstract available."},
        ]
        result = cluster_papers(papers, n_clusters=2)
        self.assertEqual(len(result["points_df"]), 2)

    def test_rate_limit_detection_helper(self) -> None:
        self.assertTrue(looks_like_rate_limit("429 RESOURCE_EXHAUSTED: quota exceeded"))
        self.assertTrue(looks_like_rate_limit("You exceeded your current quota"))
        self.assertFalse(looks_like_rate_limit("API key not valid"))

    def test_report_carries_verification_and_evaluation_appendices(self) -> None:
        papers = get_demo_papers()
        report_md = build_full_markdown_report(
            "Clinical LLMs",
            "## Abstract\nGrounded retrieval reduced unsupported clinical claims by 62% [3].",
            papers,
            None,
            verification_markdown="## Appendix: Claim verification\n\n**2 claims, 0 unsupported**",
            retrieval_eval_markdown="## Appendix: Retrieval evaluation\n\n**precision@5 0.50**",
        )
        self.assertIn("## Appendix: Claim verification", report_md)
        self.assertIn("## Appendix: Retrieval evaluation", report_md)
        self.assertLess(
            report_md.index("## Appendix: Claim verification"), report_md.index("## References")
        )


if __name__ == "__main__":
    unittest.main()
