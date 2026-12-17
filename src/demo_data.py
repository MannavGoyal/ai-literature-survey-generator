"""Offline demo dataset so the application can be demonstrated without API keys or internet."""

from __future__ import annotations

DEMO_TOPIC = "Large Language Models in Clinical Diagnosis"


def get_demo_papers() -> list[dict]:
    """Return realistic sample academic papers for offline demonstration."""
    return [
        {
            "openalex_id": "https://openalex.org/W4385000001",
            "title": "Large Language Models Encode Clinical Knowledge",
            "authors": "Karan Singhal, Shekoofeh Azizi, Tao Tu, S. Sara Mahdavi, Jason Wei, et al.",
            "year": 2023,
            "citations": 1420,
            "venue": "Nature",
            "url": "https://doi.org/10.1038/s41586-023-06291-2",
            "abstract": (
                "Large language models have demonstrated strong capabilities in natural language "
                "understanding, yet their utility in clinical medicine requires rigorous evaluation. "
                "We curate MultiMedQA, a benchmark combining six existing medical question answering "
                "datasets with HealthSearchQA, and propose a human evaluation framework covering "
                "scientific consensus, comprehension, and potential harm. Instruction prompt tuning "
                "of PaLM yields Med-PaLM, achieving strong exam accuracy while highlighting gaps "
                "compared with practicing clinicians."
            ),
        },
        {
            "openalex_id": "https://openalex.org/W4385000002",
            "title": "Capabilities of GPT-4 on Medical Challenge Problems",
            "authors": "Harsha Nori, Nicholas King, Scott Mayer McKinney, Dean Carignan, Eric Horvitz",
            "year": 2023,
            "citations": 980,
            "venue": "arXiv (cs.CL)",
            "url": "https://arxiv.org/abs/2303.13375",
            "abstract": (
                "We evaluate GPT-4 without specialized prompt crafting on the United States Medical "
                "Licensing Examination (USMLE) and MultiMedQA benchmarks. GPT-4 exceeds the passing "
                "score on USMLE by over 20 points and outperforms earlier general-purpose models. "
                "We also analyze calibration, explanation quality, and risks of hallucinated citations "
                "or overconfident clinical recommendations in real-world workflows."
            ),
        },
        {
            "openalex_id": "https://openalex.org/W4385000003",
            "title": "Retrieval-Augmented Generation for Clinical Decision Support",
            "authors": "Elena Martinez, David Chen, Priya Nair, Lucas Weber",
            "year": 2024,
            "citations": 215,
            "venue": "Journal of Biomedical Informatics",
            "url": "https://doi.org/10.1016/j.jbi.2024.104512",
            "abstract": (
                "Hallucinations and outdated parametric knowledge limit standalone large language "
                "models in clinical decision support. We investigate retrieval-augmented generation "
                "(RAG) grounded in peer-reviewed clinical guidelines and hospital formularies across "
                "1,200 simulated diagnostic vignettes. Grounded RAG reduces unsupported clinical "
                "claims by 62% compared with zero-shot prompting while preserving diagnostic recall."
            ),
        },
        {
            "openalex_id": "https://openalex.org/W4385000004",
            "title": "Fairness and Demographic Bias in Medical Language Models",
            "authors": "Amina Patel, Marcus Johnson, Sofia Rossi, Wei Zhang",
            "year": 2024,
            "citations": 164,
            "venue": "NPJ Digital Medicine",
            "url": "https://doi.org/10.1038/s41746-024-01089-w",
            "abstract": (
                "Clinical language models deployed for triage and differential diagnosis may reflect "
                "biases present in training corpora. Using counterfactual patient vignettes varying "
                "age, sex, and socioeconomic attributes, we audit four foundation models across "
                "cardiology and emergency medicine scenarios. Significant disparities emerge in "
                "diagnostic urgency recommendations, underscoring the need for bias auditing before "
                "clinical deployment."
            ),
        },
        {
            "openalex_id": "https://openalex.org/W4385000005",
            "title": "Prospective Evaluation of Multimodal LLMs in Radiology Reporting",
            "authors": "Hiroshi Tanaka, Claire Dubois, Samuel Okafor, Hannah Kim",
            "year": 2025,
            "citations": 88,
            "venue": "Radiology: Artificial Intelligence",
            "url": "https://doi.org/10.1148/ryai.240118",
            "abstract": (
                "Most evaluations of medical LLMs rely on retrospective multiple-choice exams rather "
                "than live clinical workflows. In this prospective study across two academic hospitals, "
                "a multimodal LLM drafted preliminary chest radiograph reports reviewed by board-certified "
                "radiologists. Draft assistance reduced reporting time by 24%, though error detection "
                "for subtle pneumothorax and pediatric cases still required clinician oversight."
            ),
        },
    ]


def get_demo_analysis() -> dict:
    """Return pre-computed structured analysis matching the demo papers."""
    return {
        "paper_summaries": [
            {
                "paper_index": 1,
                "title": "Large Language Models Encode Clinical Knowledge",
                "objective": "Benchmark LLM medical knowledge and propose a clinician-aligned human evaluation framework.",
                "methodology": "Evaluated PaLM and instruction-tuned Med-PaLM on MultiMedQA with clinician rubrics.",
                "key_findings": "Instruction prompt tuning substantially improves medical QA accuracy and safety.",
                "limitations": "Performance still trails practicing clinicians on nuanced clinical reasoning.",
            },
            {
                "paper_index": 2,
                "title": "Capabilities of GPT-4 on Medical Challenge Problems",
                "objective": "Assess zero-shot general-purpose GPT-4 performance on USMLE and MultiMedQA.",
                "methodology": "Evaluated GPT-4 on standardized medical licensing exams and calibration metrics.",
                "key_findings": "Exceeded USMLE passing thresholds by over 20 points without domain fine-tuning.",
                "limitations": "Hallucination risk and overconfidence remain barriers for unsupervised clinical use.",
            },
            {
                "paper_index": 3,
                "title": "Retrieval-Augmented Generation for Clinical Decision Support",
                "objective": "Reduce clinical hallucinations by grounding LLM outputs in authoritative medical guidelines.",
                "methodology": "Tested RAG pipelines over clinical guidelines across 1,200 diagnostic vignettes.",
                "key_findings": "Grounded retrieval cut unsupported clinical claims by 62% while keeping recall high.",
                "limitations": "Evaluated on simulated vignettes rather than live electronic health record workflows.",
            },
            {
                "paper_index": 4,
                "title": "Fairness and Demographic Bias in Medical Language Models",
                "objective": "Quantify demographic biases in triage and diagnostic recommendations by medical LLMs.",
                "methodology": "Counterfactual vignette auditing across four models in cardiology and emergency care.",
                "key_findings": "Models showed measurable disparities in urgency scoring across demographic groups.",
                "limitations": "Synthetic counterfactual cases may not capture full real-world clinical complexity.",
            },
            {
                "paper_index": 5,
                "title": "Prospective Evaluation of Multimodal LLMs in Radiology Reporting",
                "objective": "Measure workflow efficiency and diagnostic safety of multimodal LLM drafting in live radiology.",
                "methodology": "Prospective two-hospital study with radiologist review of AI-drafted chest X-ray reports.",
                "key_findings": "Reduced reporting time by 24% when paired with radiologist verification.",
                "limitations": "Missed subtle findings and pediatric edge cases without human oversight.",
            },
        ],
        "common_themes": [
            {
                "theme": "Shift from Exam Benchmarks to Grounded Clinical Workflows",
                "description": (
                    "Early studies established medical exam competence [1, 2], whereas recent work focuses "
                    "on retrieval grounding [3] and prospective hospital workflow integration [5]."
                ),
                "supporting_papers": [1, 2, 3, 5],
            },
            {
                "theme": "Safety, Hallucination Mitigation, and Algorithmic Fairness",
                "description": (
                    "Across both general and domain-tuned models, researchers highlight hallucination risks [2], "
                    "the benefit of guideline-grounded RAG [3], and demographic bias in triage [4]."
                ),
                "supporting_papers": [2, 3, 4],
            },
        ],
        "research_gaps": [
            {
                "gap": "Scarcity of Multi-Center Prospective Clinical Trials",
                "explanation": "Most evaluations still rely on static QA datasets or simulated vignettes rather than real patient care [1, 2, 3].",
                "future_direction": "Conduct longitudinal multi-hospital trials measuring patient outcomes alongside clinician time savings [5].",
            },
            {
                "gap": "Standardized Bias and Calibration Auditing",
                "explanation": "Demographic disparities and overconfident errors remain under-tested prior to deployment [2, 4].",
                "future_direction": "Integrate automated counterfactual fairness checks and uncertainty calibration before clinical rollout.",
            },
        ],
    }


def get_demo_survey_markdown() -> str:
    """Return a structured demo literature survey matching the demo papers."""
    return """## Abstract
Large Language Models (LLMs) have progressed rapidly from answering standardized medical licensing questions to assisting in clinical decision support and radiology drafting. This survey synthesizes five representative studies spanning foundational medical question answering [1, 2], retrieval-augmented clinical grounding [3], demographic fairness auditing [4], and prospective multimodal hospital evaluation [5]. Across the reviewed literature, instruction tuning and retrieval augmentation substantially improve accuracy and factual grounding, while demographic bias, hallucination risks, and limited prospective validation remain key barriers to autonomous deployment.

## 1. Introduction and Scope
Clinical diagnosis requires integrating heterogeneous patient histories, laboratory findings, and up-to-date medical guidelines under strict safety constraints. Recent advances in transformer-based LLMs have prompted widespread investigation into their diagnostic reasoning capabilities. This review examines five studies published between 2023 and 2025 covering benchmark evaluation, grounding architectures, safety auditing, and clinical workflow trials.

## 2. Thematic Synthesis of Reviewed Literature
### 2.1 Medical Exam Competence and Domain Adaptation
Foundational evaluations showed that both instruction-tuned medical models such as Med-PaLM [1] and general frontier models such as GPT-4 [2] achieve strong performance on MultiMedQA and USMLE challenge problems. However, clinician-led evaluations revealed persistent gaps in nuanced reasoning and calibrated uncertainty [1, 2].

### 2.2 Grounding via Retrieval-Augmented Generation
To address hallucinations and stale parametric knowledge, retrieval-augmented generation (RAG) integrates peer-reviewed clinical guidelines directly into prompt context. Experimental results across 1,200 diagnostic vignettes demonstrated a 62% reduction in unsupported clinical claims without sacrificing diagnostic recall [3].

### 2.3 Fairness, Multimodal Integration, and Clinical Oversight
Counterfactual vignette audits exposed demographic disparities in triage urgency across cardiology and emergency scenarios [4]. Meanwhile, prospective deployment of a multimodal LLM in chest radiograph reporting accelerated drafting by 24% while confirming that clinician oversight remains essential for subtle and pediatric findings [5].

## 3. Comparative Summary Table
| Ref | Title | Year | Focus / Methodology | Key Contribution |
| :--- | :--- | :--- | :--- | :--- |
| [1] | Large Language Models Encode Clinical Knowledge | 2023 | MultiMedQA & instruction prompt tuning | Introduced clinician evaluation framework and Med-PaLM |
| [2] | Capabilities of GPT-4 on Medical Challenge Problems | 2023 | Zero-shot USMLE & calibration audit | Exceeded USMLE passing score by 20+ points |
| [3] | Retrieval-Augmented Generation for Clinical Decision Support | 2024 | Guideline-grounded RAG (1,200 vignettes) | Reduced unsupported clinical claims by 62% |
| [4] | Fairness and Demographic Bias in Medical Language Models | 2024 | Counterfactual demographic vignette audit | Identified triage urgency disparities across groups |
| [5] | Prospective Evaluation of Multimodal LLMs in Radiology Reporting | 2025 | Two-hospital prospective radiology workflow | Cut reporting time by 24% under clinician review |

## 4. Common Trends and Research Gaps
Three major gaps emerge across the reviewed studies:
- **Over-reliance on retrospective benchmarks:** Exam accuracy does not guarantee safe real-world triage or differential diagnosis [1, 2, 5].
- **Incomplete bias and calibration governance:** Demographic disparities require systematic pre-deployment auditing [4].
- **Human-in-the-loop dependency:** Even multimodal systems with RAG or workflow integration require specialist verification for rare or subtle presentations [3, 5].

## 5. Future Research Directions
1. **Multi-center prospective trials** measuring clinical outcomes rather than proxy exam scores [5].
2. **Guideline-synchronized RAG with verifiable citations** integrated into EHR systems [3].
3. **Standardized fairness and uncertainty benchmarks** prior to clinical certification [4].

## 6. Conclusion
LLMs demonstrate clear potential as clinician-assisting tools in medical diagnosis and reporting, particularly when grounded with retrieval augmentation [3] and evaluated in prospective human-in-the-loop workflows [5]. Addressing prospective clinical validation and demographic fairness [4] will be decisive for safe real-world adoption."""


def answer_demo_question(question: str) -> str:
    """Provide an offline demo answer grounded in the demo dataset."""
    q_lower = question.lower()
    if "gap" in q_lower or "limitation" in q_lower:
        return (
            "In the reviewed demo papers, the main research gaps are: (1) heavy reliance on "
            "retrospective exam benchmarks rather than live prospective hospital trials [1, 2, 5], "
            "(2) demographic bias in triage urgency recommendations [4], and (3) remaining hallucination "
            "risks that require RAG grounding and clinician oversight [2, 3, 5]."
        )
    if "rag" in q_lower or "hallucination" in q_lower:
        return (
            "Paper [3] evaluated retrieval-augmented generation (RAG) grounded in peer-reviewed "
            "clinical guidelines across 1,200 diagnostic vignettes and found it reduced unsupported "
            "clinical claims by 62% compared with zero-shot prompting."
        )
    return (
        "*(Offline Demo Mode)* Based on the 5 sample papers, Med-PaLM [1] and GPT-4 [2] show strong "
        "medical QA accuracy, RAG reduces unsupported claims by 62% [3], counterfactual audits highlight "
        "fairness risks [4], and prospective multimodal radiology drafting saves 24% reporting time "
        "with radiologist oversight [5]. Add a Gemini API key to ask live custom questions."
    )
