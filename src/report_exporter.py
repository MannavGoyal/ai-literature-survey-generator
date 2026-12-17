"""Report assembly and export helpers (Markdown and printable HTML)."""

from __future__ import annotations

import html
import io
import re
import zipfile
from datetime import date

from src.paper_processor import format_apa_reference


def build_full_markdown_report(
    topic: str,
    survey_markdown: str,
    papers: list[dict],
    analysis: dict | None = None,
    verification_markdown: str = "",
    retrieval_eval_markdown: str = "",
) -> str:
    """Assemble the complete literature survey report with references in Markdown.

    ``verification_markdown`` and ``retrieval_eval_markdown`` are already
    formatted appendix sections (see ``claim_verification`` and
    ``retrieval_eval``); the exporter only places them in the document.
    """
    clean_topic = topic.strip() or "Research Literature Survey"
    generated_on = date.today().isoformat()

    sections = [
        f"# Literature Survey: {clean_topic}",
        f"*Generated on {generated_on} | Papers reviewed: {len(papers)}*",
        "",
        survey_markdown.strip(),
        "",
    ]

    if analysis and analysis.get("paper_summaries"):
        sections.append("## Appendix: Individual Paper Summaries")
        sections.append("")
        for item in analysis["paper_summaries"]:
            idx = item.get("paper_index", "")
            title = item.get("title", "Untitled Paper")
            sections.append(f"### [{idx}] {title}")
            sections.append(f"- **Objective:** {item.get('objective', 'N/A')}")
            sections.append(f"- **Methodology:** {item.get('methodology', 'N/A')}")
            sections.append(f"- **Key Findings:** {item.get('key_findings', 'N/A')}")
            sections.append(f"- **Limitations:** {item.get('limitations', 'N/A')}")
            sections.append("")

    if verification_markdown.strip():
        sections.append(verification_markdown.strip())
        sections.append("")

    if retrieval_eval_markdown.strip():
        sections.append(retrieval_eval_markdown.strip())
        sections.append("")

    sections.append("## References")
    sections.append("")
    for idx, paper in enumerate(papers, start=1):
        sections.append(format_apa_reference(paper, idx))
        sections.append("")

    return "\n".join(sections).strip() + "\n"


def _render_inline_markdown(text: str) -> str:
    """Escape HTML and convert basic inline Markdown (bold, italics, links, code)."""
    escaped = html.escape(text)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", escaped)
    escaped = re.sub(
        r"\[([^\]]+)\]\((https?://[^)]+)\)",
        r'<a href="\2" target="_blank" rel="noopener noreferrer">\1</a>',
        escaped,
    )
    return escaped


def markdown_to_printable_html(markdown_text: str, title: str = "Literature Survey") -> str:
    """Convert Markdown report text into a clean standalone printable HTML document."""
    lines = markdown_text.splitlines()
    html_parts: list[str] = []
    in_list = False
    in_table = False
    table_header_done = False

    def close_open_blocks() -> None:
        nonlocal in_list, in_table, table_header_done
        if in_list:
            html_parts.append("</ul>")
            in_list = False
        if in_table:
            html_parts.append("</tbody></table>")
            in_table = False
            table_header_done = False

    for raw_line in lines:
        line = raw_line.strip()

        if not line:
            close_open_blocks()
            continue

        # Markdown table row
        if line.startswith("|") and line.endswith("|"):
            if in_list:
                html_parts.append("</ul>")
                in_list = False
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(re.fullmatch(r":?-+:?", c) for c in cells if c):
                continue
            if not in_table:
                in_table = True
                table_header_done = False
                html_parts.append("<table><thead><tr>")
                for cell in cells:
                    html_parts.append(f"<th>{_render_inline_markdown(cell)}</th>")
                html_parts.append("</tr></thead><tbody>")
                table_header_done = True
            else:
                tag = "td" if table_header_done else "th"
                html_parts.append("<tr>")
                for cell in cells:
                    html_parts.append(f"<{tag}>{_render_inline_markdown(cell)}</{tag}>")
                html_parts.append("</tr>")
            continue

        if in_table:
            close_open_blocks()

        # Headings
        heading_match = re.match(r"^(#{1,4})\s+(.*)$", line)
        if heading_match:
            close_open_blocks()
            level = len(heading_match.group(1))
            html_parts.append(f"<h{level}>{_render_inline_markdown(heading_match.group(2))}</h{level}>")
            continue

        # Bullet list item
        if line.startswith("- ") or line.startswith("* "):
            if not in_list:
                html_parts.append("<ul>")
                in_list = True
            html_parts.append(f"<li>{_render_inline_markdown(line[2:])}</li>")
            continue

        close_open_blocks()
        html_parts.append(f"<p>{_render_inline_markdown(line)}</p>")

    close_open_blocks()
    body = "\n".join(html_parts)
    safe_title = html.escape(title)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{safe_title}</title>
  <style>
    body {{
      font-family: "Segoe UI", Roboto, Georgia, serif;
      line-height: 1.65;
      color: #1f2937;
      max-width: 900px;
      margin: 2.5rem auto;
      padding: 0 1.5rem;
    }}
    h1, h2, h3, h4 {{ color: #111827; margin-top: 1.6rem; }}
    h1 {{ border-bottom: 2px solid #4f46e5; padding-bottom: 0.4rem; }}
    h2 {{ border-bottom: 1px solid #e5e7eb; padding-bottom: 0.25rem; }}
    table {{ width: 100%; border-collapse: collapse; margin: 1rem 0; font-size: 0.92rem; }}
    th, td {{ border: 1px solid #d1d5db; padding: 0.55rem 0.7rem; text-align: left; vertical-align: top; }}
    th {{ background: #f3f4f6; }}
    a {{ color: #4f46e5; }}
    ul {{ padding-left: 1.4rem; }}
    @media print {{
      body {{ margin: 0; max-width: 100%; }}
      a {{ color: #111827; text-decoration: none; }}
    }}
  </style>
</head>
<body>
{body}
</body>
</html>
"""


def _strip_inline_markdown(text: str) -> str:
    """Remove common inline Markdown markers for clean plain-text Word runs."""
    cleaned = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 (\2)", text)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"\*([^*]+)\*", r"\1", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    return cleaned


def _add_formatted_runs(paragraph: object, text: str) -> None:
    """Add bold and plain runs to a python-docx paragraph."""
    cleaned = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 (\2)", text)
    parts = re.split(r"(\*\*[^*]+\*\*)", cleaned)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        else:
            paragraph.add_run(part.replace("`", ""))


def _minimal_docx_fallback(markdown_text: str) -> bytes:
    """Build a valid minimal .docx archive using only the Python standard library."""
    paragraphs_xml: list[str] = []
    for raw_line in markdown_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        heading_match = re.match(r"^(#{1,4})\s+(.*)$", line)
        if heading_match:
            level = len(heading_match.group(1))
            text = html.escape(_strip_inline_markdown(heading_match.group(2)))
            size_half_pts = {1: "32", 2: "26", 3: "22", 4: "20"}.get(level, "22")
            paragraphs_xml.append(
                f"<w:p><w:r><w:rPr><w:b/><w:sz w:val=\"{size_half_pts}\"/></w:rPr>"
                f"<w:t xml:space=\"preserve\">{text}</w:t></w:r></w:p>"
            )
            continue

        if line.startswith("|") and line.endswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(re.fullmatch(r":?-+:?", c) for c in cells if c):
                continue
            line = " | ".join(cells)
        elif line.startswith("- ") or line.startswith("* "):
            line = "• " + line[2:]

        escaped = html.escape(_strip_inline_markdown(line))
        paragraphs_xml.append(
            f"<w:p><w:r><w:t xml:space=\"preserve\">{escaped}</w:t></w:r></w:p>"
        )

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{''.join(paragraphs_xml)}<w:sectPr/></w:body></w:document>"
    )
    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        "</Relationships>"
    )

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr("word/document.xml", document_xml)
    return buffer.getvalue()


def markdown_to_docx_bytes(markdown_text: str, title: str = "Literature Survey") -> bytes:
    """Convert Markdown report text into Word (.docx) bytes."""
    try:
        from docx import Document
    except ImportError:
        return _minimal_docx_fallback(markdown_text)

    doc = Document()
    doc.core_properties.title = title

    lines = markdown_text.splitlines()
    idx = 0
    while idx < len(lines):
        line = lines[idx].strip()
        if not line:
            idx += 1
            continue

        # Parse Markdown table block
        if line.startswith("|") and line.endswith("|"):
            table_rows: list[list[str]] = []
            while idx < len(lines):
                row_line = lines[idx].strip()
                if not (row_line.startswith("|") and row_line.endswith("|")):
                    break
                cells = [c.strip() for c in row_line.strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells if c):
                    table_rows.append(cells)
                idx += 1

            if table_rows:
                col_count = max(len(r) for r in table_rows)
                table = doc.add_table(rows=len(table_rows), cols=col_count)
                table.style = "Table Grid"
                for r_i, row_cells in enumerate(table_rows):
                    for c_i in range(col_count):
                        cell_text = row_cells[c_i] if c_i < len(row_cells) else ""
                        cell_para = table.cell(r_i, c_i).paragraphs[0]
                        _add_formatted_runs(cell_para, cell_text)
                        if r_i == 0:
                            for run in cell_para.runs:
                                run.bold = True
            continue

        heading_match = re.match(r"^(#{1,4})\s+(.*)$", line)
        if heading_match:
            level = min(len(heading_match.group(1)), 4)
            doc.add_heading(_strip_inline_markdown(heading_match.group(2)), level=level)
            idx += 1
            continue

        if line.startswith("- ") or line.startswith("* "):
            para = doc.add_paragraph(style="List Bullet")
            _add_formatted_runs(para, line[2:])
            idx += 1
            continue

        para = doc.add_paragraph()
        _add_formatted_runs(para, line)
        idx += 1

    output = io.BytesIO()
    doc.save(output)
    return output.getvalue()

