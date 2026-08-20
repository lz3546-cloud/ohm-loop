from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


RUN_DIR = Path(
    "/Users/luxizhang/Desktop/ohm_loop/power_research_agent/workspace/runs/"
    "20260721_110556_面向_4B_以下小语言模型的选择性技能蒸馏_在保"
)
OUT = RUN_DIR / "stage1-literature-feedback-brief.docx"
CJK_FONT = "PingFang SC"


def apply_run_font(run, size: float | None = None) -> None:
    run.font.name = CJK_FONT
    if size is not None:
        run.font.size = Pt(size)
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    r_fonts.set(qn("w:ascii"), CJK_FONT)
    r_fonts.set(qn("w:hAnsi"), CJK_FONT)
    r_fonts.set(qn("w:eastAsia"), CJK_FONT)


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m, v in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")


def set_table_widths(table, widths_dxa: list[int]) -> None:
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:type"), "dxa")
    tbl_w.set(qn("w:w"), str(sum(widths_dxa)))

    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:type"), "dxa")
    tbl_ind.set(qn("w:w"), "120")

    grid = tbl.tblGrid
    if grid is None:
        grid = OxmlElement("w:tblGrid")
        tbl.insert(0, grid)
    for child in list(grid):
        grid.remove(child)
    for w in widths_dxa:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(w))
        grid.append(col)

    for row in table.rows:
        for cell, width in zip(row.cells, widths_dxa):
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.find(qn("w:tcW"))
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:type"), "dxa")
            tc_w.set(qn("w:w"), str(width))
            set_cell_margins(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def add_run(paragraph, text: str, bold=False, color=None, size=None):
    run = paragraph.add_run(text)
    run.bold = bold
    apply_run_font(run, size)
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    return run


def add_kv_table(doc: Document, pairs: list[tuple[str, str]]) -> None:
    table = doc.add_table(rows=len(pairs), cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    table.style = "Table Grid"
    set_table_widths(table, [2100, 7140])
    for i, (k, v) in enumerate(pairs):
        table.cell(i, 0).text = k
        table.cell(i, 1).text = v
        set_cell_shading(table.cell(i, 0), "F2F4F7")
        for cell in table.rows[i].cells:
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.space_after = Pt(0)
                for r in p.runs:
                    apply_run_font(r, 10)


def style_document(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    normal = doc.styles["Normal"]
    normal.font.name = CJK_FONT
    normal.font.size = Pt(11)
    normal._element.rPr.rFonts.set(qn("w:ascii"), CJK_FONT)
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), CJK_FONT)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), CJK_FONT)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10

    for name, size, color, before, after in [
        ("Heading 1", 16, "2E74B5", 16, 8),
        ("Heading 2", 13, "2E74B5", 12, 6),
        ("Heading 3", 12, "1F4D78", 8, 4),
    ]:
        style = doc.styles[name]
        style.font.name = CJK_FONT
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color)
        style.font.bold = True
        style._element.rPr.rFonts.set(qn("w:ascii"), CJK_FONT)
        style._element.rPr.rFonts.set(qn("w:hAnsi"), CJK_FONT)
        style._element.rPr.rFonts.set(qn("w:eastAsia"), CJK_FONT)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)


def add_feedback_questions(doc: Document) -> None:
    doc.add_heading("Suggested Feedback Questions", level=1)
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    set_table_widths(table, [2500, 6740])
    hdr = table.rows[0].cells
    hdr[0].text = "Dimension"
    hdr[1].text = "Question for reviewer"
    for cell in hdr:
        set_cell_shading(cell, "F2F4F7")
    rows = [
        ("Relevance", "Are these papers actually about selective skill distillation, sub-4B models, and general capability preservation? Which ones are off-topic?"),
        ("OPD coverage", "Did the search miss the OPD method you had in mind? If yes, please provide the full name, paper title, authors, or keywords."),
        ("Missing methods", "Should we add preference distillation, adapter/LoRA distillation, model editing, continual learning, task vectors, or model merging?"),
        ("Feasibility", "Is the proposed setup feasible: Qwen2.5-7B teacher, Qwen2.5-1.5B student, GSM8K/MATH/CodeAlpaca, and MMLU/HellaSwag/WinoGrande/ARC?"),
        ("Novelty", "Are MGKD-AC, SGKD, and task-vector routing too close to existing work? Where is the real novelty?"),
    ]
    for left, right in rows:
        cells = table.add_row().cells
        cells[0].text = left
        cells[1].text = right
    for row in table.rows:
        for cell in row.cells:
            set_cell_margins(cell)
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                for r in p.runs:
                    apply_run_font(r, 10)


def main() -> None:
    lit = json.loads((RUN_DIR / "stage1-00-literature_quality.json").read_text())
    ideas = json.loads((RUN_DIR / "stage1-02-ranked_ideas.json").read_text())
    stop = json.loads((RUN_DIR / "stage1-04-stop_signal.json").read_text())
    champion = next((x for x in ideas if x.get("is_champion")), ideas[0])

    doc = Document()
    style_document(doc)

    title = doc.add_paragraph()
    title.paragraph_format.space_after = Pt(4)
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT
    add_run(title, "Stage1 Literature Search Feedback Brief", bold=True, color="0B2545", size=20)

    subtitle = doc.add_paragraph()
    subtitle.paragraph_format.space_after = Pt(12)
    add_run(
        subtitle,
        "Topic: Selective skill distillation for sub-4B small language models while preserving general capabilities",
        color="4B5563",
        size=10,
    )

    add_kv_table(
        doc,
        [
            ("Run", "latest search run"),
            ("Topic", "Selective skill distillation for sub-4B small language models"),
            ("Accepted papers", str(lit.get("external_paper_count_used", len(lit.get("papers", []))))),
            ("External search calls", str(lit.get("external_search_calls_used"))),
            ("Local paper bank", f"{lit.get('curated_paper_count_used')} papers used; {lit.get('curated_bank_status')}"),
            ("Stage1 status", "Evidence coverage passed, but OPD was not explicitly found and should be checked by the domain member."),
            ("Champion idea", f"{champion.get('title')}; novelty={champion.get('novelty_assessment')}; rigor={champion.get('rigor_grade')}"),
        ],
    )

    doc.add_heading("Short Note for Reviewers", level=1)
    p = doc.add_paragraph()
    p.add_run("This brief lists the papers that the power research agent finally used for Stage1 gap analysis.").bold = True
    p.add_run(
        " The accepted set is arXiv-heavy and does not explicitly identify the OPD method mentioned by the group member."
        " Please check whether the search results cover the intended research direction, which key methods are missing,"
        " and whether the generated ideas are feasible and novel."
    )

    add_feedback_questions(doc)

    doc.add_heading("Papers Accepted into Stage1 Gap Analysis", level=1)
    p = doc.add_paragraph()
    p.add_run("How to use this table: ").bold = True
    p.add_run("Read the relevance note, then use the last column for comments such as relevant, partially relevant, off-topic, or missing key paper.")

    table = doc.add_table(rows=1, cols=5)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    set_table_widths(table, [520, 2750, 1450, 3000, 1640])
    headers = ["#", "Paper", "Year / Source", "Why it may be relevant", "Reviewer comments"]
    for cell, text in zip(table.rows[0].cells, headers):
        cell.text = text
        set_cell_shading(cell, "F2F4F7")
    set_repeat_table_header(table.rows[0])

    for i, paper in enumerate(lit.get("papers", []), 1):
        cells = table.add_row().cells
        cells[0].text = str(i)
        cells[1].text = f"{paper.get('title')}\n{paper.get('doi_or_arxiv')}"
        cells[2].text = f"{paper.get('year')}\n{paper.get('venue')}\n{paper.get('source_db')}"
        cells[3].text = paper.get("quality_note", "")
        cells[4].text = ""

    for row_i, row in enumerate(table.rows):
        for col_i, cell in enumerate(row.cells):
            set_cell_margins(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if row_i == 0:
                for p in cell.paragraphs:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            elif col_i in (0, 2):
                for p in cell.paragraphs:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.05
                for r in p.runs:
                    apply_run_font(r, 8.5 if row_i else 9)
                    if row_i == 0:
                        r.font.bold = True

    doc.add_page_break()
    doc.add_heading("Research Ideas Generated by the Agent", level=1)
    p = doc.add_paragraph()
    p.add_run("These ideas are included so reviewers can judge whether the paper set actually supports the proposed directions.").bold = True

    idea_table = doc.add_table(rows=1, cols=5)
    idea_table.style = "Table Grid"
    idea_table.alignment = WD_TABLE_ALIGNMENT.LEFT
    set_table_widths(idea_table, [900, 2400, 1850, 3000, 1210])
    for cell, text in zip(idea_table.rows[0].cells, ["ID", "Idea", "Target gaps", "Hypothesis / experiment summary", "Reviewer judgment"]):
        cell.text = text
        set_cell_shading(cell, "F2F4F7")
    set_repeat_table_header(idea_table.rows[0])
    idea_summaries = {
        "idea-01-v2": "Multi-skill gates plus adaptive compensation; evaluate on GSM8K, MATH, CodeAlpaca and general benchmarks.",
        "idea-01": "Skill-aware gating during KD; compare against standard KD, LoRA, task arithmetic, and DistillLens.",
        "idea-03-v2": "Unified skill-gated task-vector distillation; compare against SGKD, ASD-TVR, DisTaC, and standard KD.",
        "idea-03": "End-to-end task-vector routing during distillation; focus on coding skill transfer.",
        "idea-02": "Dual-objective KD with forgetting compensation using an anchoring KL loss.",
        "idea-04": "Capacity-aware distillation to estimate sub-4B knowledge absorption boundaries.",
        "idea-05": "Skill-preserving selective replay and data selection for efficient distillation.",
    }
    for idea in ideas:
        cells = idea_table.add_row().cells
        marker = "Champion\n" if idea.get("is_champion") else ""
        cells[0].text = marker + idea.get("id", "")
        cells[1].text = idea.get("title", "")
        cells[2].text = idea.get("target_gap", "")
        cells[3].text = idea_summaries.get(idea.get("id", ""), idea.get("title", ""))
        cells[4].text = ""
    for row_i, row in enumerate(idea_table.rows):
        for cell in row.cells:
            set_cell_margins(cell)
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.05
                for r in p.runs:
                    apply_run_font(r, 8.5 if row_i else 9)
                    if row_i == 0:
                        r.font.bold = True

    doc.add_heading("Current Search Gaps and Risks", level=1)
    risk_table = doc.add_table(rows=1, cols=2)
    risk_table.style = "Table Grid"
    risk_table.alignment = WD_TABLE_ALIGNMENT.LEFT
    set_table_widths(risk_table, [2100, 7140])
    risk_table.rows[0].cells[0].text = "Risk"
    risk_table.rows[0].cells[1].text = "Note"
    for cell in risk_table.rows[0].cells:
        set_cell_shading(cell, "F2F4F7")
    risks = [
        ("OPD not found", "The final Stage1 set does not explicitly include OPD. The next search should use the full OPD name, paper title, or author names."),
        ("arXiv-heavy source set", "All accepted papers are from arXiv or arXiv metadata. Next search should add ACL Anthology, OpenReview, and other formal venue sources."),
        ("Experiment resources", "Real LLM distillation requires GPUs. The next stages need an ML benchmark protocol rather than the platform's original power-system simulation flow."),
    ]
    for left, right in risks:
        cells = risk_table.add_row().cells
        cells[0].text = left
        cells[1].text = right
    if stop.get("remaining_risks"):
        cells = risk_table.add_row().cells
        cells[0].text = "Agent risk record"
        cells[1].text = "The agent flagged that the current platform lacks a proper ML distillation evaluation workflow and that real LLM distillation may require significant GPU resources."
    for row in risk_table.rows:
        for cell in row.cells:
            set_cell_margins(cell)
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                for r in p.runs:
                    apply_run_font(r, 9)

    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
