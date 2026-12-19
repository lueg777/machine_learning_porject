"""Build the Chinese project report (DOCX) from the project's real result tables.

The report is intentionally self-contained: every number in the text was copied
from ``results/tables`` after the final Stage 3 run.  The script needs
``python-docx`` and is run with the bundled Python runtime on this machine.
"""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
OUT = ROOT / "report" / "银行电话营销机器学习项目报告.docx"

NAVY = "17324D"
BLUE = "2F6690"
GOLD = "C9A227"
MUTED = "5B6B7A"
LIGHT = "F4F7FA"
BORDER = "D9E2EC"
WHITE = "FFFFFF"

BODY_FONT = "宋体"
HEAD_FONT = "微软雅黑"
MONO_FONT = "Consolas"


# ---------------------------------------------------------------------------
# Low-level OOXML / style helpers
# ---------------------------------------------------------------------------
def set_run_font(run, name=None, size=None, bold=None, color=None, italic=None):
    if name:
        run.font.name = name
        rpr = run._element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.append(rfonts)
        rfonts.set(qn("w:ascii"), name)
        rfonts.set(qn("w:hAnsi"), name)
        rfonts.set(qn("w:eastAsia"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def set_style_font(style, name, size=None, bold=None, italic=None, color=None):
    style.font.name = name
    rpr = style._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)
    rfonts.set(qn("w:eastAsia"), name)
    if size is not None:
        style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    if color:
        style.font.color.rgb = RGBColor.from_string(color)


def add_rich(paragraph, text, size=None, color=None, name=None, bold=False):
    """Add text to a paragraph, treating **tokens** as bold."""
    parts = str(text).split("**")
    for i, part in enumerate(parts):
        if not part:
            continue
        run = paragraph.add_run(part)
        run.bold = bold or (i % 2 == 1)
        if size is not None or color or name:
            set_run_font(run, name=name, size=size, color=color)
    return paragraph


def add_bottom_border(paragraph, color=GOLD, size=8, space=2):
    ppr = paragraph._p.get_or_add_pPr()
    pbdr = ppr.find(qn("w:pBdr"))
    if pbdr is None:
        pbdr = OxmlElement("w:pBdr")
        ppr.append(pbdr)
    bottom = pbdr.find(qn("w:bottom"))
    if bottom is None:
        bottom = OxmlElement("w:bottom")
        pbdr.append(bottom)
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), str(size))
    bottom.set(qn("w:space"), str(space))
    bottom.set(qn("w:color"), color)


def add_hyperlink(paragraph, url, text, size=9.5, color=BLUE):
    part = paragraph.part
    rid = part.relate_to(url, RT.HYPERLINK, is_external=True)
    hl = OxmlElement("w:hyperlink")
    hl.set(qn("r:id"), rid)
    new_run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    rfonts = OxmlElement("w:rFonts")
    for key in ("w:ascii", "w:hAnsi", "w:eastAsia"):
        rfonts.set(qn(key), BODY_FONT)
    rpr.append(rfonts)
    c = OxmlElement("w:color")
    c.set(qn("w:val"), color)
    rpr.append(c)
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), str(int(size * 2)))
    rpr.append(sz)
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rpr.append(u)
    new_run.append(rpr)
    t = OxmlElement("w:t")
    t.set(qn("xml:space"), "preserve")
    t.text = text
    new_run.append(t)
    hl.append(new_run)
    paragraph._p.append(hl)
    return paragraph


def shade(cell, fill):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = tcpr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tcpr.append(shd)
    shd.set(qn("w:fill"), fill)
    shd.set(qn("w:val"), "clear")


def set_cell_margins(cell, top=0.05, bottom=0.05, left=0.12, right=0.12):
    tcpr = cell._tc.get_or_add_tcPr()
    tcmar = tcpr.find(qn("w:tcMar"))
    if tcmar is None:
        tcmar = OxmlElement("w:tcMar")
        tcpr.append(tcmar)
    for edge, value in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        el = tcmar.find(qn(f"w:{edge}"))
        if el is None:
            el = OxmlElement(f"w:{edge}")
            tcmar.append(el)
        el.set(qn("w:w"), str(int(value * 567)))
        el.set(qn("w:type"), "dxa")


def set_table_borders(table, color=BORDER):
    tblpr = table._tbl.tblPr
    borders = tblpr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tblpr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = borders.find(qn(f"w:{edge}"))
        if el is None:
            el = OxmlElement(f"w:{edge}")
            borders.append(el)
        if edge in ("left", "right", "insideV"):
            el.set(qn("w:val"), "nil")
        else:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), "4")
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)


def set_table_width(table, total_cm):
    tblpr = table._tbl.tblPr
    tblw = tblpr.find(qn("w:tblW"))
    if tblw is None:
        tblw = OxmlElement("w:tblW")
        tblpr.append(tblw)
    tblw.set(qn("w:type"), "dxa")
    tblw.set(qn("w:w"), str(int(total_cm * 567)))
    layout = tblpr.find(qn("w:tblLayout"))
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tblpr.append(layout)
    layout.set(qn("w:type"), "fixed")


def set_cell_width(cell, width_cm):
    cell.width = Cm(width_cm)
    tcpr = cell._tc.get_or_add_tcPr()
    tcw = tcpr.find(qn("w:tcW"))
    if tcw is None:
        tcw = OxmlElement("w:tcW")
        tcpr.append(tcw)
    tcw.set(qn("w:type"), "dxa")
    tcw.set(qn("w:w"), str(int(width_cm * 567)))


def set_cell_border_left(cell, color=NAVY, size=24):
    tcpr = cell._tc.get_or_add_tcPr()
    borders = tcpr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcpr.append(borders)
    for edge in ("top", "left", "bottom", "right"):
        el = borders.find(qn(f"w:{edge}"))
        if el is None:
            el = OxmlElement(f"w:{edge}")
            borders.append(el)
        if edge == "left":
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(size))
            el.set(qn("w:color"), color)
        else:
            el.set(qn("w:val"), "nil")


# ---------------------------------------------------------------------------
# Document API helpers
# ---------------------------------------------------------------------------
def body(doc, text, indent=True, after=4, before=0):
    p = doc.add_paragraph(style="Normal")
    p.paragraph_format.first_line_indent = Cm(0.74) if indent else Cm(0)
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_rich(p, text)
    return p


def bullet(doc, text, level=0):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.left_indent = Cm(0.72 + 0.56 * level)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_rich(p, text)
    return p


def h1(doc, text, page_break=False):
    p = doc.add_heading(text, level=1)
    p.paragraph_format.page_break_before = page_break
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(12)
    add_bottom_border(p, color=GOLD, size=8, space=4)
    return p


def h2(doc, text):
    p = doc.add_heading(text, level=2)
    p.paragraph_format.keep_with_next = True
    return p


def caption(doc, text, above=False):
    p = doc.add_paragraph(style="Caption")
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.keep_with_next = above
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(3 if above else 8)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_rich(p, text, size=9, color=MUTED)
    return p


def figure(doc, filename, text, width=14.5):
    path = FIGURES / filename
    if not path.exists():
        raise FileNotFoundError(path)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(1)
    p.add_run().add_picture(str(path), width=Cm(width))
    caption(doc, text, above=False)


def note(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(7)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    add_rich(p, text, size=8.5, color=MUTED)


def add_table(doc, caption_text, headers, rows, widths, font_size=8.5, left_cols=None):
    left_cols = {0} if left_cols is None else set(left_cols)
    caption(doc, caption_text, above=True)
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)
    set_table_width(table, sum(widths))
    for col, width in zip(table.columns, widths):
        col.width = Cm(width)

    header_cells = table.rows[0].cells
    trpr = table.rows[0]._tr.get_or_add_trPr()
    trpr.append(OxmlElement("w:tblHeader"))
    trpr.append(OxmlElement("w:cantSplit"))
    for j, (cell, text) in enumerate(zip(header_cells, headers)):
        set_cell_width(cell, widths[j])
        set_cell_margins(cell)
        shade(cell, NAVY)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.style = doc.styles["Table Header"]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_rich(p, text, size=font_size, color=WHITE, name=BODY_FONT, bold=True)

    for i, row in enumerate(rows):
        tr = table.add_row()
        tr._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for j, (cell, text) in enumerate(zip(tr.cells, row)):
            set_cell_width(cell, widths[j])
            set_cell_margins(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if i % 2 == 1:
                shade(cell, LIGHT)
            p = cell.paragraphs[0]
            p.style = doc.styles["Table Text"]
            p.alignment = (
                WD_ALIGN_PARAGRAPH.LEFT
                if j in left_cols
                else WD_ALIGN_PARAGRAPH.CENTER
            )
            add_rich(p, str(text), size=font_size)

    # A small gap after the table; the next note/paragraph provides spacing.
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.first_line_indent = Cm(0)
    p.add_run(" ").font.size = Pt(2)
    return table


def callout(doc, title, text, fill="F2F6FA", accent=NAVY, title_size=10.5, body_size=9.5, width=16.0):
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_width(table, width)
    cell = table.cell(0, 0)
    set_cell_width(cell, width)
    shade(cell, fill)
    set_cell_margins(cell, top=0.15, bottom=0.15, left=0.25, right=0.25)
    set_cell_border_left(cell, color=accent, size=24)
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))

    p = cell.paragraphs[0]
    p.style = doc.styles["Table Text"]
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_after = Pt(2)
    add_rich(p, title, size=title_size, color=NAVY, name=HEAD_FONT, bold=True)

    p2 = cell.add_paragraph(style="Table Text")
    p2.paragraph_format.first_line_indent = Cm(0)
    p2.paragraph_format.space_after = Pt(0)
    p2.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_rich(p2, text, size=body_size)

    p3 = doc.add_paragraph()
    p3.paragraph_format.space_before = Pt(0)
    p3.paragraph_format.space_after = Pt(2)
    p3.add_run(" ").font.size = Pt(2)
    return table


def add_page_field(paragraph):
    run = paragraph.add_run("— ")
    set_run_font(run, name=BODY_FONT, size=8.5, color="7F8C8D")

    run_begin = paragraph.add_run()
    fld = OxmlElement("w:fldChar")
    fld.set(qn("w:fldCharType"), "begin")
    run_begin._r.append(fld)

    run_instr = paragraph.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    run_instr._r.append(instr)

    run_sep = paragraph.add_run()
    fld = OxmlElement("w:fldChar")
    fld.set(qn("w:fldCharType"), "separate")
    run_sep._r.append(fld)

    run_text = paragraph.add_run("1")
    set_run_font(run_text, name=BODY_FONT, size=8.5, color="7F8C8D")

    run_end = paragraph.add_run()
    fld = OxmlElement("w:fldChar")
    fld.set(qn("w:fldCharType"), "end")
    run_end._r.append(fld)

    run = paragraph.add_run(" —")
    set_run_font(run, name=BODY_FONT, size=8.5, color="7F8C8D")


# ---------------------------------------------------------------------------
# Styles and page setup
# ---------------------------------------------------------------------------
def configure_document():
    doc = Document()
    section = doc.sections[0]
    section.page_height = Cm(29.7)
    section.page_width = Cm(21.0)
    section.left_margin = Cm(2.3)
    section.right_margin = Cm(2.3)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.2)
    section.header_distance = Cm(1.15)
    section.footer_distance = Cm(1.15)

    styles = doc.styles
    normal = styles["Normal"]
    set_style_font(normal, BODY_FONT, size=10.5, color="2B2B2B")
    normal.paragraph_format.line_spacing = 1.35
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.first_line_indent = Cm(0.74)

    # Chinese proofing language / east-Asian font metadata.
    rpr = normal._element.get_or_add_rPr()
    lang = rpr.find(qn("w:lang"))
    if lang is None:
        lang = OxmlElement("w:lang")
        rpr.append(lang)
    lang.set(qn("w:val"), "en-US")
    lang.set(qn("w:eastAsia"), "zh-CN")

    h1_style = styles["Heading 1"]
    set_style_font(h1_style, HEAD_FONT, size=16, bold=True, color=NAVY)
    h1_style.paragraph_format.first_line_indent = Cm(0)
    h1_style.paragraph_format.space_before = Pt(6)
    h1_style.paragraph_format.space_after = Pt(12)
    h1_style.paragraph_format.line_spacing = 1.2

    h2_style = styles["Heading 2"]
    set_style_font(h2_style, HEAD_FONT, size=12.5, bold=True, color=NAVY)
    h2_style.paragraph_format.first_line_indent = Cm(0)
    h2_style.paragraph_format.space_before = Pt(10)
    h2_style.paragraph_format.space_after = Pt(4)
    h2_style.paragraph_format.keep_with_next = True

    h3_style = styles["Heading 3"]
    set_style_font(h3_style, HEAD_FONT, size=11, bold=True, color=BLUE)
    h3_style.paragraph_format.first_line_indent = Cm(0)
    h3_style.paragraph_format.space_before = Pt(7)
    h3_style.paragraph_format.space_after = Pt(3)
    h3_style.paragraph_format.keep_with_next = True

    list_style = styles["List Bullet"]
    set_style_font(list_style, BODY_FONT, size=10.5, color="2B2B2B")
    list_style.paragraph_format.first_line_indent = Cm(0)
    list_style.paragraph_format.left_indent = Cm(0.72)
    list_style.paragraph_format.line_spacing = 1.3
    list_style.paragraph_format.space_after = Pt(2)

    caption_style = styles["Caption"]
    set_style_font(caption_style, BODY_FONT, size=9, italic=False, color=MUTED)
    caption_style.paragraph_format.first_line_indent = Cm(0)
    caption_style.paragraph_format.space_before = Pt(3)
    caption_style.paragraph_format.space_after = Pt(8)
    caption_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

    table_text = styles.add_style("Table Text", WD_STYLE_TYPE.PARAGRAPH)
    set_style_font(table_text, BODY_FONT, size=8.5, color="2B2B2B")
    table_text.paragraph_format.first_line_indent = Cm(0)
    table_text.paragraph_format.line_spacing = 1.05
    table_text.paragraph_format.space_before = Pt(0)
    table_text.paragraph_format.space_after = Pt(0)

    table_header = styles.add_style("Table Header", WD_STYLE_TYPE.PARAGRAPH)
    set_style_font(table_header, BODY_FONT, size=8.5, bold=True, color=WHITE)
    table_header.paragraph_format.first_line_indent = Cm(0)
    table_header.paragraph_format.line_spacing = 1.05
    table_header.paragraph_format.space_before = Pt(0)
    table_header.paragraph_format.space_after = Pt(0)
    table_header.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

    return doc


def add_body_header_footer(doc):
    # Section 2 starts after the cover; page numbering restarts at 1.
    section = doc.add_section(WD_SECTION.NEW_PAGE)
    section.page_height = Cm(29.7)
    section.page_width = Cm(21.0)
    section.left_margin = Cm(2.3)
    section.right_margin = Cm(2.3)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.2)
    section.header_distance = Cm(1.15)
    section.footer_distance = Cm(1.15)

    section.header.is_linked_to_previous = False
    header = section.header
    hp = header.paragraphs[0]
    hp.paragraph_format.first_line_indent = Cm(0)
    hp.paragraph_format.space_after = Pt(0)
    hp.paragraph_format.tab_stops.add_tab_stop(Cm(16.4), WD_TAB_ALIGNMENT.RIGHT)
    add_rich(hp, "银行电话营销中的泄漏识别、时序漂移与成本敏感决策", size=7.5, color="8A99A8", name=BODY_FONT)
    hp.add_run("\t")
    add_rich(hp, "机器学习课程项目", size=7.5, color="8A99A8", name=BODY_FONT)
    add_bottom_border(hp, color=BORDER, size=4, space=4)

    section.footer.is_linked_to_previous = False
    footer = section.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fp.paragraph_format.first_line_indent = Cm(0)
    fp.paragraph_format.space_before = Pt(0)
    fp.paragraph_format.space_after = Pt(0)
    add_page_field(fp)

    sectpr = section._sectPr
    pgnum = sectpr.find(qn("w:pgNumType"))
    if pgnum is None:
        pgnum = OxmlElement("w:pgNumType")
        sectpr.append(pgnum)
    pgnum.set(qn("w:start"), "1")


# ---------------------------------------------------------------------------
# Cover
# ---------------------------------------------------------------------------
def build_cover(doc):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(62)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.first_line_indent = Cm(0)
    add_rich(p, "MACHINE LEARNING  /  COURSE PROJECT", size=8.5, color=GOLD, name=HEAD_FONT, bold=True)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(18)
    p.paragraph_format.first_line_indent = Cm(0)
    add_bottom_border(p, color=GOLD, size=18, space=1)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.line_spacing = 1.15
    run = p.add_run("银行电话营销中的")
    set_run_font(run, name=HEAD_FONT, size=26, bold=True, color=NAVY)
    run.add_break()
    run = p.add_run("泄漏识别、时序漂移与成本敏感决策")
    set_run_font(run, name=HEAD_FONT, size=25, bold=True, color=NAVY)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.first_line_indent = Cm(0)
    add_rich(p, "基于 UCI Bank Marketing 数据的端到端机器学习项目", size=12.5, color="4B5D6E", name=HEAD_FONT)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(22)
    p.paragraph_format.first_line_indent = Cm(0)
    add_rich(p, "机器学习课程项目报告", size=11, color=NAVY, name=HEAD_FONT, bold=True)

    callout(
        doc,
        "研究主线",
        "在时间漂移与外呼成本约束下，重新审视“离线高分”的可信度：严格的时间验证、诚实的负面结果，以及能落到容量与风险预算上的决策。",
        fill="F5F8FB",
        title_size=9.5,
        body_size=10.5,
        width=16.0,
    )

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(108)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.first_line_indent = Cm(0)
    add_bottom_border(p, color=GOLD, size=6, space=3)

    meta = [
        ("数据来源", "UCI Machine Learning Repository · Bank Marketing", None),
        ("代码仓库", "github.com/lueg777/machine_learning_porject", "https://github.com/lueg777/machine_learning_porject"),
        ("完成日期", "2026 年 12 月", None),
    ]
    table = doc.add_table(rows=0, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    table.autofit = False
    set_table_width(table, 16.0)
    for label, value, url in meta:
        tr = table.add_row()
        tr._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        c0, c1 = tr.cells
        set_cell_width(c0, 3.4)
        set_cell_width(c1, 12.6)
        set_cell_margins(c0, top=0.08, bottom=0.08, left=0, right=0.2)
        set_cell_margins(c1, top=0.08, bottom=0.08, left=0, right=0)
        p0 = c0.paragraphs[0]
        p0.paragraph_format.first_line_indent = Cm(0)
        p0.paragraph_format.space_after = Pt(0)
        add_rich(p0, label, size=8.5, color=MUTED, name=HEAD_FONT)
        p1 = c1.paragraphs[0]
        p1.paragraph_format.first_line_indent = Cm(0)
        p1.paragraph_format.space_after = Pt(0)
        if url:
            add_hyperlink(p1, url, value, size=9.2)
        else:
            add_rich(p1, value, size=9.5, color="34495E")

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.first_line_indent = Cm(0)
    add_rich(
        p,
        "全部结果由仓库中的真实运行生成；未使用随机切分或通话后特征作为主结果。",
        size=8.5,
        color=MUTED,
    )


# ---------------------------------------------------------------------------
# Abstract and contents
# ---------------------------------------------------------------------------
def build_abstract(doc):
    h1(doc, "摘要", page_break=False)
    body(
        doc,
        "银行电话营销的建模目标是在拨打之前决定联系谁。本文使用 UCI Bank Marketing 的 45,211 条记录和 16 个原始特征，研究在类别不平衡、显著时间漂移与有限外呼成本下，离线评估、概率校准和决策策略是否仍然可信。",
    )
    body(
        doc,
        "方法上，按时间顺序做 64/16/20 切分（dev 28,935、cal 7,233、test 9,043），删除只在通话结束后才产生的 duration，构造 21 个数值特征和 9 个类别特征；在 dev 上对 5 类模型做 3 折分层交叉验证（共 46 组配置），在 cal 上分别做 Platt/Isotonic 校准和保形/CRC 校准，测试集仅用于最终评估与明确标注的 oracle 诊断。",
    )
    body(
        doc,
        "结果：dev CV AUC 为 0.625–0.642，测试 AUC 为 0.605–0.640；按 dev CV 选出的 Random Forest 测试 AUC 为 0.6147，低于 Logistic Regression 的 0.6396。随机切分把预叫号特征的 AUC 抬高到 0.8022，加入 duration 后达到 0.9261；严格协议下 duration 仍带来 +0.1210 的虚高。测试正例率从 dev 的 4.98% 升至 31.58%，poutcome=success 从 0.18% 升至 14.39%，说明漂移是协变量与标签共同变化。Platt 把 RF 的 Brier 从 0.2744 降到 0.2365，但 ECE 仍为 0.1604、平均预测概率 0.189 低于真实 0.3158；基于标签漂移假设的 EM 从 dev 先验估计出 0.8479，远高于真实值。固定成本阈值 0.20 下，Platt 策略外呼 2,481 人、利润 52,280；Top 30% 容量策略外呼 2,713 人、利润 57,240；全量外呼利润 104,740。保形预测的 LAC 在 α=0.10 时经验覆盖 0.8477，未达到 0.90；CRC 要把 FNR 控制在 0.10，需要外呼 93.96% 的客户。",
    )
    body(
        doc,
        "结论：在显著漂移下，不能把随机切分下的高 AUC、名义校准或名义覆盖当作部署保证；应优先建立时间外验证、漂移监控、最近期标注数据上的再校准，以及以容量和风险预算为核心的决策流程。本文的负面结果和方法边界，比单一模型分数更有参考价值。",
    )
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(12)
    add_rich(p, "关键词：", size=10.5, color=NAVY, name=HEAD_FONT, bold=True)
    add_rich(p, "银行电话营销；类别不平衡；时间漂移；概率校准；保形预测；成本敏感学习", size=10.5)

    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(18)
    add_rich(p, "数据与代码：", size=9, color=MUTED, bold=True)
    add_hyperlink(p, "https://github.com/lueg777/machine_learning_porject", "github.com/lueg777/machine_learning_porject", size=9)

    doc.add_page_break()


def build_contents(doc):
    h1(doc, "目录", page_break=False)
    rows = [
        ("摘要", "研究问题、数据、方法、主要结论"),
        ("1 引言", "背景、研究问题、贡献、结构"),
        ("2 数据与探索", "来源、不平衡、时间漂移、泄漏与 unknown"),
        ("3 方法", "时序切分、特征、模型、校准、决策、保形、公平"),
        ("4 实验设置与实现", "环境、流程、测试集使用规则、复现"),
        ("5 结果分析", "模型、泄漏、校准、成本、保形、解释、公平、鲁棒"),
        ("6 结论", "回答、局限、未来工作"),
        ("参考文献", "数据、方法、工具"),
        ("附录", "复现命令、输出索引、数据哈希"),
    ]
    add_table(
        doc,
        "报告结构导航",
        ["部分", "内容"],
        rows,
        [3.4, 12.8],
        font_size=9,
    )
    body(
        doc,
        "如果只读三处：**摘要 → 5.9 节（RQ 综合）→ 6.1 节（结论）**。方法细节集中在 3.2、3.6 和 3.8 节；复现信息在 4.2 节和附录 A。",
        indent=False,
        before=6,
    )
    callout(
        doc,
        "阅读提示",
        "本报告没有隐藏负面结果：EM 先验估计、保形覆盖和固定阈值策略都未达到预期。第 5 章按“先给证据、再解释原因、最后回答 RQ”的顺序组织；表 15 给出 RQ 与证据的逐条对应。",
        fill="F5F8FB",
        title_size=10,
        body_size=9.5,
        width=16.0,
    )
    doc.add_page_break()


# ---------------------------------------------------------------------------
# Chapter 1
# ---------------------------------------------------------------------------
def build_intro(doc):
    h1(doc, "1 引言", page_break=False)
    h2(doc, "1.1 背景与问题")
    body(
        doc,
        "银行电话营销的每一次外呼都有成本：坐席时间、客户打扰和潜在品牌损失。业务希望在外呼之前识别更可能认购定期存款的客户，把有限的外呼容量分配给更值得联系的人。UCI Bank Marketing 数据集记录了 2008 年 5 月至 2010 年 11 月的 45,211 次营销接触，包含客户属性、历史联系信息和本次营销活动信息，目标 y 表示客户是否认购定期存款[1,2]。",
    )
    body(
        doc,
        "这个任务表面上是二分类，实际至少包含四个相互纠缠的难点：正例只占 11.70%，类别严重不平衡；外呼成本与成功收益不对称；数据带有明确时间顺序，营销策略、客户结构和宏观环境都会变化；duration 等特征只在通话结束后才知道，却经常被误用于“拨打前”的预测。若用随机切分、保留 duration 或只看 accuracy，模型可以在离线指标上非常好看，却在真实部署中失去意义。",
    )
    body(
        doc,
        "因此，本文不追求把随机切分下的 AUC 再提高一个小数点，而是追问一个更基础的问题：**在严格的时间协议下，哪些离线结论仍然可信？** 具体来说，模型排序、概率校准、成本阈值、保形覆盖和公平性结论，分别在多大程度上能被迁移到未来？",
    )

    h2(doc, "1.2 研究问题")
    rqs = [
        ("RQ1", "在严格时间切分和仅使用拨打前特征的条件下，模型的排序性能到底如何？"),
        ("RQ2", "随机切分与 duration 会怎样抬高离线指标？按 dev 交叉验证选出的模型，在测试集上是否仍然最好？"),
        ("RQ3", "当测试期正例率显著变化时，Platt、Isotonic 与基于标签漂移假设的 EM 能否恢复概率校准？"),
        ("RQ4", "在收益/成本假设和有限外呼容量下，固定阈值与 Top-k 容量策略分别带来多少可执行收益？"),
        ("RQ5", "保形预测与 CRC-FNR 风险控制在时间漂移下是否仍能兑现覆盖/FNR 承诺？代价是什么？"),
        ("RQ6", "模型依赖哪些特征？在不同人群和测量扰动下，模型是否公平、稳健？"),
    ]
    for label, text in rqs:
        p = bullet(doc, f"**{label}**：{text}")

    h2(doc, "1.3 主要贡献")
    bullet(
        doc,
        "**严格的评估协议**：按时间顺序切分、删除 duration、在 dev 内调参、在 cal 内校准，测试集只做最终评估；同时用消融量化随机切分和 duration 的乐观偏差。",
    )
    bullet(
        doc,
        "**完整的模型与不确定性分析**：比较 5 类模型、3 种校准/先验适应、固定阈值与容量约束、LAC/Mondrian/weighted conformal 与 CRC-FNR。",
    )
    bullet(
        doc,
        "**诚实的负面结果**：EM 标签漂移假设不成立、校准与保形保证在漂移下失效、固定阈值策略对先验敏感；这些结论被完整保留并给出机制解释。",
    )
    bullet(
        doc,
        "**可复现的工程与解释**：数据审计、统一 Pipeline、11 个单元测试、完整结果表/图，以及基于真实运行的报告生成脚本。",
    )

    h2(doc, "1.4 报告结构")
    body(
        doc,
        "第 2 章做数据审计与探索，重点看时间漂移、duration 和 unknown 编码；第 3 章给出协议、模型、校准、决策、保形与公平性方法；第 4 章说明环境、流程与测试集使用边界；第 5 章逐项报告结果并回答 RQ；第 6 章总结局限与未来工作。附录给出复现命令、输出索引和数据哈希。",
    )


# ---------------------------------------------------------------------------
# Chapter 2
# ---------------------------------------------------------------------------
def build_data(doc):
    h1(doc, "2 数据与探索", page_break=True)
    h2(doc, "2.1 数据来源与变量")
    body(
        doc,
        "本文使用 UCI Machine Learning Repository 的 **Bank Marketing** 数据集（旧版完整文件 bank-full.csv）[1,2]。数据共 45,211 行、17 列：16 个特征加 1 个目标 y。原始文件按日期排序，覆盖 2008 年 5 月至 2010 年 11 月；无完全重复行，也无标准意义上的空单元格。多个类别特征用字符串 unknown 编码缺失，这不是 NaN，不能直接 dropna 处理。数据集采用 CC BY 4.0 许可，仓库保留原始文件用于课程项目复现。",
    )
    body(
        doc,
        "选择该数据集的理由有三点：目标是在外呼前做决策，适合讨论“决策时点”和特征泄漏；数据具有真实时间顺序和跨年策略变化，适合讨论时间漂移；目标不平衡且外呼有成本，适合把概率输出接到成本敏感决策。它也有一个明显的边界：只有一个数据集、一个时间窗口，结论不能自动外推到其他银行或市场。",
    )
    add_table(
        doc,
        "表 1  按时间顺序的 64/16/20 切分",
        ["切分", "行数", "正例数", "正例率", "月份范围（近似）", "用途"],
        [
            ["dev", "28,935", "1,441", "4.98%", "2008-05 – 2009-02", "3 折调参/训练"],
            ["cal", "7,233", "992", "13.71%", "2009-02 – 2009-05", "校准与保形"],
            ["test", "9,043", "2,856", "31.58%", "2009-05 – 2010-11", "最终评估"],
            ["合计", "45,211", "5,289", "11.70%", "2008-05 – 2010-11", "—"],
        ],
        [2.1, 1.9, 1.9, 1.8, 5.2, 3.3],
        font_size=8.5,
    )
    note(doc, "注：月份为最后一次联系月份，受原始文件行序和月份标签影响，边界仅作近似；dev 用于调参，cal 再对半分为校准与保形/CRC，test 不参与任何拟合。")

    h2(doc, "2.2 目标分布与类别不平衡")
    body(
        doc,
        "目标 y=yes 共 5,289 例（11.70%），y=no 共 39,922 例（88.30%），负正比约 7.55:1。若模型把所有客户判为 no，accuracy 可达 88.30%，但召回率为 0。这种“高准确率、零召回”的模型对营销毫无价值，因此本文以 ROC-AUC、PR-AUC、Brier、ECE 和成本/容量指标为主，accuracy 只作辅助。",
    )
    figure(doc, "eda_target_distribution.png", "图 1 目标变量分布；正例 5,289（11.70%），负正比约 7.55:1。", width=13.2)
    body(
        doc,
        "PR-AUC 的随机基线约等于正例率。对整个数据集，这一基线是 0.1170；对测试集，由于正例率升至 0.3158，基线也升至 0.3158。比较 PR-AUC 时必须结合对应切分的正例率，不能拿全局基线去解释测试集结果。",
    )

    h2(doc, "2.3 时间漂移：不仅是先验变化")
    body(
        doc,
        "按年份看，2008 年正例率为 5.05%（1,401/27,729），2009 年为 17.06%（2,536/14,862），2010 年升至 51.60%（1,352/2,620）。按时间切分后，dev 正例率 4.98%，cal 13.71%，test 31.58%，测试期与训练期的先验相差约 6.3 倍。图 2 还显示月度样本量与认购率并不稳定：5 月样本量最大但认购率约 6.7%，3 月、9 月、10 月、12 月认购率较高但样本量小。",
    )
    figure(doc, "eda_monthly_volume_rate.png", "图 2 各月份样本量与认购率；月份差异既包含季节性，也包含时间漂移。", width=14.8)
    figure(doc, "eda_temporal_drift.png", "图 3 按时间排序的滚动认购率（窗口 500）与年度认购率；后期显著升高。", width=14.8)
    body(
        doc,
        "更隐蔽的漂移发生在特征层面。pdays 的均值从 dev 的 6.46 变为 test 的 111.01；previous 从 0.14 变为 1.63；poutcome=success 的占比从约 0.18%（约 51 行）升至 14.39%（约 1,301 行）。dev 的 1,441 个正例中，poutcome=success 的样本极少，模型几乎无法从训练期学到“上次成功”的可靠效应；到了测试期，这个特征却突然常见。这说明漂移不是简单的标签先验变化，而是 p(x|y) 和特征分布一起变化。",
    )
    body(
        doc,
        "因此，时间切分不是“更保守的评估选项”，而是该任务下唯一接近部署的评估方式。随机切分会把同一时期的客户分到训练和测试，利用时间上的近似重复，掩盖未来外推的困难。",
    )

    h2(doc, "2.4 duration 与决策时点")
    body(
        doc,
        "duration 是“最后一次通话时长（秒）”。UCI 数据说明明确指出：该特征高度影响目标（例如 duration=0 时 y 往往为 no），但它在通话结束前不可知，因此用于“外呼前预测”会造成目标泄漏[2]。图 4 显示，认购组的 duration 中位数为 426 秒，未认购组为 164 秒；图 5 中 duration 与 y 的相关系数为 0.39，是数值特征中最高的。",
    )
    figure(doc, "eda_numeric_by_target.png", "图 4 关键数值特征按目标分组；duration 在两类之间差异最大。", width=14.2)
    figure(doc, "eda_correlation_heatmap.png", "图 5 数值特征与目标的相关系数矩阵；duration 与 y 的相关性为 0.39。", width=11.5)
    body(
        doc,
        "需要区分“泄漏”和“漂移”：pdays、previous、poutcome 都在拨打前已知，虽然它们随时间变化很大，但不属于泄漏；duration 则是在通话结束后才产生的，不能用于拨打前决策。本文主流程删除 duration，只在第 5.2 节的消融中把它加回去，量化它带来的虚高。",
    )

    h2(doc, "2.5 unknown 编码与缺失结构")
    body(
        doc,
        "数据没有 NaN，但 unknown 占比很高：poutcome 81.7%、contact 28.8%、education 4.1%、job 0.6%。如果直接删除含 unknown 的行，会丢掉大部分样本，尤其是“此前未联系/上次结果未知”的客户，导致严重选择偏差。本文把 unknown 保留为类别级别，并额外构造 unknown_count（每行中 unknown 的个数）。",
    )
    figure(doc, "eda_unknown_rates.png", "图 6 类别特征中以 unknown 编码的缺失比例；poutcome 最高。", width=14.0)
    figure(doc, "eda_unknown_count_rate.png", "图 7 每行 unknown 数量与认购率的关系；unknown 越多，认购率越低（描述性）。", width=11.8)
    body(
        doc,
        "图 7 显示 unknown_count=0 的客户认购率约 23%，而 2 个及以上 unknown 的组降到约 5% 或更低。这只是描述性相关，不能解释为“缺失导致不认购”：unknown 很可能与“此前未联系”“联系渠道未知”等历史状态有关，而历史状态本身又影响认购。建模时应保留 unknown 类别，而不是把缺失当作随机噪声。",
    )

    h2(doc, "2.6 EDA 对建模的约束")
    callout(
        doc,
        "四条硬约束",
        "1）类别不平衡且外呼有成本，不能只看 accuracy；2）时间漂移显著，必须按时间切分并做漂移诊断；3）duration 是通话后特征，主流程必须删除；4）unknown 不是随机缺失，保留为类别并记录其数量。",
        fill="F5F8FB",
        title_size=10,
        body_size=9.5,
        width=16.0,
    )
    body(
        doc,
        "这四条约束决定了后文的方法设计：不使用随机切分作为主结果，不把测试集用于调参或校准，不把“高 AUC”直接等同于“可部署”。",
    )


# ---------------------------------------------------------------------------
# Chapter 3
# ---------------------------------------------------------------------------
def build_method(doc):
    h1(doc, "3 方法", page_break=True)
    h2(doc, "3.1 总体设计")
    body(
        doc,
        "整个流程分为六步：① 数据审计与 EDA；② 按时间顺序切分 dev/cal/test；③ 特征工程与统一预处理；④ 在 dev 内做 3 折交叉验证调参；⑤ 在 cal 上分别做概率校准、保形和 CRC 校准；⑥ 在 test 上一次性评估排序、校准、决策、解释、公平与鲁棒性。所有预处理都封装在 sklearn Pipeline 内，避免在交叉验证中泄漏验证折信息。",
    )
    body(
        doc,
        "选择 3 折而不是 5 折，是在计算成本和估计稳定性之间的折中：dev 有 28,935 行，3 折每折仍有约 9,600 行训练数据；5 类模型 × 46 组配置的总运行时间约 5.6 分钟，适合课程项目的复现。所有随机过程固定种子 42。",
    )

    h2(doc, "3.2 时间切分与防泄漏")
    body(
        doc,
        "原始数据按日期排序，本文直接按行序做 64/16/20 切分：dev 28,935（4.98% 正例）、cal 7,233（13.71%）、test 9,043（31.58%）。cal 再对半分为 cal_fit（3,616）和 cal_conf（3,617）：前者拟合 Platt/Isotonic，后者计算保形分位数和 CRC 阈值。测试集不参与模型选择、校准器拟合、保形校准或阈值选择；唯一使用测试标签的地方是明确标注的 oracle 诊断和“测试集最优阈值”诊断，它们只用于展示上界，不进入部署策略。",
    )
    body(
        doc,
        "为什么不用随机切分？随机切分会把同一时间段的客户同时分到训练和测试，模型可以通过月份、pdays、previous 等特征“记住”该时期的营销策略；这在同分布评估中是合理的，但对“预测未来”给出了过于乐观的估计。第 5.2 节会用消融直接量化这一偏差。",
    )
    body(
        doc,
        "为什么不把 cal 和 test 合并？如果测试集参与校准，测试指标不再独立；如果把 cal 用完后继续在 test 上反复调阈值，也会产生选择偏差。本文选择保留独立 test，接受 cal 样本较少、校准估计方差较大的代价。",
    )

    h2(doc, "3.3 特征工程")
    body(
        doc,
        "删除 duration 后，原始特征中保留 9 个类别特征（job、marital、education、default、housing、loan、contact、month、poutcome）和 6 个数值特征（age、balance、day、campaign、pdays、previous）。在此基础上构造：month_num 与 month_sin/month_cos、day_sin/day_cos 以表达周期；balance_negative 与 balance_log 处理余额的非负/负值；campaign_log、previous_log、total_contacts；pdays_was_contacted、pdays_clean、pdays_log 处理 -1 的特殊含义；unknown_count 统计 unknown 数量；prev_success 标记上次成功。最终得到 21 个数值特征 + 9 个类别特征。",
    )
    bullet(doc, "数值特征做 StandardScaler；类别特征做 OneHotEncoder(handle_unknown='ignore')；两者与分类器组合成 Pipeline。")
    bullet(doc, "不使用 SMOTE 或其他过采样：重采样会改变训练先验，使后续概率校准更难解释；本文用 class_weight（LR/RF/HGB）或 scale_pos_weight（XGB/LGBM）作为不平衡处理，并保留概率输出的原始含义。")
    bullet(doc, "unknown 保留为类别，不删除行；pdays=-1 通过 pdays_was_contacted 和 pdays_clean 显式表达，避免把 -1 当作普通数值。")

    h2(doc, "3.4 模型与超参数")
    body(
        doc,
        "比较 5 类模型：Logistic Regression（可解释线性基线）、Random Forest[11]、HistGradientBoosting、XGBoost[12] 和 LightGBM[13]。所有模型都使用同一套预处理和 3 折分层交叉验证（shuffle=True，random_state=42），以 ROC-AUC 为调参指标，共 46 组配置；不使用测试集调参。",
    )
    add_table(
        doc,
        "表 2  模型、搜索空间与 dev 3 折交叉验证结果",
        ["模型", "搜索空间（小网格）", "选定配置", "dev CV AUC", "调参耗时"],
        [
            ["Logistic Regression", "C {0.01, 0.1, 1, 10} × class_weight {None, balanced}", "C=0.1，class_weight=None", "0.625 ± 0.014", "8.3 s"],
            ["Random Forest", "max_depth {10, 20, None} × min_samples_leaf {5, 20}", "max_depth=10，min_samples_leaf=20", "0.642 ± 0.007", "64.5 s"],
            ["XGBoost", "max_depth {3, 5} × lr {0.03, 0.1} × scale_pos_weight {1, 4}", "max_depth=3，lr=0.03，scale_pos_weight=4", "0.640 ± 0.006", "29.0 s"],
            ["LightGBM", "num_leaves {15, 31} × lr {0.05, 0.1} × scale_pos_weight {1, 4}", "num_leaves=15，lr=0.05，scale_pos_weight=1", "0.628 ± 0.004", "40.5 s"],
            ["HistGradientBoosting", "lr {0.05, 0.1} × leaves {15, 31} × l2 {0, 1} × class_weight {None, balanced}", "lr=0.05，leaves=15，l2=1，class_weight=None", "0.626 ± 0.009", "195.1 s"],
        ],
        [3.6, 5.1, 4.2, 2.1, 1.4],
        font_size=8.2,
        left_cols=(1, 2),
    )
    note(doc, "注：AUC 为 3 折交叉验证均值 ± 标准差；耗时为该模型全部配置的累计拟合时间，受单线程运行环境影响，只作记录，不作性能结论。LightGBM 固定 n_estimators=400，XGBoost 固定 300，RF 固定 200 棵树，HGB 固定 max_iter=300 且关闭 early stopping。")

    h2(doc, "3.5 评估指标与统计不确定性")
    body(
        doc,
        "排序指标用 ROC-AUC 和 PR-AUC（average precision）；概率质量用 Brier、LogLoss、ECE 和 MCE。ECE 用 10 个等宽概率箱，计算 |平均预测概率 − 实际正例率| 的加权和；MCE 取各箱最大偏差。阈值指标（precision、recall、F1、MCC）在 0.5 下只作诊断，不作为部署阈值；不平衡任务中 0.5 往往不是业务最优。",
    )
    body(
        doc,
        "不确定性用 400 次 bootstrap 重采样估计 95% 置信区间；模型间比较用 400 次配对 bootstrap 的 AUC 差，报告差值的 95% CI 和是否跨 0。本文没有做多重比较校正，配对比较应视为探索性证据；PR-AUC 的 bootstrap 区间在正例较少时可能较宽。",
    )

    h2(doc, "3.6 概率校准与先验适应")
    body(
        doc,
        "在 cal_fit 上拟合 Platt（logistic 校准）和 Isotonic 校准，再把同一校准器应用到 test。Platt 的形式是 p' = σ(a + b·logit(p))，Isotonic 是分段单调映射；两者都只使用 cal_fit，不使用 test。校准效果用 Brier、ECE、平均预测概率以及校准截距/斜率评估。",
    )
    body(
        doc,
        "为处理先验变化，本文使用 Saerens 等人的 EM 标签漂移调整[3]：给定源先验 π_s 和目标先验 π_t，先按 w(p) 重新加权后验，再用加权后的平均后验更新 π_t，迭代至收敛；其中 w(p) = (π_t/π_s) / [(π_t/π_s) + ((1−π_t)/(1−π_s))·(1−p)/p]。EM 的假设是 p(x|y) 不变、只有 p(y) 变化；如果这一假设不成立，EM 可能收敛到错误值。本文同时报告从 dev 先验和 cal_fit 先验出发的三组结果，并加入使用真实测试先验的 oracle 诊断（不可部署，仅作上界）。",
    )

    h2(doc, "3.7 成本敏感决策与容量约束")
    body(
        doc,
        "收益/成本是假设情景，不是数据提供方的真实财务参数：每次成功认购奖励 100，每次外呼成本 20。对预测为正的客户外呼，净利润为 100·TP − 20·(TP+FP)，盈亏平衡概率为 20/100=0.20。本文同时报告固定阈值 0.20、测试集后验最优阈值（仅诊断）和固定容量 Top-k（k=30%）三种策略。Top-k 只按概率排序取前 30%，不依赖某个固定阈值，更接近“外呼团队只有有限坐席”的运营约束；30% 是事前设定的示例容量，不是从测试集调出来的最优值。",
    )

    h2(doc, "3.8 保形预测与 CRC-FNR")
    body(
        doc,
        "保形预测在 cal_conf 上计算非一致性分数，再用测试集评估经验覆盖。LAC 使用分数 1−p_y，Mondrian 按真实类别分别取分位数，Weighted 使用标签漂移权重做加权分位数[6–9]。名义覆盖为 1−α；如果校准集与测试集可交换，覆盖应有有限样本保证；本数据的时间漂移破坏了可交换性，因此本文把覆盖不足本身作为结果报告。",
    )
    body(
        doc,
        "CRC-FNR 的风险目标是控制假阴性率 FNR ≤ α。它在 cal_conf 上用二项尾概率选择阈值 λ，使得 P(FNR > α) 不超过小概率 δ；测试集只用于报告经验 FNR 和外呼比例。注意：CRC 的保证同样依赖可交换性，时间漂移下不能把经验 FNR 当作保证。",
    )

    h2(doc, "3.9 解释、公平与鲁棒性")
    body(
        doc,
        "主模型用测试集上的 permutation importance（AUC 下降，5 次重复）解释全局特征重要性；再用 LightGBM 的 TreeSHAP 在 2,000 行测试样本上作为辅助解释[10]。SHAP 的来源模型是 LightGBM，不是最终 RF，因此只用于观察“模型可能依赖什么”，不替代 RF 的置换重要性。PDP 只作为补充诊断，不在正文展开。",
    )
    body(
        doc,
        "公平性在 Top 30% 容量策略下按年龄组、职业、婚姻、教育、房贷、个人贷、联系渠道和上次结果分组，报告选择率、TPR、精确率和 disparate impact ratio（最小/最大选择率）。这些是描述性指标，不构成因果效应，也不等同于法律意义上的歧视认定。鲁棒性测试对测试集做四类扰动：数值高斯噪声、类别随机替换、类别替换为 unknown、数值缺失后中位数填补，各 3 个随机种子。",
    )


# ---------------------------------------------------------------------------
# Chapter 4
# ---------------------------------------------------------------------------
def build_experiment(doc):
    h1(doc, "4 实验设置与实现", page_break=True)
    h2(doc, "4.1 环境与运行")
    body(
        doc,
        "实验在 Windows、CPU 环境下完成，Python 3.13.2；主要版本为 numpy 2.3.3、pandas 2.3.3、scipy 1.16.2、scikit-learn 1.7.2、matplotlib 3.10.7、joblib 1.5.2、xgboost 3.4.1、lightgbm 4.7.0、shap 0.54.1。为兼容受限环境中的 joblib 命名管道限制，所有模型统一 n_jobs=1，HGB 的并行线程通过 OMP_NUM_THREADS=1 等环境变量限制；这会影响运行时间，但不改变模型定义或评估结果。",
    )
    body(
        doc,
        "5 个模型共 46 组配置，3 折交叉验证累计拟合时间约 337 秒（约 5.6 分钟）。其中 HGB 的 16 组配置耗时 195.1 秒，是最慢的；RF 的 6 组配置耗时 64.5 秒。该耗时仅用于说明复现成本，不作为模型优劣依据。",
    )

    h2(doc, "4.2 实验流程与测试集使用规则")
    body(
        doc,
        "完整流程由三个脚本组成：stage1_eda.py 做数据审计和 7 张 EDA 图；stage2_train.py 在 dev 上做 3 折调参，保存 5 个模型和预测分数；stage3_analysis.py 做校准、EM、成本/容量、保形/CRC、解释、公平、鲁棒、漂移和消融。测试集只在 stage3 的最后评估阶段读取；所有模型、校准器、保形分位数和 CRC 阈值都在 dev/cal 上拟合。",
    )
    bullet(doc, "**模型选择**：严格按 dev CV AUC 排序，选 Random Forest；测试集上 Logistic Regression 更高这一事实不用于改选模型。")
    bullet(doc, "**校准**：Platt/Isotonic 只拟合 cal_fit；保形和 CRC 只使用 cal_conf；测试集只用于报告覆盖/FNR。")
    bullet(doc, "**oracle 诊断**：使用真实测试先验的校准和“测试集最优阈值”是上界展示，明确标注“不可部署”，不进入任何策略选择。")
    bullet(doc, "**可复现**：所有随机种子为 42；原始数据、划分、预测分数和结果表都保留；11 个单元测试覆盖切分、特征、ECE、保形、CRC、EM 和先验调整。")

    h2(doc, "4.3 复现与数据指纹")
    body(
        doc,
        "仓库已包含 data/raw/bank-full.csv，因此 scripts/download_data.py 只是可选的重下载步骤。bank-full.csv 的大小为 4,610,348 字节，SHA256 为 D1513EC63B385506F7CFCE9F2C5CAA9FE99E7BA4E8C3FA264B3AAF0F849ED32D。分析与报告应使用同一份文件；如果数据更新，数值会变化。",
    )
    body(
        doc,
        "复现命令见附录 A。所有报告数字均由 results/tables 中的 CSV 和 results/figures 中的图生成；scripts/build_report.py 只读取已有结果，不参与模型选择或测试集调参。",
    )


# ---------------------------------------------------------------------------
# Chapter 5
# ---------------------------------------------------------------------------
def build_results(doc):
    h1(doc, "5 结果分析", page_break=True)

    h2(doc, "5.1 模型比较：dev 最好的模型，测试不一定最好")
    body(
        doc,
        "表 3 给出 5 个模型的 dev CV AUC、测试 AUC、PR-AUC、LogLoss、Brier、ECE 和平均预测概率；图 8 给出测试 AUC 与 PR-AUC 的 95% bootstrap 置信区间。测试集正例率为 0.3158，PR-AUC 的随机基线约为 0.3158。",
    )
    add_table(
        doc,
        "表 3  测试集主要指标（括号内为 400 次 bootstrap 95% CI）",
        ["模型", "dev CV AUC", "测试 AUC", "测试 PR-AUC", "LogLoss", "Brier", "ECE", "平均预测"],
        [
            ["Logistic Regression", "0.6250", "0.6396 (0.6284, 0.6509)", "0.4244 (0.4079, 0.4419)", "1.0336", "0.2757", "0.2531", "0.0668"],
            ["Random Forest", "0.6423", "0.6147 (0.6024, 0.6270)", "0.3884 (0.3733, 0.4064)", "0.9171", "0.2744", "0.2461", "0.0698"],
            ["XGBoost", "0.6404", "0.6125 (0.6004, 0.6248)", "0.3971 (0.3807, 0.4157)", "0.6981", "0.2374", "0.1587", "0.2043"],
            ["LightGBM", "0.6279", "0.6050 (0.5923, 0.6174)", "0.4010 (0.3859, 0.4197)", "0.9449", "0.2696", "0.2401", "0.0991"],
            ["HistGradientBoosting", "0.6262", "0.6045 (0.5923, 0.6162)", "0.4004 (0.3842, 0.4191)", "0.9860", "0.2737", "0.2444", "0.0829"],
        ],
        [3.7, 1.5, 2.8, 2.8, 1.4, 1.3, 1.3, 1.3],
        font_size=7.8,
    )
    note(doc, "注：PR-AUC 为 average precision；测试集正例率为 0.3158。RF 与 LR 的粗体在正文中单独指出：RF 是 dev CV 选择结果，LR 是测试 AUC 最高者，但后者不用于改选。")
    figure(doc, "model_comparison.png", "图 8 五个模型的测试 ROC-AUC 与 PR-AUC（95% bootstrap CI）；LR 的测试 AUC 最高，RF 的 dev CV 最高。", width=14.5)
    body(
        doc,
        "按 dev CV，Random Forest 以 0.6423±0.0069 排在第一位，其次是 XGBoost（0.6404±0.0058）、LightGBM（0.6279±0.0044）、HGB（0.6262±0.0094）和 Logistic Regression（0.6250±0.0138）。但在测试集上，**Logistic Regression 的 AUC 0.6396 最高，Random Forest 只有 0.6147**；后者与 LR 的配对差为 −0.0249（95% CI [−0.0327, −0.0162]），差异显著。表 4 给出全部配对比较。",
    )
    add_table(
        doc,
        "表 4  测试 AUC 的配对 bootstrap 差异（正值为 RF 更好）",
        ["比较", "ΔAUC", "95% CI", "是否显著"],
        [
            ["Random Forest − XGBoost", "0.0019", "[−0.0033, 0.0075]", "否"],
            ["Random Forest − LightGBM", "0.0092", "[0.0002, 0.0171]", "是"],
            ["Random Forest − HGB", "0.0099", "[0.0016, 0.0177]", "是"],
            ["Random Forest − Logistic Regression", "−0.0249", "[−0.0327, −0.0162]", "是"],
        ],
        [8.0, 2.6, 3.6, 1.9],
        font_size=8.5,
    )
    body(
        doc,
        "这一反转说明模型选择对时间漂移非常敏感：dev CV 的差异（RF 比 LR 高 0.017）在测试集上不仅消失，还反向变成 LR 高 0.025。我们**没有**根据测试结果把最终模型改成 LR，因为那是在用测试集做选择，会造成新的评估偏差；正文后续的校准、决策、保形和公平性都基于 dev 选出的 RF。这个反转本身是重要结论：在漂移下，“哪个模型最好”不是一个稳定答案。",
    )
    body(
        doc,
        "另一个容易被 accuracy 掩盖的现象是阈值 0.5 下的行为：Random Forest 的 TP=0，recall=0、F1=0，但 accuracy 仍有 0.6842——因为它几乎把所有客户判为 no。LR 的 recall 也只有 0.0291。这再次说明，在不平衡且概率整体偏低的场景中，0.5 阈值没有业务意义，必须结合成本/容量重新定义决策规则。",
    )
    body(
        doc,
        "从概率质量看，XGBoost 的 LogLoss（0.6981）、Brier（0.2374）和 ECE（0.1587）最好，LGBM 次之；但 XGBoost 的 AUC 不是最高。排序能力、概率校准和业务决策是三个不同目标，不能用一个指标同时替代。",
    )

    h2(doc, "5.2 泄漏与切分消融：离线高分是怎么来的")
    body(
        doc,
        "为了量化随机切分和 duration 的影响，本文用同一个 Random Forest 配置做了 4 组消融：预叫号特征 + 时间切分（基线）、加 duration + 时间切分、预叫号特征 + 分层随机 80/20、加 duration + 分层随机 80/20。结果见表 5 和图 9。",
    )
    add_table(
        doc,
        "表 5  协议与特征消融（同一 Random Forest 配置）",
        ["特征", "切分", "测试 AUC", "PR-AUC", "Brier", "ECE", "相对基线 ΔAUC"],
        [
            ["预叫号", "时间 64/16/20", "0.6147", "0.3884", "0.2744", "0.2461", "—"],
            ["预叫号 + duration", "时间 64/16/20", "0.7357", "0.5083", "0.2634", "0.2469", "+0.1210"],
            ["预叫号", "分层随机 80/20", "0.8022", "0.4594", "0.0816", "0.0198", "+0.1875"],
            ["预叫号 + duration", "分层随机 80/20", "0.9261", "0.6118", "0.0671", "0.0417", "+0.3114"],
        ],
        [3.3, 2.7, 1.8, 1.6, 1.5, 1.5, 2.5],
        font_size=8.2,
    )
    note(doc, "注：随机切分使用全数据的 80/20 分层抽样，测试正例率 0.1170；时间切分测试正例率 0.3158。两组测试期分布不同，差异不仅来自切分方式，也来自测试期正例率；但随机切分的“同分布记忆”效应是 AUC 提升的主要原因。")
    figure(doc, "leakage_ablation.png", "图 9 协议与特征消融：随机切分和 duration 都显著抬高 ROC-AUC / PR-AUC。", width=14.5)
    body(
        doc,
        "结果非常直接：仅把时间切分换成随机切分，预叫号 AUC 就从 0.6147 跳到 0.8022（+0.1875）；加入 duration 后，时间切分下 AUC 升至 0.7357（+0.1210），随机切分下升至 0.9261（+0.3114）。如果只看 0.9261，这个模型看起来“几乎完美”，但它同时使用了通话时长和同一时间段的客户，部署时两者都不可得。",
    )
    body(
        doc,
        "随机切分的 Brier 和 ECE 也明显更好（Brier 0.0816、ECE 0.0198），这提醒我们：**在同一时间期内的随机切分上，校准很容易看起来很好**，因为训练集和测试集的先验、特征分布几乎一致；一旦换到未来时间，校准迅速恶化。第 5.3 节会在时间切分上看到这一点。",
    )
    body(
        doc,
        "因此，后文的校准、保形、成本和公平性只在时间切分上讨论；随机切分仅作为“错误评估方式”的对照出现，不作为任何部署结论的依据。",
    )

    h2(doc, "5.3 校准与先验适应：Platt 有改善，但漂移下仍不够")
    body(
        doc,
        "表 6 比较原始 RF 概率、Platt、Isotonic、EM 调整和 oracle 诊断的 Brier、ECE、平均预测概率、校准截距和斜率；图 10 给出测试集可靠性曲线和概率分布。真实测试正例率为 0.3158。",
    )
    add_table(
        doc,
        "表 6  测试集校准结果（RF 主模型）",
        ["方法", "Brier", "ECE", "平均预测", "截距", "斜率"],
        [
            ["原始概率", "0.2744", "0.2461", "0.0698", "0.520", "0.465"],
            ["Platt", "0.2365", "0.1604", "0.1895", "−0.163", "0.384"],
            ["Isotonic", "0.2692", "0.2055", "0.2388", "−0.771", "0.039"],
            ["EM（原始概率）", "0.4928", "0.5321", "0.8479", "−1.647", "0.464"],
            ["oracle（原始概率）", "0.2190", "0.0462", "0.3530", "−0.491", "0.464"],
            ["Platt + oracle", "0.2232", "0.0498", "0.3566", "−0.547", "0.384"],
        ],
        [4.2, 2.0, 2.0, 2.4, 2.2, 2.2],
        font_size=8.5,
    )
    note(doc, "注：Brier 和 ECE 越低越好；真实正例率 0.3158。oracle 使用测试集真实先验，仅作上界诊断，不可部署。")
    figure(doc, "calibration_curves.png", "图 10 测试集可靠性曲线与预测概率分布；Platt 改善但仍未贴合对角线。", width=14.5)
    body(
        doc,
        "Platt 校准把 Brier 从 0.2744 降到 0.2365，把 ECE 从 0.2461 降到 0.1604，是三种可部署方法中最好的；但它仍远未校准：平均预测概率只有 0.1895，真实正例率是 0.3158，整体低预测；校准斜率 0.384 远小于理想值 1，说明概率的 logit 幅度仍与结果不匹配。Isotonic 的 Brier 反而升到 0.2692、斜率只有 0.039，可能因为 cal_fit 样本有限且时间偏移，分段映射在测试期不稳定。",
    )
    body(
        doc,
        "EM 的结果更值得警惕。表 7 显示，从 dev 先验 0.0498 出发，EM 迭代 651 次“收敛”到 0.8479，远高于真实值 0.3158；从 cal_fit 先验 0.1455 出发，原始概率、Platt 和 Isotonic 三种源分别得到 1e-6、0.7390 和 0.6816，也都没有恢复真实先验。它们都报告 converged=True，但**收敛不等于正确**：标签漂移假设 p(x|y) 不变在时间漂移下不成立，EM 的固定点可能远离真实先验。",
    )
    add_table(
        doc,
        "表 7  EM 标签漂移先验估计（均报告收敛）",
        ["输入", "源先验", "估计目标先验", "真实测试先验", "迭代", "Brier"],
        [
            ["原始概率（源=dev）", "0.0498", "0.8479", "0.3158", "651", "0.4928"],
            ["原始概率（源=cal_fit）", "0.1455", "0.000001", "0.3158", "18", "0.3158"],
            ["Platt（源=cal_fit）", "0.1455", "0.7390", "0.3158", "327", "0.3896"],
            ["Isotonic（源=cal_fit）", "0.1455", "0.6816", "0.3158", "166", "0.3523"],
        ],
        [5.2, 2.2, 3.0, 2.6, 1.6, 1.8],
        font_size=8.5,
    )
    body(
        doc,
        "oracle 的诊断显示：即使用真实测试先验做 oracle 调整，原始 RF 的 Brier 最好能到 0.2190、ECE 到 0.0462；Platt+oracle 的 Brier 0.2232、ECE 0.0498。oracle 证明“先验错误”确实是校准差的重要原因，但它也说明**即使知道真实先验，排序和条件概率形状并不会自动变好**；oracle 使用了测试标签，不能部署。",
    )
    body(
        doc,
        "这一节回答 RQ3：**Platt/Isotonic 能改善校准，但在协变量+标签共同漂移下不能恢复校准；EM 的标签漂移假设被违反，估计可能严重偏离，且“收敛”不能作为正确性的证据。** 如果要在真实业务中使用校准，必须获得近期标注数据做滚动再校准，或使用对协变量漂移更稳健的方法，而不是假定 p(x|y) 不变。",
    )

    h2(doc, "5.4 成本与容量：固定阈值不稳，容量策略更可执行")
    body(
        doc,
        "表 8 给出在收益 100、成本 20 的假设下，按固定阈值 0.20 的决策结果；“测试最优”列是在测试集上事后搜索的最佳阈值，仅作上界诊断。图 11 给出利润—阈值曲线和决策曲线。",
    )
    add_table(
        doc,
        "表 8  成本敏感决策（收益 100 / 成本 20，盈亏平衡阈值 0.20）",
        ["方法", "外呼人数", "利润", "利润/人", "精确率", "召回率", "测试最优阈值（诊断）"],
        [
            ["原始概率", "646", "13,880", "1.53", "0.4149", "0.0938", "0.03 → 11.94/人"],
            ["Platt", "2,481", "52,280", "5.78", "0.4107", "0.3568", "0.09 → 12.05/人"],
            ["EM 调整", "9,043", "104,740", "11.58", "0.3158", "1.0000", "0.78 → 12.05/人"],
            ["oracle 原始", "8,359", "108,020", "11.95", "0.3292", "0.9636", "0.23 → 12.05/人"],
            ["Platt + oracle", "7,905", "108,300", "11.98", "0.3370", "0.9328", "0.21 → 12.09/人"],
        ],
        [2.7, 1.8, 1.8, 1.8, 1.9, 1.9, 3.7],
        font_size=8.0,
    )
    note(doc, "注：利润 = 100·TP − 20·(TP+FP)；外呼人数 = TP+FP。最后一列使用测试集标签，仅用于展示“若知道未来”的上界，不进入任何部署策略。")
    figure(doc, "decision_profit.png", "图 11 利润—阈值曲线与决策曲线；固定阈值 0.20 下，原始概率和 Platt 的行为差异很大。", width=14.5)
    body(
        doc,
        "固定阈值 0.20 下，原始 RF 只外呼 646 人、利润 13,880；Platt 外呼 2,481 人、利润 52,280；EM 调整因为把几乎所有客户都推高，外呼全部 9,043 人、利润 104,740。EM 的“高利润”不是因为模型更好，而是因为测试正例率高达 31.58%，把所有客户都叫一遍本身就能赚钱；它比 Platt 多外呼 3.6 倍，实际运营中很难接受。oracle 原始和 Platt+oracle 的利润分别 108,020 和 108,300，是上界。",
    )
    body(
        doc,
        "表 9 给出 Top 30% 容量策略（2,713 人）的结果：TP 1,115、FP 1,598、FN 1,741，精确率 0.4110、召回率 0.3904、FNR 0.6096、提升倍数 1.3013、利润 57,240。按每次外呼计算，Top 30% 的利润/外呼约 21.10，而全量外呼为 104,740/9,043≈11.58；容量策略用更少的外呼获得了更高的“每次外呼利润”，但总利润低于全量外呼 104,740，因为测试期正例率太高，多打电话本身是赚钱的。",
    )
    add_table(
        doc,
        "表 9  Top 30% 容量策略（测试集，k=2,713）",
        ["策略", "外呼人数", "TP", "FP", "FN", "利润", "精确率", "召回率"],
        [
            ["Top 30% EM 分数", "2,713", "1,115", "1,598", "1,741", "57,240", "0.4110", "0.3904"],
        ],
        [3.4, 1.9, 1.3, 1.3, 1.3, 1.8, 2.0, 2.0],
        font_size=8.5,
    )
    body(
        doc,
        "Top-k 只依赖排序，不依赖概率的绝对水平；对任何单调校准，Top-k 选出的客户集合不变。这既是优点（对校准误差不敏感），也是限制（无法回答“该不该打这个电话”的绝对收益问题）。如果业务只受坐席容量约束，Top-k 更可执行；如果业务要在“打或不打”之间做边际决策，仍然需要可靠的概率，而第 5.3 节说明这在漂移下很难。",
    )
    body(
        doc,
        "这一节回答 RQ4：**固定阈值在漂移下不稳定，测试集最优阈值只能作为上界；Top-k 容量策略更稳健、更接近运营约束，但它的收益取决于真实容量和测试期正例率，不能把高利润误读为模型校准良好。** 另外，收益 100/成本 20 只是情景假设，真实业务需要用自己的成本曲线重算。",
    )

    h2(doc, "5.5 保形与 CRC：名义保证在漂移下失效或代价很高")
    body(
        doc,
        "表 10 给出 LAC、Mondrian 和 Weighted(label-shift) 在 α=0.05/0.10/0.20 下的经验覆盖；图 12 同时显示平均预测集合大小。由于时间漂移破坏可交换性，经验覆盖没有达到名义的 1−α。",
    )
    add_table(
        doc,
        "表 10  保形预测的经验覆盖（Platt 概率）",
        ["方法", "α", "目标覆盖", "经验覆盖", "class 0", "class 1", "平均集合大小"],
        [
            ["LAC", "0.05", "0.95", "0.9435", "1.0000", "0.8211", "1.716"],
            ["LAC", "0.10", "0.90", "0.8477", "1.0000", "0.5179", "1.407"],
            ["LAC", "0.20", "0.80", "0.4965", "0.7257", "0.0000", "0.682"],
            ["Mondrian", "0.05", "0.95", "0.8411", "0.7747", "0.9849", "1.708"],
            ["Mondrian", "0.10", "0.90", "0.7848", "0.6984", "0.9720", "1.590"],
            ["Mondrian", "0.20", "0.80", "0.6762", "0.5578", "0.9328", "1.375"],
            ["Weighted(label-shift)", "0.05", "0.95", "0.9269", "1.0000", "0.7686", "1.655"],
            ["Weighted(label-shift)", "0.10", "0.90", "0.8216", "0.9997", "0.4359", "1.336"],
            ["Weighted(label-shift)", "0.20", "0.80", "0.5497", "0.8033", "0.0004", "0.771"],
        ],
        [4.8, 1.2, 1.5, 1.6, 1.6, 1.6, 2.0],
        font_size=8.0,
    )
    note(doc, "注：Weighted 使用 EM 从原始 RF 估计的目标先验 0.8479；由于 EM 已被证明失效，Weighted 的结果只作诊断，不代表有效方法。")
    figure(doc, "conformal_coverage.png", "图 12 保形预测的经验覆盖率与平均集合大小；名义覆盖率（虚线）在多数设置下未达到。", width=14.5)
    body(
        doc,
        "LAC 在 α=0.05 时覆盖 0.9435（目标 0.95，接近但未达标），α=0.10 时 0.8477（目标 0.90），α=0.20 时只有 0.4965（目标 0.80），偏离幅度随 α 增大；Mondrian 更差，α=0.10 只覆盖 0.7848。Weighted 使用了 EM 估计的错误先验 0.8479，α=0.10 覆盖 0.8216，也不能视为有效。集合大小并非越大越好：LAC 在 α=0.20 时集合缩小到 0.682，覆盖却崩到 0.4965，说明它通过“少给标签”换来了错误的高置信，而不是可靠的不确定性。",
    )
    body(
        doc,
        "表 11 给出 CRC-FNR 的结果。为了把 FNR 控制在 α，CRC 需要非常高的外呼比例：α=0.05 时外呼 97.0% 的客户，α=0.10 时 94.0%，α=0.20 时 87.3%，α=0.30 时 78.9%。测试 FNR 确实低于目标（0.0151/0.0280/0.0672/0.1225），但这是在一个被漂移的数据上观察到的经验结果；CRC 的理论保证依赖可交换性，不能把经验结果当作未来保证。",
    )
    add_table(
        doc,
        "表 11  CRC-FNR 风险控制（测试集）",
        ["α", "阈值", "测试 FNR", "外呼比例", "召回率", "精确率"],
        [
            ["0.05", "0.0601", "0.0151", "0.9704", "0.9849", "0.3206"],
            ["0.10", "0.0702", "0.0280", "0.9396", "0.9720", "0.3267"],
            ["0.20", "0.0846", "0.0672", "0.8732", "0.9328", "0.3374"],
            ["0.30", "0.0987", "0.1225", "0.7887", "0.8775", "0.3514"],
        ],
        [1.5, 2.4, 2.6, 2.8, 2.6, 2.6],
        font_size=8.5,
    )
    body(
        doc,
        "因此，RQ5 的答案是：**在时间漂移下，LAC/Mondrian/weighted conformal 的名义覆盖没有兑现；CRC-FNR 可以把经验 FNR 压低，但代价接近“给几乎所有客户打电话”，实际业务价值有限。** 保形和风险控制不是免费的“安全证书”，它们的前提被违反时，需要重新校准或采用更适合协变量漂移的方法。",
    )

    h2(doc, "5.6 解释性：月份与时间代理特征主导")
    body(
        doc,
        "图 13 是主模型 RF 的置换重要性（测试集 AUC 下降，5 次重复），图 14 是 LightGBM 的 TreeSHAP 摘要（2,000 行测试样本）。两者来源模型不同，方法也不同，但都指向同一类特征：月份及其编码、年龄、余额、pdays 和历史联系信息。",
    )
    figure(doc, "permutation_importance.png", "图 13 随机森林置换重要性 Top 15（AUC 下降）；month、month_num、month_sin 占据前三，balance 和 age 随后。", width=11.8)
    figure(doc, "shap_summary.png", "图 14 LightGBM TreeSHAP 摘要（2,000 行测试样本）；month_num、month_oct、age、balance_log、pdays 排名靠前。", width=11.2)
    body(
        doc,
        "置换重要性中，month（0.0383）、month_num（0.0240）、month_sin（0.0158）、balance_log（0.0133）、balance（0.0093）、poutcome（0.0065）、age（0.0061）、marital（0.0053）排在前列；SHAP 中 month_num（0.2356）、month_oct（0.2271）、age（0.1953）、marital_married（0.1358）、balance_log（0.1223）、pdays（0.1091）、poutcome_failure（0.1086）排在前列。月份被 month、month_num、month_sin、month_cos 等多个相关编码重复表达，重要性因此被分散；这不表示“月份是因果驱动因素”，更可能是月份与营销活动季节、年份、客户结构等时间漂移因素相关。",
    )
    body(
        doc,
        "另一个值得注意的点是 poutcome=success 没有进入 SHAP 前列。这与 2.3 节的观察一致：dev 中 poutcome=success 只有约 51 行，模型很难学到它的可靠效应；测试期它却占 14.39%，因此模型可能系统性地低估了“上次成功”客户的认购概率。第 5.7 节的分组公平性会看到这个症状：poutcome=success 组的选择率只有 0.319，尽管该组正例率高达 0.695。",
    )
    body(
        doc,
        "解释性结果只能说明“模型在依赖什么”，不能说明“什么导致认购”。如果要用于业务策略，需要配合因果设计（如 uplift 模型、随机对照试验）和领域知识；尤其不能把月份、pdays 这类与时间/历史策略相关的变量直接当作可干预的杠杆。",
    )

    h2(doc, "5.7 公平性：选择率差异与“上次成功”组的悖论")
    body(
        doc,
        "图 15 和表 12 给出 Top 30% 容量策略下的分组选择率、TPR、精确率和 disparate impact ratio。这些差异是描述性的：不同组的样本量、正例率和特征分布不同，不能直接解释为模型歧视；但它们提示部署前需要进一步的公平性审计。",
    )
    figure(doc, "fairness.png", "图 15 Top 30% 容量策略下的年龄组与职业组选择率、TPR；组间差异明显。", width=14.5)
    add_table(
        doc,
        "表 12  分组公平性汇总（Top 30% 容量）",
        ["属性", "组数", "选择率范围", "选择率差", "DI（最小/最大）", "TPR 差", "精确率范围"],
        [
            ["age_group", "5", "0.190–0.481", "0.291", "0.396", "0.247", "0.377–0.511"],
            ["job", "12", "0.137–0.598", "0.460", "0.230", "0.313", "0.259–0.471"],
            ["marital", "3", "0.222–0.400", "0.177", "0.557", "0.185", "0.396–0.437"],
            ["education", "4", "0.263–0.401", "0.138", "0.656", "0.093", "0.333–0.443"],
            ["housing", "2", "0.143–0.441", "0.298", "0.324", "0.201", "0.313–0.439"],
            ["loan", "2", "0.157–0.314", "0.157", "0.501", "0.157", "0.297–0.417"],
            ["contact", "3", "0.288–0.569", "0.281", "0.506", "0.070", "0.103–0.439"],
            ["poutcome", "4", "0.141–0.389", "0.248", "0.363", "0.299", "0.341–0.696"],
        ],
        [2.4, 1.1, 2.7, 2.0, 2.6, 1.6, 2.7],
        font_size=8.0,
    )
    body(
        doc,
        "年龄组中，60+ 的选择率 0.4808，40–49 只有 0.1902，选择率差 0.291、DI 0.396、TPR 差 0.247；职业组中，student 的选择率 0.5977，blue-collar 只有 0.1373，选择率差 0.460、DI 0.230、TPR 差 0.313。这些差异很大，但是否构成不公平需要结合业务目标、各组的正例率和成本来判断，不能仅凭选择率下结论。",
    )
    body(
        doc,
        "最值得深挖的是 poutcome=success 组：该组在测试期的正例率约 0.695，但 Top 30% 策略只选择了其中 0.319；相反，contact=unknown 组的选择率高达 0.569，精确率却只有 0.103。前者说明模型没有充分利用“上次成功”这个强信号（因为 dev 中该组太少），后者说明选择率高不等于选得准。公平性与漂移在这里交织：如果模型不能从训练期学到某个在测试期常见的特征，它就会系统性地低估该子群。",
    )
    body(
        doc,
        "这也提示，公平性审计不能只看总体 AUC；需要按关键子群报告选择率、TPR、精确率和样本量，并在部署前确认是否有足够的训练样本估计每个子群的条件概率。对于 dev 中稀有、test 中常见的特征（poutcome=success），更合理的做法是补充近期标注数据或采用分层先验，而不是直接依赖全局模型。",
    )

    h2(doc, "5.8 漂移与鲁棒性：主要风险是分布变化，不是测量噪声")
    body(
        doc,
        "表 13 给出 dev 与 test 之间最大的分布漂移：pdays、previous、poutcome 的 KS/TV 统计量约 0.446；unknown_count 0.418，contact 0.413，month 0.389；campaign 0.154，age 0.106，balance 0.116。所有 p 值都接近 0，但样本量 45,211 使小差异也显著，因此更应看效应量而不是 p 值。",
    )
    add_table(
        doc,
        "表 13  主要特征漂移（dev vs test）",
        ["特征", "类型", "dev", "test", "统计量（KS/TV）"],
        [
            ["pdays", "数值", "6.46", "111.01", "0.446"],
            ["previous", "数值", "0.14", "1.63", "0.446"],
            ["poutcome", "类别", "—", "—", "0.446"],
            ["unknown_count", "数值", "1.444", "0.592", "0.418"],
            ["contact", "类别", "—", "—", "0.413"],
            ["month", "类别", "—", "—", "0.389"],
            ["campaign", "数值", "3.12", "2.09", "0.154"],
            ["age", "数值", "40.7", "41.1", "0.106"],
            ["balance", "数值", "1,324", "1,359", "0.116"],
        ],
        [4.4, 1.6, 2.4, 2.4, 3.2],
        font_size=8.5,
    )
    note(doc, "注：数值特征用 KS 统计量，类别特征用总变差距离（TV）；p 值均接近 0，表中强调效应量。age/balance 的 dev/test 均值据 EDA 表，poutcome/contact/month 的分布差异见 drift_table.csv。")
    body(
        doc,
        "鲁棒性测试的结果见表 14 和图 16。30% 类别随机替换使 AUC 从 0.6147 降到 0.5979（−0.0168）；0.5σ 数值高斯噪声降到 0.6040（−0.0107）；30% 数值缺失后中位数填补降到 0.6077（−0.0070）；30% 类别替换为 unknown 反而略升到 0.6161。ECE 在所有扰动下都停在 0.242–0.246 附近，说明它不是测量噪声造成的，而是先验/分布漂移造成的。",
    )
    add_table(
        doc,
        "表 14  测试集鲁棒性（3 个随机种子的均值）",
        ["扰动", "水平", "AUC", "PR-AUC", "Brier", "ECE"],
        [
            ["干净", "0", "0.6147", "0.3884", "0.2744", "0.2461"],
            ["类别随机替换", "30%", "0.5979", "0.3769", "0.2730", "0.2419"],
            ["数值高斯噪声", "0.5σ", "0.6040", "0.3823", "0.2725", "0.2417"],
            ["数值缺失→中位数", "30%", "0.6077", "0.3847", "0.2738", "0.2446"],
            ["类别→unknown", "30%", "0.6161", "0.3910", "0.2741", "0.2465"],
        ],
        [4.2, 1.8, 2.0, 2.0, 2.0, 2.0],
        font_size=8.5,
    )
    figure(doc, "robustness.png", "图 16 四类测量扰动的 ROC-AUC 变化；相对时间漂移，噪声造成的下降较小。", width=13.8)
    body(
        doc,
        "这个结果符合直觉：模型在训练期学会了 unknown 类别，所以把类别值改成 unknown 不会让它崩溃；但时间漂移改变的是特征与目标的条件关系、类别分布和先验，这是任何“给测试数据加噪声”都无法模拟的。换句话说，鲁棒性测试通过，不代表漂移下可用；漂移测试才是更关键的。",
    )

    p = h2(doc, "5.9 研究问题综合回答")
    p.paragraph_format.page_break_before = True
    add_table(
        doc,
        "表 15  RQ 与证据对应",
        ["RQ", "关键证据", "回答"],
        [
            ["RQ1", "时间切分 + 预叫号：RF 测试 AUC 0.6147；dev CV 0.6423。", "排序能力有限，远低于随机切分的 0.8022；不能把离线高分当作部署能力。"],
            ["RQ2", "随机切分 +0.1875 AUC；duration +0.1210；RF CV 最高但 LR 测试最高（Δ−0.0249）。", "评估协议会显著改变结论；模型选择在漂移下不稳定，测试结果不能用于改选。"],
            ["RQ3", "Platt Brier 0.2365/ECE 0.1604；EM 估计 0.8479 vs 真实 0.3158；oracle Brier 0.2190。", "Platt 有改善但不能恢复校准；EM 的标签漂移假设不成立，收敛不等于正确。"],
            ["RQ4", "阈值 0.20：Platt 2,481 人/52,280；Top 30%：2,713 人/57,240；全量：104,740。", "固定阈值不稳；容量策略更可执行，但收益取决于容量、成本与测试期正例率。"],
            ["RQ5", "LAC α=0.10 覆盖 0.8477（目标 0.90）；CRC α=0.10 需外呼 93.96%。", "名义保形覆盖未兑现；CRC 可压 FNR 但代价接近全量外呼。"],
            ["RQ6", "月份主导重要性；年龄选择率差 0.291、职业差 0.460；扰动下 AUC 最低 0.5979。", "模型依赖时间代理特征，存在明显分组差异；测量鲁棒性较好，但漂移风险更大。"],
        ],
        [1.3, 7.0, 7.8],
        font_size=8.3,
        left_cols=(1, 2),
    )
    callout(
        doc,
        "一句话结论",
        "在时间漂移面前，离线 AUC 的可迁移性远低于通常假设；概率校准和保形保证也不是无条件的。对业务真正有用的不是再提高一个小数点的 AUC，而是明确漂移下的决策边界、风险预算与人工复核容量，并用最近期标注数据持续再校准。",
        fill="F5F8FB",
        title_size=10.5,
        body_size=10,
        width=16.0,
    )
    body(
        doc,
        "如果只能记住一句：**“随机切分下的高分、名义校准和名义覆盖，在漂移下都可能只是幻觉；先问数据怎么来的，再问模型有多好。”** 这也是本报告把负面结果和方法边界放在核心位置的原因。",
    )


# ---------------------------------------------------------------------------
# Chapter 6
# ---------------------------------------------------------------------------
def build_conclusion(doc):
    h1(doc, "6 结论与局限", page_break=True)
    h2(doc, "6.1 结论")
    bullet(
        doc,
        "**评估协议是第一位的。** 同一 RF 配置，时间切分 AUC 0.6147，随机切分 0.8022，加 duration 后 0.9261。如果不先固定时间协议和决策时点，模型比较没有意义。",
    )
    bullet(
        doc,
        "**漂移下模型选择不稳定。** RF 在 dev CV 最好，但测试 AUC 低于 LR 0.0249；我们保留 RF 作为最终模型，是为了避免用测试集改选，而不是宣称 RF 更优。",
    )
    bullet(
        doc,
        "**校准与 EM 不能自动解决问题。** Platt 改善 Brier/ECE，但平均预测仍远低于真实先验；EM 的标签漂移假设被协变量漂移破坏，估计严重偏离真实值。",
    )
    bullet(
        doc,
        "**决策要面向容量和风险，而不是单一阈值。** 固定阈值 0.20 在漂移下不稳定；Top-k 容量策略更可执行，但需要业务明确成本、容量和测试期正例率。",
    )
    bullet(
        doc,
        "**保形/CRC 的保证有条件。** 时间漂移下 LAC/Mondrian/weighted 覆盖不达标；CRC 压低 FNR 需要接近全量外呼。部署前必须重新校准，或采用适合协变量漂移的方法。",
    )
    bullet(
        doc,
        "**解释性与公平性需要谨慎。** 月份及其编码主导重要性，poutcome=success 因训练期稀有而被低估；年龄和职业组选择率差异明显。相关性和分组差异不等于因果，但提示了风险和后续审计方向。",
    )
    body(
        doc,
        "对“应该部署哪个模型”的回答是：如果只能按 dev CV 选一个排序模型，用 Random Forest；如果业务有明确容量约束，用 Top-k 排序；如果要做边际“打/不打”决策，必须先获得近期标注数据重新校准，不能依赖固定 0.20。无论选哪个，都应建立时间外验证和漂移监控，而不是一次性离线评估后上线。",
    )

    h2(doc, "6.2 局限")
    bullet(doc, "只有一个数据集、一个时间窗口；“时间漂移”结论不能自动外推到其他银行、地区或宏观环境。")
    bullet(doc, "收益 100/成本 20 是假设情景，不是数据提供方的真实财务参数；成本敏感结果应理解为机制演示，不是收益承诺。")
    bullet(doc, "公平性分析是描述性的，未估计因果效应，也未进行法律意义上的歧视认定；部分组样本量小。")
    bullet(doc, "SHAP 使用 LightGBM 作为辅助模型，不是最终 RF；解释性结论应结合模型间差异。")
    bullet(doc, "测试集用于报告 oracle 先验和测试最优阈值诊断，虽然未参与选择，但这些诊断不应被误用为部署结果。")
    bullet(doc, "没有做滚动 origin 验证、外部验证、多重比较校正或正式的选择性推断；bootstrap 也不能修复分布漂移。")

    h2(doc, "6.3 未来工作")
    body(
        doc,
        "下一步可以从四个方向推进：① 用滚动时间窗（rolling-origin）做多期验证，观察模型和校准随时间的退化；② 研究协变量漂移下的校准/保形方法（重要性加权、加权保形、选择性分类），而不是只假设标签漂移；③ 把公平性约束纳入 Top-k 或成本优化，在容量和组间差异之间做显式权衡；④ 如果业务允许，补充近期标注数据，做周期性再训练和再校准，并监控 pdays、poutcome、month、unknown_count 等漂移特征。",
    )
    body(
        doc,
        "在这些工作完成之前，最稳妥的部署方式是：把模型当作排序工具而不是“自动决策器”，设置人工复核和容量上限，保留回退策略，并对每次外呼的收益、拒绝率和分组影响做持续记录。",
    )


# ---------------------------------------------------------------------------
# References / appendix
# ---------------------------------------------------------------------------
def build_references(doc):
    h1(doc, "参考文献", page_break=True)
    refs = [
        "[1] Moro S, Cortez P, Rita P. A data-driven approach to predict the success of bank telemarketing[J]. Decision Support Systems, 2014, 62: 22–31. DOI: 10.1016/j.dss.2014.03.001.",
        "[2] Moro S, Rita P, Cortez P. Bank Marketing[DS]. UCI Machine Learning Repository, 2012. DOI: 10.24432/C5K306.",
        "[3] Saerens M, Latinne P, Decaestecker C. Adjusting the outputs of a classifier to new a priori probabilities: a simple procedure[J]. Neural Computation, 2002, 14(1): 21–41.",
        "[4] Platt J. Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods[M]//Advances in Large Margin Classifiers. Cambridge, MA: MIT Press, 1999: 61–74.",
        "[5] Niculescu-Mizil A, Caruana R. Predicting good probabilities with supervised learning[C]//Proceedings of the 22nd International Conference on Machine Learning. 2005: 625–632.",
        "[6] Angelopoulos A N, Bates S. A gentle introduction to conformal prediction and distribution-free uncertainty quantification[J]. arXiv:2107.07511, 2021.",
        "[7] Romano Y, Sesia M, Candès E J. Classification with valid and adaptive coverage[C]//Advances in Neural Information Processing Systems. 2020.",
        "[8] Angelopoulos A N, Bates S, Malik J, et al. Uncertainty sets for image classifiers using conformal prediction[C]//International Conference on Learning Representations. 2021.",
        "[9] Angelopoulos A N, Bates S, Fisch A, et al. Conformal risk control[J]. arXiv:2208.02814, 2022.",
        "[10] Lundberg S M, Lee S I. A unified approach to interpreting model predictions[C]//Advances in Neural Information Processing Systems. 2017.",
        "[11] Breiman L. Random forests[J]. Machine Learning, 2001, 45(1): 5–32.",
        "[12] Chen T, Guestrin C. XGBoost: a scalable tree boosting system[C]//Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. 2016: 785–794.",
        "[13] Ke G, Meng Q, Finley T, et al. LightGBM: a highly efficient gradient boosting decision tree[C]//Advances in Neural Information Processing Systems. 2017.",
        "[14] Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: machine learning in Python[J]. Journal of Machine Learning Research, 2011, 12: 2825–2830.",
        "[15] Hardt M, Price E, Srebro N. Equality of opportunity in supervised learning[C]//Advances in Neural Information Processing Systems. 2016.",
        "[16] Bird S, Dudík M, Edgar R, et al. Fairlearn: a toolkit for assessing and improving fairness in AI[R]. Microsoft Research, 2020.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.left_indent = Cm(0.0)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.18
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        add_rich(p, ref, size=9.2)


def code_block(doc, lines):
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_width(table, 16.0)
    cell = table.cell(0, 0)
    set_cell_width(cell, 16.0)
    set_cell_margins(cell, top=0.18, bottom=0.18, left=0.25, right=0.25)
    shade(cell, "F7F9FB")
    set_cell_border_left(cell, color=BLUE, size=18)
    first = True
    for line in lines:
        p = cell.paragraphs[0] if first else cell.add_paragraph()
        first = False
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.05
        run = p.add_run(line)
        set_run_font(run, name=MONO_FONT, size=8.4, color="1F2D3D")
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(4)
    p.add_run(" ").font.size = Pt(2)


def build_appendix(doc):
    h1(doc, "附录", page_break=True)
    h2(doc, "附录 A  复现命令与数据指纹")
    code_block(
        doc,
        [
            "python -m venv .venv",
            ".\\.venv\\Scripts\\Activate.ps1",
            "python -m pip install -r requirements.txt",
            "",
            "# data/raw/bank-full.csv 已随仓库提供；如需重下载：",
            "python scripts/download_data.py",
            "",
            "python -m src.stage1_eda",
            "python -m src.stage2_train",
            "python -m src.stage3_analysis",
            "python -m unittest discover -s tests -v",
            "",
            "# 可选：安装 python-docx 后重新生成报告",
            "python scripts/build_report.py",
        ],
    )
    body(
        doc,
        "说明：分析脚本使用项目虚拟环境中的 xgboost/lightgbm/shap；本报告由 bundled Python 的 python-docx 从 results/tables 和 results/figures 生成。受限环境中如遇 joblib 命名管道错误，可设置 OMP_NUM_THREADS=1、OPENBLAS_NUM_THREADS=1、MKL_NUM_THREADS=1；本仓库的模型均使用 n_jobs=1。",
    )
    body(
        doc,
        "数据指纹：bank-full.csv，4,610,348 字节，SHA256 D1513EC63B385506F7CFCE9F2C5CAA9FE99E7BA4E8C3FA264B3AAF0F849ED32D。测试：11 个 unittest 全部通过（包括时间切分、duration 排除、特征工程、ECE、保形分位数、CRC、EM 和先验调整）。",
    )

    h2(doc, "附录 B  主要输出索引")
    outputs = [
        ("results/tables/model_test_metrics.csv", "5 个模型的测试指标、bootstrap 区间和 0.5 阈值指标"),
        ("results/tables/model_cv_summary.csv", "dev 3 折 CV 的最优参数与耗时"),
        ("results/tables/paired_model_comparison.csv", "模型间配对 bootstrap AUC 差异"),
        ("results/tables/leakage_ablation.csv", "随机切分与 duration 的消融"),
        ("results/tables/calibration_metrics.csv", "原始/Platt/Isotonic/EM/oracle 的校准指标"),
        ("results/tables/label_shift_em.csv", "EM 的源先验、估计先验、迭代和 Brier"),
        ("results/tables/decision_summary.csv", "阈值 0.20、最优测试阈值与策略利润"),
        ("results/tables/policy_top30.csv", "Top 30% 容量策略的 TP/FP/FN/利润"),
        ("results/tables/conformal_table.csv", "LAC/Mondrian/weighted conformal 的覆盖"),
        ("results/tables/crc_table.csv", "CRC-FNR 的阈值、测试 FNR、外呼比例"),
        ("results/tables/fairness_summary.csv", "年龄/职业等分组选择率、TPR、DI"),
        ("results/tables/robustness_table.csv", "四类扰动的 AUC/Brier/ECE"),
        ("results/tables/drift_table.csv", "dev vs test 的 KS/TV 漂移统计"),
        ("results/tables/permutation_importance.csv", "RF 置换重要性"),
        ("results/tables/shap_importance.csv", "LightGBM SHAP 重要性"),
        ("results/tables/report_summary.json", "机器可读的结果摘要"),
        ("results/figures/", "报告使用的全部图（EDA、模型、校准、决策、保形、解释、公平、鲁棒、消融）"),
        ("results/predictions/", "测试/校准预测分数，可用于复算指标"),
    ]
    add_table(
        doc,
        "表 B1  结果文件索引",
        ["文件/目录", "内容"],
        [[a, b] for a, b in outputs],
        [7.0, 9.2],
        font_size=8.3,
        left_cols=(0, 1),
    )
    body(
        doc,
        "以上输出均由脚本真实生成，没有手工填写或占位符。报告中的主要数字可追溯到相应 CSV；图表由 stage1/stage3 生成，报告只做排版。",
    )

    h2(doc, "附录 C  报告写作与证据边界")
    body(
        doc,
        "本报告刻意区分“观察到的结果”和“可部署的结论”：随机切分和 duration 只用于错误评估的消融；oracle 和测试最优阈值只用于展示上界；保形覆盖和公平性指标只用于描述当前数据，不外推为普遍保证。所有局限已在 6.2 节列出，欢迎按仓库中的命令复现和质疑。",
    )
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(14)
    add_rich(p, "代码与报告：", size=9, color=MUTED, bold=True)
    add_hyperlink(p, "https://github.com/lueg777/machine_learning_porject", "github.com/lueg777/machine_learning_porject", size=9)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = configure_document()
    doc.core_properties.title = "银行电话营销中的泄漏识别、时序漂移与成本敏感决策"
    doc.core_properties.subject = "机器学习课程项目报告"
    doc.core_properties.author = "机器学习课程项目"
    doc.core_properties.keywords = "银行电话营销; 时间漂移; 概率校准; 保形预测; 成本敏感学习"

    build_cover(doc)
    add_body_header_footer(doc)
    build_abstract(doc)
    build_contents(doc)
    build_intro(doc)
    build_data(doc)
    build_method(doc)
    build_experiment(doc)
    build_results(doc)
    build_conclusion(doc)
    build_references(doc)
    build_appendix(doc)

    doc.save(str(OUT))
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    main()
