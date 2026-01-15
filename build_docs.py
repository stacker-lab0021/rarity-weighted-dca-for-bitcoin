#!/usr/bin/env python3
"""Converts stacker_paper_v8 (PT and EN) from Markdown to DOCX with embedded charts."""

import re
import os
from docx import Document
from docx.shared import Inches, Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
GRAFICOS_DIR = os.path.join(BASE_DIR, "graficos")
OUTPUT_DIR   = os.path.join(BASE_DIR, "docs")

# Images inserted at the END of each section (just before the next heading)
SECTION_IMAGES = {
    "### 4.1": ["01_custo_medio_evolucao.png", "02_btc_acumulado.png"],
    "### 4.2": ["04_capital_por_regime.png"],
    "### 4.3": ["03_multiplicadores.png"],
    "### 4.4": ["08_curva_janelas.png",
                "janelas_01_delta_comparativo.png",
                "janelas_02_zscore_evolucao.png",
                "janelas_03_correlacao_z.png",
                "janelas_04_custo_medio_evolucao.png"],
    "### 4.6": ["7d_delta_comparativo.png", "7d_monday_effect.png"],
    "### 4.8": ["09_bear_2022.png"],
    "### 4.9": ["10_fronteira_eficiencia.png"],
    "### 4.10": ["07_aportes_diarios.png"],
    "### 4.11": ["06_portfolio_value.png"],
    "### 4.12": ["11_caixa_evolucao.png"],
    "### 4.13": ["12_dip_scatter.png"],
    "### 4.15": ["onchain_01_scatter_mvrv.png",
                 "onchain_02_timeseries.png",
                 "onchain_03_capital_mvrv.png",
                 "onchain_04_rolling_corr.png",
                 "onchain_05_scatter_puell.png"],
    "### 4.17": ["05_alpha_heatmap.png", "sweep_heatmap.png"],
}

AUTHOR = "stacker-lab0021"


def add_formatted_run(para, text):
    """Add text with bold/italic/inline-code to paragraph."""
    pattern = re.compile(r'(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)')
    parts = pattern.split(text)
    for part in parts:
        if part.startswith('**') and part.endswith('**'):
            run = para.add_run(part[2:-2])
            run.bold = True
        elif part.startswith('`') and part.endswith('`'):
            run = para.add_run(part[1:-1])
            run.font.name = 'Courier New'
            run.font.size = Pt(9)
        elif part.startswith('*') and part.endswith('*'):
            run = para.add_run(part[1:-1])
            run.italic = True
        elif part:
            para.add_run(part)


def add_image(doc, img_filename):
    """Insert centered image with caption."""
    img_path = os.path.join(GRAFICOS_DIR, img_filename)
    if not os.path.exists(img_path):
        print(f"  [warning] image not found: {img_filename}")
        return
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = para.add_run()
    run.add_picture(img_path, width=Inches(5.8))
    cap = doc.add_paragraph(img_filename.replace('.png', '').replace('_', ' '))
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if cap.runs:
        cap.runs[0].italic = True
        cap.runs[0].font.size = Pt(8.5)


def flush_table(doc, table_rows):
    """Render accumulated markdown table."""
    if not table_rows:
        return
    data_rows = [r for r in table_rows
                 if not re.match(r'^\s*\|[\s\-:|]+\|\s*$', r)]
    if not data_rows:
        return

    def parse_row(row):
        return [c.strip() for c in row.strip('| \t').split('|')]

    header   = parse_row(data_rows[0])
    body     = [parse_row(r) for r in data_rows[1:]]
    num_cols = max(len(header), *(len(r) for r in body) if body else [len(header)])

    tbl = doc.add_table(rows=1 + len(body), cols=num_cols)
    tbl.style = 'Table Grid'

    for j, cell_text in enumerate(header):
        if j >= num_cols:
            break
        cell = tbl.rows[0].cells[j]
        cell.text = ''
        para = cell.paragraphs[0]
        run = para.add_run(re.sub(r'\*\*(.+?)\*\*', r'\1', cell_text))
        run.bold = True
        run.font.size = Pt(9)

    for ri, row_data in enumerate(body):
        for j, cell_text in enumerate(row_data):
            if j >= num_cols:
                break
            clean = re.sub(r'\*\*(.+?)\*\*', r'\1', cell_text)
            tbl.rows[ri + 1].cells[j].text = clean
            for para in tbl.rows[ri + 1].cells[j].paragraphs:
                for run in para.runs:
                    run.font.size = Pt(9)

    doc.add_paragraph()


def convert(md_path, docx_path, section_images):
    with open(md_path, encoding='utf-8') as f:
        lines = f.readlines()

    doc = Document()

    # Clean metadata
    props = doc.core_properties
    props.author   = AUTHOR
    props.title    = ""
    props.subject  = ""
    props.keywords = ""
    props.comments = ""
    props.category = ""
    props.last_modified_by = AUTHOR

    # Margins
    sec = doc.sections[0]
    sec.top_margin    = Cm(2.5)
    sec.bottom_margin = Cm(2.5)
    sec.left_margin   = Cm(3.0)
    sec.right_margin  = Cm(2.5)

    in_code   = False
    code_buf  = []
    in_table  = False
    tbl_rows  = []
    pending   = []

    def flush_pending():
        for img in pending:
            add_image(doc, img)
        pending.clear()

    def set_pending(line):
        pending.clear()
        for key, imgs in section_images.items():
            if line.startswith(key):
                pending.extend(imgs)
                break

    for raw in lines:
        line = raw.rstrip('\n')

        # code block
        if line.strip().startswith('```'):
            if not in_code:
                in_code  = True
                code_buf = []
            else:
                in_code = False
                if code_buf:
                    text = '\n'.join(code_buf)
                    p = doc.add_paragraph()
                    p.paragraph_format.space_before = Pt(4)
                    p.paragraph_format.space_after  = Pt(4)
                    run = p.add_run(text)
                    run.font.name = 'Courier New'
                    run.font.size = Pt(8)
            continue

        if in_code:
            code_buf.append(line)
            continue

        # table
        if line.strip().startswith('|'):
            in_table = True
            tbl_rows.append(line)
            continue
        elif in_table:
            flush_table(doc, tbl_rows)
            tbl_rows  = []
            in_table  = False

        # blank line
        if not line.strip():
            continue

        # headings
        m = re.match(r'^(#{1,4})\s+(.+)', line)
        if m:
            flush_pending()
            set_pending(line)
            level = min(len(m.group(1)), 4)
            doc.add_heading(m.group(2), level=level)
            continue

        # horizontal rule
        if re.match(r'^---+$', line.strip()):
            continue

        # blockquote
        if line.startswith('>'):
            text = re.sub(r'^>\s*', '', line)
            p = doc.add_paragraph(style='Quote')
            add_formatted_run(p, text)
            continue

        # list
        if re.match(r'^[-*]\s+', line):
            text = re.sub(r'^[-*]\s+', '', line)
            p = doc.add_paragraph(style='List Bullet')
            add_formatted_run(p, text)
            continue

        # normal paragraph
        p = doc.add_paragraph()
        add_formatted_run(p, line)

    if in_table:
        flush_table(doc, tbl_rows)
    flush_pending()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    doc.save(docx_path)
    print(f"Generated: {docx_path}")


if __name__ == '__main__':
    convert(
        os.path.join(BASE_DIR, "stacker_paper_v8_pt.md"),
        os.path.join(OUTPUT_DIR, "stacker_paper_v8_pt.docx"),
        SECTION_IMAGES,
    )
    convert(
        os.path.join(BASE_DIR, "stacker_paper_v8_en.md"),
        os.path.join(OUTPUT_DIR, "stacker_paper_v8_en.docx"),
        SECTION_IMAGES,
    )
