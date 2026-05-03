"""Render a Markdown document to PDF using ReportLab.

This is a lightweight renderer intended for project reports. It supports:
- ATX headings (`#`, `##`, ...)
- paragraphs
- block quotes (`> ...`)
- ordered and unordered list items
- Markdown tables
- inline code spans using backticks
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


INLINE_CODE_RE = re.compile(r"`([^`]+)`")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
ORDERED_RE = re.compile(r"^\d+\.\s+")
UNORDERED_RE = re.compile(r"^[-*]\s+")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_md", type=Path, help="Markdown file to render")
    parser.add_argument("output_pdf", type=Path, help="Output PDF path")
    return parser


def build_styles():
    styles = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "TitleCustom",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            alignment=TA_CENTER,
            spaceAfter=12,
        ),
        "h1": ParagraphStyle(
            "Heading1Custom",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=17,
            leading=21,
            spaceBefore=10,
            spaceAfter=8,
        ),
        "h2": ParagraphStyle(
            "Heading2Custom",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=18,
            spaceBefore=8,
            spaceAfter=6,
        ),
        "h3": ParagraphStyle(
            "Heading3Custom",
            parent=styles["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=15,
            spaceBefore=6,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "BodyCustom",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            spaceAfter=6,
        ),
        "list": ParagraphStyle(
            "ListCustom",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            leftIndent=18,
            firstLineIndent=-10,
            spaceAfter=4,
        ),
        "quote": ParagraphStyle(
            "QuoteCustom",
            parent=styles["BodyText"],
            fontName="Helvetica-Oblique",
            fontSize=10,
            leading=14,
            leftIndent=18,
            rightIndent=18,
            textColor=colors.HexColor("#444444"),
            spaceBefore=4,
            spaceAfter=8,
        ),
        "table": ParagraphStyle(
            "TableCustom",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=8,
            leading=10,
        ),
    }


def convert_inline(text: str) -> str:
    """Convert a small subset of inline Markdown to ReportLab markup."""

    def repl(match: re.Match[str]) -> str:
        return f'<font name="Courier">{escape(match.group(1))}</font>'

    return INLINE_CODE_RE.sub(repl, escape(text))


def is_table_separator(line: str) -> bool:
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    return bool(cells) and all(c and set(c) <= {"-", ":"} for c in cells)


def parse_table(lines: list[str], styles: dict, page_width: float) -> Table:
    rows = []
    for line in lines:
        if is_table_separator(line):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        rows.append([Paragraph(convert_inline(cell), styles["table"]) for cell in cells])

    col_count = max(len(row) for row in rows)
    normalized = []
    for row in rows:
        if len(row) < col_count:
            row = row + [Paragraph("", styles["table"]) for _ in range(col_count - len(row))]
        normalized.append(row)

    usable_width = page_width - 0.4 * inch
    col_widths = [usable_width / col_count] * col_count
    table = Table(normalized, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF7")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#9AA5B1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ]
        )
    )
    return table


def parse_markdown(text: str, styles: dict, page_width: float):
    lines = text.splitlines()
    story = []
    i = 0
    title_used = False

    while i < len(lines):
        line = lines[i].rstrip()

        if not line.strip():
            i += 1
            continue

        heading_match = HEADING_RE.match(line)
        if heading_match:
            level = len(heading_match.group(1))
            content = convert_inline(heading_match.group(2).strip())
            if level == 1 and not title_used:
                story.append(Paragraph(content, styles["title"]))
                title_used = True
            elif level == 1:
                story.append(Paragraph(content, styles["h1"]))
            elif level == 2:
                story.append(Paragraph(content, styles["h2"]))
            else:
                story.append(Paragraph(content, styles["h3"]))
            i += 1
            continue

        if line.lstrip().startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].strip() and lines[i].lstrip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            story.append(parse_table(table_lines, styles, page_width))
            story.append(Spacer(1, 0.16 * inch))
            continue

        if line.startswith(">"):
            quote_lines = []
            while i < len(lines) and lines[i].startswith(">"):
                quote_lines.append(lines[i][1:].strip())
                i += 1
            story.append(Paragraph(convert_inline(" ".join(quote_lines)), styles["quote"]))
            continue

        if ORDERED_RE.match(line) or UNORDERED_RE.match(line):
            list_lines = []
            while i < len(lines):
                current = lines[i].rstrip()
                if not current.strip():
                    break
                if ORDERED_RE.match(current) or UNORDERED_RE.match(current):
                    list_lines.append(current)
                    i += 1
                    continue
                break
            for item in list_lines:
                story.append(Paragraph(convert_inline(item), styles["list"]))
            story.append(Spacer(1, 0.04 * inch))
            continue

        paragraph_lines = [line.strip()]
        i += 1
        while i < len(lines):
            current = lines[i].rstrip()
            if not current.strip():
                i += 1
                break
            if (
                HEADING_RE.match(current)
                or current.lstrip().startswith("|")
                or current.startswith(">")
                or ORDERED_RE.match(current)
                or UNORDERED_RE.match(current)
            ):
                break
            paragraph_lines.append(current.strip())
            i += 1
        story.append(Paragraph(convert_inline(" ".join(paragraph_lines)), styles["body"]))

    return story


def add_page_number(canvas, doc):
    canvas.setFont("Helvetica", 9)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawRightString(doc.pagesize[0] - 0.5 * inch, 0.4 * inch, str(canvas.getPageNumber()))


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    input_text = args.input_md.read_text()
    args.output_pdf.parent.mkdir(parents=True, exist_ok=True)

    page_size = landscape(letter)
    doc = SimpleDocTemplate(
        str(args.output_pdf),
        pagesize=page_size,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.55 * inch,
        title=args.input_md.stem,
        author="OpenAI Codex",
    )

    styles = build_styles()
    story = parse_markdown(input_text, styles, page_size[0] - doc.leftMargin - doc.rightMargin)
    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    print(f"Wrote PDF to {args.output_pdf}")


if __name__ == "__main__":
    main()
