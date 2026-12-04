"""
Streaming text extraction for PDF, DOCX and TXT.

Design rule for large files: every function is a GENERATOR. Nothing here
ever builds a list of the whole document. A 900-page PDF must cost the same
memory as a 9-page one.

Each yielded unit is a Segment carrying enough provenance to cite it later.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

try:
    import pymupdf
except ImportError:  # PyMuPDF < 1.24 only exposes the old name
    import fitz as pymupdf

from docx import Document as DocxDocument
from docx.table import Table
from docx.text.paragraph import Paragraph

from .arabic import assess, normalize_display

# A page yielding fewer characters than this is treated as image-only.
OCR_THRESHOLD_CHARS = 60


@dataclass
class Segment:
    """One extracted unit, with everything needed to cite it later."""
    text: str
    page: int
    source: str                       # filename
    kind: str = "body"                # body | heading | table | ocr
    heading: str | None = None        # nearest preceding heading
    meta: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# PDF
# --------------------------------------------------------------------------

def _looks_like_heading(spans: list[dict], body_size: float) -> bool:
    if not spans:
        return False
    size = max(s.get("size", 0) for s in spans)
    bold = any(s.get("flags", 0) & 2 ** 4 for s in spans)
    return size > body_size * 1.15 or (bold and size >= body_size)


def _line_text(line: dict) -> str:
    """
    Rebuild a line's text, repairing reversed digit runs.

    In RTL PDFs, a Latin/Arabic-Indic digit run is a left-to-right island
    inside right-to-left text. Producers frequently emit its glyphs in
    right-to-left stream order, so "4820" extracts as "0284". This is the
    most dangerous Arabic extraction bug there is: the text still looks
    plausible, so the model cites a wrong number with full confidence.

    Ground truth is geometry, not stream order -- digits always read in
    ascending x. So we re-sort each digit run by its glyph's x position.
    """
    out: list[str] = []
    for span in line.get("spans", []):
        chars = span.get("chars")
        if not chars:                      # span-level fallback ("dict" mode)
            out.append(span.get("text", ""))
            continue

        run: list[dict] = []
        for ch in chars + [None]:
            is_digit = ch is not None and ch["c"].isdigit()
            if is_digit:
                run.append(ch)
                continue
            if run:
                run.sort(key=lambda c: c["bbox"][0])   # ascending x = reading order
                out.append("".join(c["c"] for c in run))
                run = []
            if ch is not None:
                out.append(ch["c"])
    return "".join(out)


def _median_font_size(page) -> float:
    sizes = []
    for block in page.get_text("dict").get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                if span.get("text", "").strip():
                    sizes.append(span.get("size", 0))
    if not sizes:
        return 10.0
    sizes.sort()
    return sizes[len(sizes) // 2]


def extract_pdf(path: str | Path, ocr: bool = False,
                force_ocr: bool = False, ocr_engine=None,
                ocr_dpi: int = 300) -> Iterator[Segment]:
    """
    Yield one Segment per text block, in reading order.

    Block-level extraction with sort=True is markedly better than raw
    page.get_text() for RTL and multi-column layouts.

    force_ocr ignores the embedded text layer entirely. Needed when a PDF has
    a BROKEN one: a subset-embedded font with a wrong or missing ToUnicode
    CMap yields plenty of characters, just not the right ones. Automatic OCR
    fallback triggers on an EMPTY page, so it never fires here -- the page
    looks full. Only a human reading the sample can tell the difference,
    which is what inspect_doc.py is for.
    """
    name = os.path.basename(str(path))
    doc = pymupdf.open(str(path))
    try:
        for pno in range(doc.page_count):
            page = doc.load_page(pno)

            if force_ocr:
                raw, conf = _ocr_page(page, ocr_engine, ocr_dpi)
                text = normalize_display(raw)
                if text.strip():
                    yield Segment(text=text, page=pno + 1, source=name,
                                  kind="ocr",
                                  meta={"ocr_confidence": conf, "dpi": ocr_dpi})
                continue

            body_size = _median_font_size(page)
            current_heading: str | None = None
            emitted = 0

            # rawdict gives per-glyph bboxes, needed to repair digit runs
            page_dict = page.get_text("rawdict", sort=True)
            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:      # 0 = text, 1 = image
                    continue

                spans, lines = [], []
                for line in block.get("lines", []):
                    spans.extend(line.get("spans", []))
                    lines.append(_line_text(line))

                raw = "\n".join(lines)
                text = normalize_display(raw)
                if not text.strip():
                    continue

                is_heading = _looks_like_heading(spans, body_size) and len(text) < 120
                if is_heading:
                    current_heading = text

                emitted += len(text)
                yield Segment(
                    text=text,
                    page=pno + 1,
                    source=name,
                    kind="heading" if is_heading else "body",
                    heading=None if is_heading else current_heading,
                    meta={"bbox": [round(v, 1) for v in block.get("bbox", ())]},
                )

            if emitted < OCR_THRESHOLD_CHARS:
                if ocr:
                    raw, conf = _ocr_page(page, ocr_engine, ocr_dpi)
                    if raw.strip():
                        yield Segment(text=normalize_display(raw), page=pno + 1,
                                      source=name, kind="ocr",
                                      meta={"ocr_confidence": conf,
                                            "dpi": ocr_dpi})
                else:
                    yield Segment(text="", page=pno + 1, source=name, kind="ocr",
                                  meta={"needs_ocr": True, "chars_found": emitted})
    finally:
        doc.close()


def _ocr_page(page, engine=None, dpi: int = 300) -> tuple[str, float]:
    """
    Rasterize and OCR one page. Imported lazily so tesseract stays optional.
    Returns (text, confidence) -- confidence lets low-quality pages be
    flagged rather than silently indexed as noise.
    """
    from .ocr import read_page
    r = read_page(page, engine=engine, dpi=dpi)
    return r.text, r.confidence


# --------------------------------------------------------------------------
# DOCX
# --------------------------------------------------------------------------

def _iter_docx_blocks(doc: DocxDocument):
    """
    Walk the document body in true reading order.
    python-docx's .paragraphs and .tables are separate lists that lose
    interleaving -- tables silently end up out of order. Walking the XML
    body avoids that.
    """
    from docx.oxml.ns import qn

    body = doc.element.body
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, doc)
        elif child.tag == qn("w:tbl"):
            yield Table(child, doc)


def extract_docx(path: str | Path) -> Iterator[Segment]:
    name = os.path.basename(str(path))
    doc = DocxDocument(str(path))
    current_heading: str | None = None
    page = 1  # DOCX has no real page numbers; we approximate by section

    for block in _iter_docx_blocks(doc):
        if isinstance(block, Paragraph):
            text = normalize_display(block.text)
            if not text.strip():
                continue
            style = (block.style.name or "").lower()
            is_heading = style.startswith("heading") or style in {"title", "subtitle"}
            if is_heading:
                current_heading = text
            yield Segment(text=text, page=page, source=name,
                          kind="heading" if is_heading else "body",
                          heading=None if is_heading else current_heading,
                          meta={"style": block.style.name})
        else:  # Table
            rows = []
            for row in block.rows:
                cells = [normalize_display(c.text).replace("\n", " ") for c in row.cells]
                if any(cells):
                    rows.append(" | ".join(cells))
            if rows:
                yield Segment(text="\n".join(rows), page=page, source=name,
                              kind="table", heading=current_heading,
                              meta={"rows": len(rows)})


# --------------------------------------------------------------------------
# TXT
# --------------------------------------------------------------------------

def extract_txt(path: str | Path, block_lines: int = 40) -> Iterator[Segment]:
    """Line-buffered so a 500 MB text file never lands in RAM."""
    name = os.path.basename(str(path))
    buf: list[str] = []
    page = 1
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            buf.append(line.rstrip("\n"))
            if len(buf) >= block_lines:
                text = normalize_display("\n".join(buf))
                if text.strip():
                    yield Segment(text=text, page=page, source=name)
                buf.clear()
                page += 1
    if buf:
        text = normalize_display("\n".join(buf))
        if text.strip():
            yield Segment(text=text, page=page, source=name)


# --------------------------------------------------------------------------
# Dispatcher
# --------------------------------------------------------------------------

EXTRACTORS = {".pdf": extract_pdf, ".docx": extract_docx, ".txt": extract_txt,
              ".md": extract_txt}


def extract(path: str | Path, **kwargs) -> Iterator[Segment]:
    ext = Path(path).suffix.lower()
    fn = EXTRACTORS.get(ext)
    if fn is None:
        raise ValueError(f"Unsupported file type: {ext}")
    if fn is not extract_pdf:
        for k in ("ocr", "force_ocr", "ocr_engine", "ocr_dpi"):
            kwargs.pop(k, None)
    yield from fn(path, **kwargs)


def report(path: str | Path, **kwargs) -> dict:
    """
    Extract and summarise quality WITHOUT accumulating the text.
    This is the function your ingestion worker calls to decide whether a
    document is usable before it spends GPU time embedding it.
    """
    pages: dict[int, int] = {}
    totals = {"segments": 0, "chars": 0, "headings": 0, "tables": 0,
              "ocr_segments": 0, "needs_ocr": [], "problems": {}}
    probe_total = 0

    for seg in extract(path, **kwargs):
        totals["segments"] += 1
        if seg.meta.get("needs_ocr"):
            totals["needs_ocr"].append(seg.page)
            continue
        totals["chars"] += len(seg.text)
        pages[seg.page] = pages.get(seg.page, 0) + len(seg.text)
        if seg.kind == "heading":
            totals["headings"] += 1
        if seg.kind == "table":
            totals["tables"] += 1
        if seg.kind == "ocr":
            totals["ocr_segments"] += 1
        q = assess(seg.text)
        probe_total += q.probe_hits
        for problem in q.problems():
            key = problem.split(":")[0]
            # Tables are column values and headings are fragments: the absence
            # of common function words there is expected, not a defect.
            if key == "NO_PROBES" and seg.kind in ("table", "heading"):
                continue
            totals["problems"][key] = totals["problems"].get(key, 0) + 1

    totals["pages"] = len(pages)
    totals["chars_per_page"] = round(totals["chars"] / len(pages), 1) if pages else 0
    totals["probe_hits"] = probe_total
    return totals