#!/usr/bin/env python3
"""
Generate test documents with KNOWN content.

    python tests/make_fixtures.py [outdir]

The point: extraction correctness is unfalsifiable on a random PDF, because
you cannot tell a missing paragraph from a paragraph that was never there.
With generated fixtures you know exactly what should come out, so you can
assert on it.

Produces:
  fixture_ar.docx   Arabic: headings, paragraphs, a table, planted markers
  fixture_ar.pdf    same content via LibreOffice (real Arabic text layer)
  fixture_big.txt   ~40k lines, for the streaming/memory test
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH

# Planted markers: unique strings that MUST survive extraction.
# If any is missing, extraction dropped content.
MARKERS = {
    "heading": "الفصل الثاني: بنية النظام",
    "body": "بلغ متوسط زمن الاستجابة 847 مللي ثانية في التجربة الأخيرة",
    "table": "قاعدة البيانات المتجهية",
    "diacritics": "كَتَبَ الطَّالِبُ بَحْثَهُ",
    "digits": "عدد المقاطع ٤٨٢٠ مقطعاً",
    "mixed": "يعتمد النظام على Qdrant و FastAPI معاً",
}

PARAGRAPHS = [
    "تهدف هذه الوثيقة إلى وصف بنية المنصة وصفاً تفصيلياً، بحيث يمكن لأي مطور "
    "إعادة بناء النظام اعتماداً عليها وحدها دون الرجوع إلى مصادر خارجية.",
    "يتألف النظام من خمس طبقات تعمل معاً ضمن تدفق واضح للبيانات، تبدأ من رفع "
    "المستند وتنتهي بعرض الإجابة مع مصادرها أمام المستخدم.",
    MARKERS["body"] + "، وهو رقم مقبول ضمن الحدود المطلوبة في كراس الشروط.",
    MARKERS["digits"] + " موزعة على ثلاثة مستندات مختلفة الأحجام.",
    MARKERS["mixed"] + " لتقديم خدمة بحث دلالي سريعة.",
    MARKERS["diacritics"] + " خلال الفصل الدراسي الماضي.",
]

TABLE = [
    ["الطبقة", "التقنية", "الدور"],
    ["الواجهة الأمامية", "React", "رفع المستندات والمحادثة"],
    ["الواجهة الخلفية", "FastAPI", "واجهات البرمجة والبث"],
    [MARKERS["table"], "Qdrant", "البحث الدلالي"],
]


def build_docx(path: Path) -> None:
    doc = Document()
    doc.styles["Normal"].font.name = "Arial"

    t = doc.add_heading("منصة ذكية لتحليل المستندات", level=0)
    t.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    doc.add_heading("الفصل الأول: المقدمة", level=1)
    for p in PARAGRAPHS[:3]:
        par = doc.add_paragraph(p)
        par.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    doc.add_heading(MARKERS["heading"], level=1)
    for p in PARAGRAPHS[3:]:
        par = doc.add_paragraph(p)
        par.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    tbl = doc.add_table(rows=0, cols=3)
    tbl.style = "Table Grid"
    for row in TABLE:
        cells = tbl.add_row().cells
        for cell, value in zip(cells, row):
            cell.text = value

    doc.add_heading("الفصل الثالث: الخلاصة", level=1)
    doc.add_paragraph("تم عرض البنية كاملة، وتبقى مرحلة التقييم التجريبي.")

    doc.save(str(path))


def find_soffice() -> str | None:
    """
    Locate LibreOffice. On Windows it installs to Program Files and is NOT
    added to PATH, which is why `soffice` alone fails there.
    """
    for name in ("soffice", "libreoffice"):
        found = shutil.which(name)
        if found:
            return found

    candidates = []
    if sys.platform == "win32":
        for var in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
            base = os.environ.get(var)
            if base:
                candidates.append(Path(base) / "LibreOffice" / "program" / "soffice.exe")
    elif sys.platform == "darwin":
        candidates.append(Path("/Applications/LibreOffice.app/Contents/MacOS/soffice"))

    for c in candidates:
        if c.exists():
            return str(c)
    return None


def build_pdf(docx_path: Path, outdir: Path) -> Path | None:
    """
    Convert DOCX -> PDF so the fixture has a genuine Arabic text layer.

    Route 1: LibreOffice (any OS).
    Route 2: Microsoft Word via docx2pdf (Windows/macOS, `pip install docx2pdf`).
    """
    pdf = outdir / (docx_path.stem + ".pdf")

    soffice = find_soffice()
    if soffice:
        try:
            subprocess.run(
                [soffice, "--headless", "--convert-to", "pdf",
                 "--outdir", str(outdir), str(docx_path)],
                check=True, capture_output=True, timeout=300,
            )
            if pdf.exists():
                return pdf
        except Exception as e:
            print(f"  ! LibreOffice failed: {type(e).__name__}", file=sys.stderr)

    try:
        from docx2pdf import convert          # needs MS Word installed
        convert(str(docx_path), str(pdf))
        if pdf.exists():
            return pdf
    except Exception:
        pass

    print(
        "  ! Could not produce a PDF fixture. The DOCX and TXT tests will still\n"
        "    run; PDF tests will be skipped. To enable them, either:\n"
        "      - install LibreOffice  (https://www.libreoffice.org/download)\n"
        "      - or:  pip install docx2pdf   (uses Microsoft Word)\n"
        "      - or:  open fixture_ar.docx in Word and Save As PDF next to it",
        file=sys.stderr,
    )
    return None


def build_big_txt(path: Path, lines: int = 40_000) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for i in range(lines):
            fh.write(f"السطر رقم {i} من الملف الكبير المستخدم في اختبار البث. ")
            fh.write("هذا نص عربي متكرر يهدف إلى قياس استهلاك الذاكرة أثناء المعالجة.\n")


def main() -> None:
    outdir = Path(sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures")
    outdir.mkdir(parents=True, exist_ok=True)

    docx = outdir / "fixture_ar.docx"
    build_docx(docx)
    print(f"  {docx}  ({docx.stat().st_size:,} bytes)")

    pdf = build_pdf(docx, outdir)
    if pdf:
        print(f"  {pdf}  ({pdf.stat().st_size:,} bytes)")

    big = outdir / "fixture_big.txt"
    build_big_txt(big)
    print(f"  {big}  ({big.stat().st_size:,} bytes)")

    print("\nMarkers that must survive extraction:")
    for k, v in MARKERS.items():
        print(f"  {k:12} {v}")


if __name__ == "__main__":
    main()
