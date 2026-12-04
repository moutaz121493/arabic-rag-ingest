"""
Extraction tests against generated fixtures with known content.

    python tests/make_fixtures.py tests/fixtures
    pytest backend/tests/test_extract.py -v
"""
import sys
import tracemalloc
from pathlib import Path

import pytest

def _project_root() -> Path:
    """Find the directory containing app/rag/ by walking upward. OS-agnostic."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "app" / "rag" / "arabic.py").exists():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            return parent
    raise SystemExit(
        "Cannot find app/rag/arabic.py. Expected layout:\n"
        "    <project>/app/rag/arabic.py\n"
        "    <project>/app/rag/extract.py\n"
        "    <project>/tests/test_extract.py\n"
        f"Searched upward from: {Path(__file__).resolve()}"
    )


ROOT = _project_root()
sys.path.insert(0, str(Path(__file__).resolve().parent))   # so make_fixtures imports

from app.rag.arabic import assess, normalize_display  # noqa: E402
from app.rag.extract import extract, report  # noqa: E402
from make_fixtures import MARKERS         # noqa: E402

FIX = Path(__file__).parent / "fixtures"
pytestmark = pytest.mark.skipif(not FIX.exists(), reason="run make_fixtures.py first")


def all_text(path):
    return "\n".join(s.text for s in extract(path))


@pytest.mark.parametrize("name", ["fixture_ar.docx", "fixture_ar.pdf"])
def test_planted_markers_survive(name):
    """Every known string must come out. A missing one = dropped content."""
    path = FIX / name
    if not path.exists():
        pytest.skip(f"{name} not generated")
    # Compare in normalized, whitespace-free form: the extractor is *expected*
    # to strip diacritics and convert Arabic-Indic digits, and PDF producers
    # routinely lose spaces around numbers.
    def key(s):
        return "".join(normalize_display(s).split())

    text = key(all_text(path))
    skip = set()
    if path.suffix == ".pdf":
        # KNOWN LIMITATION: heavily vocalised Arabic (full harakat) is mangled
        # by some PDF producers at *render* time -- the glyphs never make it
        # into the file, so no extractor can recover them. Relevant for
        # Quranic/classical texts; document it, don't pretend to fix it.
        skip.add("diacritics")
    missing = [k for k, v in MARKERS.items() if k not in skip and key(v) not in text]
    assert not missing, f"lost: {missing}"


def test_docx_table_is_extracted():
    segs = list(extract(FIX / "fixture_ar.docx"))
    tables = [s for s in segs if s.kind == "table"]
    assert tables, "table content was dropped"
    assert "Qdrant" in tables[0].text


def test_headings_are_detected_and_attached():
    segs = list(extract(FIX / "fixture_ar.docx"))
    assert sum(s.kind == "heading" for s in segs) >= 3
    assert any(s.heading for s in segs if s.kind == "body"), "no heading context"


def test_no_lam_alef_damage_survives():
    for name in ["fixture_ar.docx", "fixture_ar.pdf"]:
        if (FIX / name).exists():
            assert assess(all_text(FIX / name)).lam_alef_damage == 0, name


def test_pages_are_numbered_from_one():
    pages = {s.page for s in extract(FIX / "fixture_ar.docx")}
    assert min(pages) == 1


def test_large_file_streams_without_loading():
    """A 8 MB text file must not grow RSS by anything like its size."""
    big = FIX / "fixture_big.txt"
    size_mb = big.stat().st_size / 1024 / 1024

    tracemalloc.start()
    n = chars = 0
    for seg in extract(big):
        n += 1
        chars += len(seg.text)
    peak_mb = tracemalloc.get_traced_memory()[1] / 1024 / 1024
    tracemalloc.stop()

    assert n > 500 and chars > 1_000_000
    # Streaming means peak memory is independent of file size.
    assert peak_mb < size_mb / 4, (
        f"peak {peak_mb:.1f} MB on a {size_mb:.1f} MB file -- not streaming")


def test_report_summarises_without_accumulating():
    r = report(FIX / "fixture_ar.docx")
    assert r["segments"] > 5 and r["chars"] > 500 and r["tables"] >= 1


def test_digit_runs_are_not_reversed():
    """
    Numbers inside RTL text are the highest-severity extraction bug:
    a reversed run still looks like a number, so the model cites 748 as 847.
    """
    if not (FIX / "fixture_ar.pdf").exists():
        pytest.skip("pdf not generated")
    text = all_text(FIX / "fixture_ar.pdf")
    assert "847" in text and "748" not in text
    assert "4820" in text and "0284" not in text
