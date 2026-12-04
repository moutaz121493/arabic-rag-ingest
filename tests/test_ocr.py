"""
OCR tests.

Engine-dependent tests skip when Tesseract or the Arabic language data is
missing, so the suite still runs on a machine without OCR installed.
"""

import sys
from pathlib import Path

import pytest


def _project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "app" / "rag" / "arabic.py").exists():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            return parent
    raise SystemExit("Cannot find app/rag/arabic.py")


ROOT = _project_root()

from app.rag.ocr import (  # noqa: E402
    ENGINES, LOW_CONFIDENCE, OcrResult, available_languages, binarize,
    error_rates, estimate_skew, find_tesseract, get_engine, looks_scanned,
    preprocess, render_page,
)

FIX = ROOT / "tests" / "fixtures"
HAS_TESS = find_tesseract() is not None
HAS_ARA = HAS_TESS and "ara" in available_languages()
needs_ocr = pytest.mark.skipif(not HAS_ARA, reason="tesseract + ara not installed")


# --------------------------------------------------------------------------
# Error rates -- pure, no engine needed
# --------------------------------------------------------------------------

def test_identical_text_scores_zero_error():
    t = "الصلاة عماد الدين وهي الركن الثاني من أركان الإسلام"
    m = error_rates(t, t)
    assert m["cer"] == 0.0 and m["wer"] == 0.0


def test_error_rate_grows_with_corruption():
    ref = "الصلاة عماد الدين وهي الركن الثاني من أركان الإسلام"
    near = "الصلاه عماد الدين وهي الركن الثاني من اركان الاسلام"
    far = "شيء مختلف تماما لا علاقة له بالنص الأصلي إطلاقا هنا"
    assert 0 < error_rates(near, ref)["cer"] < error_rates(far, ref)["cer"]


def test_error_rate_ignores_diacritics_the_pipeline_strips():
    """
    Penalising the engine for harakat that normalization removes anyway
    would measure the wrong thing.
    """
    assert error_rates("كَتَبَ الطَّالِبُ بَحْثَهُ",
                       "كتب الطالب بحثه")["cer"] == 0.0


def test_error_rate_ignores_whitespace_shape():
    assert error_rates("الصلاة    عماد\n\nالدين",
                       "الصلاة عماد الدين")["cer"] == 0.0


def test_empty_reference_is_total_error_not_a_crash():
    assert error_rates("أي نص", "")["cer"] == 1.0


def test_word_merging_is_penalised():
    """The dominant Tesseract-Arabic failure: dropped interword spaces."""
    m = error_rates("إعادة بناءالنظام كاملا", "إعادة بناء النظام كاملا")
    assert m["cer"] > 0 and m["wer"] > 0


# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------

def _canvas(w=300, h=120, bg=255):
    from PIL import Image
    return Image.new("L", (w, h), bg)


def test_clean_render_is_not_treated_as_a_scan():
    """Binarizing a clean render erodes Arabic dots. It must not fire."""
    from PIL import ImageDraw
    img = _canvas()
    ImageDraw.Draw(img).rectangle([20, 40, 280, 60], fill=0)
    assert looks_scanned(img) is False


def test_noisy_page_is_treated_as_a_scan():
    import random
    img = _canvas()
    px = img.load()
    random.seed(0)
    for x in range(img.width):
        for y in range(img.height):
            px[x, y] = random.randint(70, 190)
    assert looks_scanned(img) is True


def test_binarize_returns_two_tone_image():
    import random
    img = _canvas()
    px = img.load()
    random.seed(1)
    for x in range(img.width):
        for y in range(img.height):
            px[x, y] = random.randint(60, 200)
    out = binarize(img)
    assert set(out.getdata()) <= {0, 255}


def test_straight_page_reports_no_skew():
    from PIL import ImageDraw
    img = _canvas(400, 200)
    d = ImageDraw.Draw(img)
    for y in (40, 80, 120, 160):
        d.rectangle([30, y, 370, y + 8], fill=0)
    assert abs(estimate_skew(img)) < 1.0


def test_preprocess_always_returns_grayscale():
    from PIL import Image
    out = preprocess(Image.new("RGB", (200, 100), (255, 255, 255)))
    assert out.mode == "L"


# --------------------------------------------------------------------------
# Engine registry
# --------------------------------------------------------------------------

def test_unknown_engine_names_the_available_ones():
    with pytest.raises(ValueError, match="tesseract"):
        get_engine("does-not-exist")


def test_registry_is_the_extension_point():
    """New engines are added here; nothing else in the pipeline changes."""
    assert "tesseract" in ENGINES
    assert hasattr(ENGINES["tesseract"], "read")


def test_weak_result_is_flagged():
    assert OcrResult(text="x", confidence=LOW_CONFIDENCE - 1, words=50).weak
    assert OcrResult(text="x", confidence=95, words=2).weak
    assert not OcrResult(text="x", confidence=95, words=50).weak


# --------------------------------------------------------------------------
# End to end
# --------------------------------------------------------------------------

@needs_ocr
def test_missing_language_fails_loudly():
    with pytest.raises(RuntimeError, match="language"):
        get_engine("tesseract", lang="klingon")


@needs_ocr
@pytest.mark.skipif(not (FIX / "fixture_ar.pdf").exists(),
                    reason="run make_fixtures.py first")
def test_ocr_reads_real_arabic_from_a_rendered_page():
    import pymupdf

    from app.rag.arabic import assess, normalize_display
    from app.rag.ocr import read_page

    doc = pymupdf.open(FIX / "fixture_ar.pdf")
    r = read_page(doc.load_page(0), engine=get_engine("tesseract", lang="ara"),
                  dpi=300)
    text = normalize_display(r.text)
    q = assess(text)

    assert q.probe_hits >= 5, "no common Arabic words recognised"
    assert q.presentation_forms == 0, "OCR output not normalized"
    assert r.confidence > 50


@needs_ocr
@pytest.mark.skipif(not (FIX / "fixture_ar.pdf").exists(),
                    reason="run make_fixtures.py first")
def test_force_ocr_bypasses_the_text_layer():
    from app.rag.extract import extract
    segs = [s for s in extract(FIX / "fixture_ar.pdf", force_ocr=True)]
    assert segs and all(s.kind == "ocr" for s in segs)
    assert all("ocr_confidence" in s.meta for s in segs)
