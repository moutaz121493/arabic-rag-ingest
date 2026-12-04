"""
Unit tests for arabic.py.

Run:  pytest backend/tests/test_arabic.py -v

Every test here is a real failure mode observed in Arabic PDFs. If one
breaks after you change normalization, retrieval quality is about to drop
and you will find out here instead of three weeks later in your results.
"""

import sys
from pathlib import Path


def _project_root() -> Path:
    """
    Find the directory containing app/rag/ by walking upward.
    Works no matter how deep the tests live, on any OS.
    """
    for parent in Path(__file__).resolve().parents:
        if (parent / "app" / "rag" / "arabic.py").exists():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            return parent
    raise SystemExit(
        "Cannot find app/rag/arabic.py. Expected layout:\n"
        "    <project>/app/rag/arabic.py\n"
        "    <project>/app/rag/extract.py\n"
        "    <project>/tests/test_arabic.py\n"
        "    <project>/tools/inspect_doc.py\n"
        f"Searched upward from: {Path(__file__).resolve()}"
    )


ROOT = _project_root()
sys.path.insert(0, str(Path(__file__).resolve().parent))   # so make_fixtures imports

from app.rag.arabic import (  # noqa: E402
    assess, detect_mirrored, light_stem, normalize_display, normalize_index,
)


# --------------------------------------------------------------------------
# Presentation forms: the #1 silent killer
# --------------------------------------------------------------------------

def test_presentation_forms_are_folded():
    # "مكتب" written with shaped glyphs, exactly as some PDFs store it:
    # meem-initial, kaf-medial, teh-medial, beh-final
    shaped = "\ufee3\ufedc\ufe98\ufe90"
    out = normalize_display(shaped)
    assert out == "مكتب", out
    assert assess(out).presentation_forms == 0


def test_lam_alef_ligature_expands():
    # ﻻ (U+FEFB) is ONE codepoint but TWO letters. Unexpanded, "لا" never matches.
    out = normalize_display("ا\ufefbسلام")
    assert "لا" in out
    assert assess(out).presentation_forms == 0


# --------------------------------------------------------------------------
# Diacritics, tatweel, invisibles
# --------------------------------------------------------------------------

def test_diacritics_removed():
    assert normalize_display("كَتَبَ الطَّالِبُ") == "كتب الطالب"


def test_tatweel_removed():
    assert normalize_display("الســـلام") == "السلام"


def test_invisibles_removed():
    dirty = "من\u200bهنا\u202bإلى\u200fهناك"
    out = normalize_display(dirty)
    assert assess(out).invisibles == 0
    assert "\u200b" not in out


def test_arabic_indic_digits_converted():
    assert normalize_display("صفحة ٢٤ من ١٠٠") == "صفحة 24 من 100"


# --------------------------------------------------------------------------
# Mirrored text
# --------------------------------------------------------------------------

def test_detects_mirrored_text():
    good = ("من هذا الكتاب نتعلم أن اللغة العربية في هذا العصر على " * 4)
    assert detect_mirrored(good) is False

    mirrored = "\n".join(line[::-1] for line in good.split("\n"))
    assert detect_mirrored(mirrored) is True


def test_mirrored_text_is_repaired():
    good = ("من هذا الكتاب نتعلم أن اللغة العربية في هذا العصر على " * 4).strip()
    mirrored = good[::-1]
    repaired = normalize_display(mirrored)
    assert not assess(repaired).mirrored
    assert "من" in repaired.split()


def test_correct_text_is_never_flipped():
    """Guard against the fixer damaging healthy text."""
    good = ("في هذا التقرير نستعرض النتائج التي تم الحصول عليها من " * 5)
    assert normalize_display(good).startswith("في هذا التقرير")


# --------------------------------------------------------------------------
# Index track: stemming + folding
# --------------------------------------------------------------------------

def test_stem_matches_morphological_variants():
    """The whole point of BM25 normalization: query word == document word."""
    q = normalize_index("ما هو التقييم؟")
    d = normalize_index("وتقييمها كان إيجابياً في تقييمات سابقة")
    assert set(q) & set(d), (q, d)


def test_stemmer_never_destroys_short_words():
    for w in ["من", "في", "على", "بعد", "علم", "كتب"]:
        assert len(light_stem(w)) >= min(len(w), 3)


def test_alef_variants_fold_together():
    assert normalize_index("إدارة") == normalize_index("ادارة") == normalize_index("أدارة")


def test_index_track_does_not_leak_into_display():
    """ة must survive display normalization; only the index track folds it."""
    assert "ة" in normalize_display("الجامعة السورية")
    assert "ة" not in "".join(normalize_index("الجامعة السورية"))


def test_mixed_arabic_english_tokenizes():
    toks = normalize_index("نظام RAG يعتمد على Qdrant 2026")
    assert "rag" in toks and "qdrant" in toks and "2026" in toks


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------

def test_clean_text_reports_no_problems():
    q = assess(normalize_display("من هذا الكتاب نتعلم أن اللغة العربية جميلة ومفيدة"))
    assert q.ok(), q.problems()


def test_empty_page_flagged_for_ocr():
    assert "EMPTY" in assess("").problems()[0]


def test_fragmented_text_is_flagged():
    """Letters extracted individually -- classic broken-font symptom."""
    q = assess("م ن ه ذ ا ا ل ك ت ا ب ن ت ع ل م")
    assert any("FRAGMENTED" in p for p in q.problems()), q.problems()


def test_broken_encoding_flagged():
    """Arabic-looking but no real words -- mojibake from a bad font map."""
    q = assess("ﻡﻥﻩﺫﺍ ﺏﺕﺙﺝ ﺡﺥﺩﺫ ﺭﺯﺱﺵ ﺹﺽﻁﻅ ﻉﻍﻑﻕ ﻙﻝﻡﻥ")
    assert q.problems()


if __name__ == "__main__":
    import subprocess
    sys.exit(subprocess.call(["pytest", __file__, "-v", "--tb=short"]))


# --------------------------------------------------------------------------
# Lam-alef reversal (observed in LibreOffice-produced PDFs)
# --------------------------------------------------------------------------

def test_lam_alef_reversal_repaired():
    from app.rag.arabic import repair_lam_alef
    assert repair_lam_alef("األول") == "الأول"
    assert repair_lam_alef("االستجابة") == "الاستجابة"
    assert repair_lam_alef("األخيرة") == "الأخيرة"


def test_lam_alef_repair_leaves_healthy_text_alone():
    from app.rag.arabic import repair_lam_alef
    for w in ["الكتاب", "سأل", "مسألة", "إلى", "ألف", "الأول", "لا", "إلا"]:
        assert repair_lam_alef(w) == w, w


def test_lam_alef_damage_is_reported():
    from app.rag.arabic import assess
    assert assess("األول واالستجابة").lam_alef_damage == 2
    assert any("LAM_ALEF" in p for p in assess("األول واالستجابة").problems())


def test_normalize_display_repairs_lam_alef_end_to_end():
    out = normalize_display("الفصل األول: نتائج االستجابة")
    assert "الأول" in out and "الاستجابة" in out
    assert assess(out).lam_alef_damage == 0


def test_tables_are_not_flagged_as_broken_encoding():
    """Column values legitimately lack function words -- must not be a defect."""
    table = "الطبقة\nالتقنية\nالدور\nالواجهة\nReact\nالمحادثة\nالخلفية\nFastAPI\nالبرمجة"
    assert not any("NO_PROBES" in p for p in assess(table).problems())


def test_prose_with_broken_encoding_is_still_flagged():
    """The gate must not become a blanket exemption."""
    broken = " ".join(["ﻡﻥﻩﺫﺍ ﺏﺕﺙﺝ ﺡﺥﺩﺫ ﺭﺯﺱﺵ ﺹﺽﻁﻅ ﻉﻍﻑﻕ ﻙﻝﻡﻥ ﻩﻭﻱﺀ"] * 3)
    assert assess(broken).problems()


# --------------------------------------------------------------------------
# Islamic / classical text ligatures (NFKC cannot fold these)
# --------------------------------------------------------------------------

def test_honorific_ligatures_expand_to_full_phrases():
    """One glyph ﷺ IS four words. Unexpanded, the phrase is unsearchable."""
    out = normalize_display("قال النبي \ufdfa في الحديث")
    assert "صلى الله عليه وسلم" in out
    assert assess(out).presentation_forms == 0


def test_bismillah_and_companion_ligatures_expand():
    out = normalize_display("\ufdfd ثم روى ابن عمر \ufd41 عن أبيه")
    assert "بسم الله الرحمن الرحيم" in out
    assert "رضي الله عنه" in out


def test_ornate_parentheses_become_plain():
    out = normalize_display("قال تعالى \ufd3eإن الله جميل\ufd3f في الآية")
    assert "(إن الله جميل)" in out


def test_quranic_annotation_symbols_are_dropped():
    out = normalize_display("النص \ufbb2\ufbb6\ufbbf العربي هنا")
    assert assess(out).presentation_forms == 0
    assert "النص" in out and "العربي" in out


def test_no_presentation_form_survives_normalization():
    """Every codepoint in both presentation blocks must fold or vanish."""
    import unicodedata
    blob = "".join(
        chr(c) for c in list(range(0xFB50, 0xFE00)) + list(range(0xFE70, 0xFF00))
        if unicodedata.category(chr(c)) != "Cn"
    )
    assert assess(normalize_display(blob)).presentation_forms == 0


def test_paragraph_breaks_survive_punctuation():
    """
    Regression: spacing normalization must not eat the newline after a
    sentence-final full stop. It collapses the document into one paragraph
    and every heading boundary downstream disappears.
    """
    src = "انتهت الفقرة الأولى.\n\nالفصل الأول: العنوان\n\nونص الفقرة التالية."
    out = normalize_display(src)
    assert out.count("\n\n") == 2, repr(out)
    assert "الفصل الأول: العنوان" in out.split("\n")


def test_no_trailing_space_before_newline():
    assert " \n" not in normalize_display("جملة أولى .\nجملة ثانية")
