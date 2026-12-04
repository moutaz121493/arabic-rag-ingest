"""
Chunking and structure tests.

    pytest tests/test_chunk.py -v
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.rag.chunk import (  # noqa: E402
    EstimatingTokenizer, chunk_blocks, doc_id_for, sentences,
)
from app.rag.extract import Segment  # noqa: E402
from app.rag.structure import heading_level, refine  # noqa: E402

TOK = EstimatingTokenizer()

BOOK = """================================================================================
 لا عذر اليوم
================================================================================

المقدمة

جملة أولى في المقدمة تشرح الموضوع بوضوح تام. وجملة ثانية تكملها.

الفصل الأول: ثلاثة أدواء

والمشكلة الحقيقية ليست في ضيق الوقت. بل في ضيق القلوب.

الفصل الثاني: العلاج

العلاج يبدأ بالعلم ثم بالعمل ثم بالمداومة.
"""


def blocks(text=BOOK, paged=False):
    return list(refine([Segment(text=text, page=1, source="t.txt")], paged=paged))


# --------------------------------------------------------------------------
# Sentence splitting
# --------------------------------------------------------------------------

def test_arabic_comma_does_not_end_a_sentence():
    """A common bug: treating ، as terminal shreds text into fragments."""
    assert len(sentences("ذهب إلى السوق، واشترى الخبز، ثم عاد.")) == 1


def test_question_and_exclamation_end_sentences():
    assert len(sentences("ما هذا؟ إنه أمر عجيب! ثم انتهى.")) == 3


def test_decimals_and_citations_do_not_split():
    """[أبو داود: 4985] and 3.14 must survive intact."""
    assert len(sentences("النسبة 3.14 تقريبا")) == 1
    assert len(sentences("قال ذلك [أبو داود: 4985، وحسنه الألباني]")) == 1


def test_terminal_punctuation_is_kept():
    assert sentences("جملة أولى. جملة ثانية.")[0].endswith(".")


# --------------------------------------------------------------------------
# Heading detection
# --------------------------------------------------------------------------

def test_arabic_structural_headings_detected():
    for h in ["الفصل الأول: البداية", "المقدمة", "الباب الثاني", "الخاتمة"]:
        assert heading_level(h) > 0, h


def test_sentences_are_never_headings():
    for s in ["هذه جملة عادية تنتهي بنقطة.", "وهل هذا سؤال طويل نسبيا؟"]:
        assert heading_level(s) == 0, s


def test_long_lines_are_never_headings():
    assert heading_level("كلمة " * 40) == 0


def test_wrapped_body_lines_are_not_headings():
    """
    PDF body text is hard-wrapped. A short non-isolated line is a wrap, not a
    heading -- otherwise every wrapped line becomes a false section break.
    """
    assert heading_level("4) رفع الحدث", isolated=False) == 0
    assert heading_level("4) رفع الحدث", isolated=True) > 0


def test_heading_path_is_built_and_scoped():
    bs = blocks()
    body = [b for b in bs if not b.level and "ضيق القلوب" in b.text]
    assert body, "body block missing"
    assert "الفصل الأول: ثلاثة أدواء" in body[0].path


def test_sibling_headings_replace_not_nest():
    bs = blocks()
    last = [b for b in bs if not b.level][-1]
    assert "الفصل الثاني: العلاج" in last.path
    assert "الفصل الأول: ثلاثة أدواء" not in last.path


# --------------------------------------------------------------------------
# Citation labels
# --------------------------------------------------------------------------

def test_text_files_never_claim_page_numbers():
    """A .txt has no pages. Citing 'صفحة 3' would be a fabrication."""
    for b in blocks(paged=False):
        assert "صفحة" not in b.label


def test_paged_formats_may_cite_pages():
    b = refine([Segment(text="نص عادي هنا بلا عنوان", page=7, source="a.pdf")],
               paged=True)
    assert "7" in list(b)[0].label


def test_label_prefers_heading_over_position():
    body = [b for b in blocks() if not b.level and "ضيق القلوب" in b.text][0]
    assert "الفصل الأول" in body.label


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------

def chunks(**kw):
    kw.setdefault("tokenizer", TOK)
    return list(chunk_blocks(blocks(), "doc1", **kw))


def test_children_link_to_their_parent():
    for p in chunks():
        for c in p.children:
            assert c.parent_id == p.id


def test_children_are_smaller_than_parents():
    text = "هذه جملة كاملة ومفيدة عن الموضوع المطروح هنا اليوم. " * 40
    bs = list(refine([Segment(text=text, page=1, source="t.txt")], paged=False))
    ps = list(chunk_blocks(bs, "d", tokenizer=TOK, parent_tokens=600,
                           child_tokens=80))
    assert any(len(p.children) > 1 for p in ps), "children never split"
    for p in ps:
        for c in p.children:
            assert c.tokens <= p.tokens


def test_chunks_never_cross_a_heading():
    """A chunk spanning two sections is answerable from neither."""
    for p in chunks(parent_tokens=10_000):
        assert "الفصل الثاني" not in p.text or "الفصل الأول" not in p.text


def test_parent_carries_its_section_path():
    ps = chunks()
    assert any(p.path for p in ps)
    for p in ps:
        for c in p.children:
            assert c.path == p.path


def test_budget_is_respected_for_multi_sentence_text():
    text = "هذه جملة كاملة ومفيدة عن الموضوع المطروح هنا. " * 60
    bs = list(refine([Segment(text=text, page=1, source="t.txt")], paged=False))
    for p in chunk_blocks(bs, "d", tokenizer=TOK, parent_tokens=300,
                          child_tokens=80):
        assert p.tokens <= 300 * 1.4
        for c in p.children:
            assert c.tokens <= 80 * 1.6


def test_tiny_trailing_child_is_merged_not_indexed():
    text = "جملة طويلة نسبيا عن الموضوع المطروح هنا اليوم. " * 12 + "نعم."
    bs = list(refine([Segment(text=text, page=1, source="t.txt")], paged=False))
    for p in chunk_blocks(bs, "d", tokenizer=TOK, child_tokens=60,
                          min_child_tokens=25):
        for c in p.children:
            assert c.tokens >= 25 or len(p.children) == 1


def test_payload_carries_everything_needed_for_citation():
    c = chunks()[0].children[0]
    pl = c.payload()
    for key in ("parent_id", "doc_id", "source", "page", "label", "text"):
        assert key in pl


def test_doc_id_is_stable_and_short():
    assert doc_id_for("a/b.pdf") == doc_id_for("a/b.pdf")
    assert doc_id_for("a.pdf") != doc_id_for("b.pdf")
    assert len(doc_id_for("a.pdf")) == 16


def test_estimator_charges_arabic_more_than_latin():
    """Arabic subword-splits harder; a word-count budget silently truncates."""
    assert TOK.count("الاستجابة") > TOK.count("response")


# --------------------------------------------------------------------------
# Robustness to heading over-detection
# --------------------------------------------------------------------------

def test_weak_cues_need_isolation_on_both_sides():
    """
    A blank line on ONE side is normal for the first/last line of a paragraph.
    Accepting that promoted body lines into headings en masse -- 133 sections
    across 135 parents on a real book, median parent 77 tokens against a 1200
    budget.
    """
    from app.rag.structure import heading_rule
    assert heading_rule("1) الإسلام", isolated=False)[0] == 0
    assert heading_rule("1) الإسلام", isolated=True)[0] > 0


def test_colon_lines_are_never_headings():
    """Arabic prose opens sentences with a colon constantly."""
    from app.rag.structure import heading_rule
    for line in ["ويقول:", "تخيل هذا المشهد:", "ومن هنا يبدأ التساؤل المؤلم:"]:
        assert heading_rule(line)[0] == 0, line


def test_quotations_and_citations_are_never_headings():
    """A religious text is saturated with these; each false one corrupts the
    citation path of everything beneath it."""
    from app.rag.structure import heading_rule
    for line in ["«يا بلال، قم فأرحنا بالصلاة»", "[البخاري: 4837، ومسلم: 2820]",
                 "[النساء: 103]", "«أفلا أحب أن أكون عبدا شكورا؟ »",
                 "[أبو داود: 4985، وحسنه الألباني]"]:
        assert heading_rule(line)[0] == 0, line


def test_real_chapter_headings_are_found():
    from app.rag.structure import heading_rule
    for line in ["مقدمة: الملاذ المفقود", "الفصل الأول: ما هي الصلاة؟",
                 "المبحث الأول: البوابات التسع", "ملحق التخريج — أحاديث المقدمة"]:
        assert heading_rule(line)[0] == 1, line


def test_notes_do_not_outrank_chapters():
    """تنبيه must not split a chapter the way الفصل does."""
    from app.rag.structure import heading_rule
    assert heading_rule("تنبيه لا بد منه:")[0] == 2


def test_subheadings_relabel_but_do_not_split():
    """A subsection belongs to its section; only chapters close a parent."""
    text = ("الفصل الأول: البداية\n\n" + "جملة مفيدة عن الموضوع هنا. " * 20
            + "\n\nنقطة أولى:\n\n" + "شرح النقطة الأولى بتفصيل كاف. " * 20)
    bs = list(refine([Segment(text=text, page=1, source="t.txt")], paged=False))
    ps = list(chunk_blocks(bs, "d", tokenizer=TOK, parent_tokens=5000,
                           flush_level=1))
    assert len(ps) == 1, f"subheading split the section into {len(ps)} parents"


def test_tiny_sections_do_not_become_their_own_parents():
    text = ("عنوان أول\n\nسطر.\n\nعنوان ثان\n\nسطر آخر.\n\nالفصل الأول: مهم\n\n"
            + "جملة مفيدة وطويلة عن الموضوع المطروح هنا اليوم. " * 30)
    bs = list(refine([Segment(text=text, page=1, source="t.txt")], paged=False))
    ps = list(chunk_blocks(bs, "d", tokenizer=TOK, min_parent_tokens=120))
    assert all(p.tokens >= 100 for p in ps[:-1]), [p.tokens for p in ps]


def test_headings_are_attributed_to_a_rule():
    """Every detection must be explainable, or you cannot debug over-firing."""
    for b in blocks():
        if b.level:
            assert b.meta.get("rule"), b.text