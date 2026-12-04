"""
Document structure: paragraphs, headings, and honest citation labels.

extract.py yields raw blocks. PDF and DOCX already mark headings, because the
file format records font size and paragraph style. Plain text records nothing,
so a .txt file arrives as anonymous 40-line blocks -- which is why citing
"page 12" of a text file is a lie: there is no page 12.

This module fixes that. It splits blocks into paragraphs, detects headings from
typographic convention, and builds a heading path for every paragraph. A
citation then reads "الفصل الأول › التسويف" instead of "page 12", which is both
true and more useful to the reader.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Iterable, Iterator

from .arabic import ARABIC_LETTERS
from .extract import Segment

# --------------------------------------------------------------------------
# Heading cues
# --------------------------------------------------------------------------

# Arabic structural words that open a heading. Split by weight: a chapter
# closes a section, a note does not. Treating "تنبيه" like "الفصل" would break
# a chapter in half every time the author adds a caution box.
_CHAPTER_WORDS = (
    "الفصل", "الباب", "المبحث", "المطلب", "القسم", "المقدمة", "مقدمة",
    "التمهيد", "تمهيد", "الخاتمة", "خاتمة", "الملحق", "ملحق", "الفهرس",
    "المراجع", "المصادر",
)
_NOTE_WORDS = ("تنبيه", "فائدة", "ملاحظة", "تذكير", "خلاصة", "الخلاصة",
               "مدخل", "توطئة")

_AR_CHAPTER = re.compile(r"^\s*(?:" + "|".join(_CHAPTER_WORDS) + r")\b")
_AR_NOTE = re.compile(r"^\s*(?:" + "|".join(_NOTE_WORDS) + r")\b")

# "1." / "١." / "2.3" / "الفصل ٢:" style numbering
_NUMBERED = re.compile(r"^\s*(?:[\d٠-٩]+[.)\-–:]\s*){1,3}\S")

# Markdown-ish and typographic rules: ===== ----- ***** ______
_RULE = re.compile(r"^\s*[=\-*_~#]{3,}\s*$")

# A bracketed line, e.g.  [ المقدمة + الفصل الأول ]
#
# Guillemets («») are EXCLUDED: in Arabic they are quotation marks, not
# heading brackets. Including them turned every hadith quotation in a
# religious text into a section heading. Square and round brackets are kept,
# but a bracketed line only counts as a heading when it names a structural
# unit -- otherwise "[البخاري: 528]" and "[النساء: 103]" become headings too.
_BRACKETED = re.compile(r"^\s*[\[\(]\s*\S.*\S\s*[\]\)]\s*$")

# Quotation marks and citation digits: strong evidence a line is CONTENT.
_QUOTED = re.compile(r"[«»\u201c\u201d\"]")
_HAS_DIGITS = re.compile(r"\d")

_MD_HEADING = re.compile(r"^\s*#{1,6}\s+\S")

# Sentence-final punctuation. A heading almost never ends with one.
_ENDS_SENTENCE = re.compile(r"[.؟!…]\s*$")

MAX_HEADING_CHARS = 120
MAX_HEADING_WORDS = 14

# A ==== title banner only makes sense in the opening lines of a document.
BANNER_MAX_LINE = 12


@dataclass
class Block(Segment):
    """A Segment plus its position in the heading hierarchy."""
    level: int = 0                       # 0 = body, 1..n = heading depth
    path: tuple[str, ...] = field(default_factory=tuple)

    @property
    def label(self) -> str:
        """
        Human-readable citation locator. Prefers structure over position,
        and never invents a page number the source does not have.
        """
        if self.path:
            crumb = " › ".join(self.path[-2:])
            if self.meta.get("paged"):
                return f"{crumb} (ص {self.page})"
            return crumb
        if self.meta.get("paged"):
            return f"صفحة {self.page}"
        return f"مقطع {self.page}"


# --------------------------------------------------------------------------
# Heading detection
# --------------------------------------------------------------------------

def heading_rule(line: str, isolated: bool = True) -> tuple[int, str]:
    """
    0 if the line is body text, otherwise a heading depth of 1-3.

    Judged on typography, not content -- length, punctuation, numbering,
    bracketing -- so it works for Arabic and English alike.

    `isolated` means the line stands alone (blank line or heading on at least
    one side). Weak cues only count for isolated lines: PDF body text is
    hard-wrapped, so a short line in the middle of a paragraph is a wrap, not
    a heading. Ignoring that turns every wrapped line into a false heading.
    """
    s = line.strip()
    if not s or _RULE.match(s):
        return 0, ""

    words = s.split()
    if len(s) > MAX_HEADING_CHARS or len(words) > MAX_HEADING_WORDS:
        return 0, ""

    if _MD_HEADING.match(s):
        hashes = len(s) - len(s.lstrip("#"))
        return min(3, hashes), "markdown"

    quoted = bool(_QUOTED.search(s))

    # Strong cue: an Arabic structural word opening the line. Reliable even
    # mid-paragraph -- unless the line is a quotation, in which case the word
    # is being quoted, not used as a heading.
    #
    # Only a trailing FULL STOP disqualifies it. Chapter titles routinely end
    # in ؟ or ! ("الفصل الأول: ما هي الصلاة؟"), so the generic sentence guard
    # would throw away real chapter headings.
    if not quoted and not s.rstrip().endswith("."):
        if _AR_CHAPTER.match(s):
            return 1, "chapter"
        if _AR_NOTE.match(s):
            return 2, "note"

    # Weak cues need isolation on BOTH sides. A blank line on one side only is
    # normal for the first or last line of an ordinary paragraph, so accepting
    # that promotes huge numbers of body lines into headings -- which shreds
    # parents into fragments and makes every citation point somewhere different.
    if not isolated:
        return 0, ""

    # A quoted line is content: a hadith, a verse, a saying. Never a heading.
    if quoted:
        return 0, ""

    # Bracketed lines are usually citations ("[مسلم: 82]"), so require a
    # structural word and no digits.
    if _BRACKETED.match(s) and not _HAS_DIGITS.search(s):
        inner = s.strip("[]() \t")
        if _AR_CHAPTER.match(inner):
            return 2, "bracketed"

    if _ENDS_SENTENCE.search(s):
        return 0, ""

    # Numbered items are list entries far more often than sections, so they
    # get depth 3: they re-label the citation path without splitting a chapter.
    if _NUMBERED.match(s) and len(words) <= 8:
        return 3, "numbered"

    # NO colon rule. A trailing colon looks like a heading cue, but Arabic
    # prose opens sentences with it constantly -- "ويقول:", "تخيل هذا المشهد:",
    # "ومن هنا يبدأ التساؤل المؤلم:". On a real book it produced far more
    # false headings than true ones, and each false heading corrupts the
    # citation path of everything beneath it. Structural words carry this job.
    return 0, ""


def heading_level(line: str, isolated: bool = True) -> int:
    return heading_rule(line, isolated)[0]


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------

PAGED = {".pdf", ".docx"}


def refine(segments: Iterable[Segment], paged: bool = True) -> Iterator[Block]:
    """
    Turn raw Segments into paragraph-level Blocks carrying a heading path.

    Works line by line, because a heading is a line -- splitting on blank
    lines first would bury single-line headings inside multi-line paragraphs.
    Consecutive body lines are rejoined into paragraphs, which also repairs
    the hard wrapping that PDF extraction leaves behind.

    Streaming: holds one paragraph and the heading stack, never the document.
    """
    stack: list[tuple[int, str]] = []
    buf: list[str] = []
    seen_lines = 0
    ctx: Segment | None = None
    banner = False
    banner_allowed = True
    seen_lines = 0

    def emit_body() -> Iterator[Block]:
        nonlocal buf
        if buf and ctx is not None:
            yield Block(**_fields(ctx, paged, text=" ".join(buf)),
                        level=0, path=tuple(t for _, t in stack))
        buf = []

    for seg in segments:
        if not seg.text.strip():
            continue

        # Tables stay whole -- splitting one by line destroys the rows.
        if seg.kind == "table":
            yield from emit_body()
            ctx = seg
            yield Block(**_fields(seg, paged), level=0,
                        path=tuple(t for _, t in stack))
            continue

        lines = seg.text.split("\n")
        for i, raw in enumerate(lines):
            line = raw.strip()

            if _RULE.match(line):
                yield from emit_body()
                # A rule always closes an open banner. It only OPENS one near
                # the top of the document, where ==== fences a title block.
                # Deeper in, rules are ordinary section separators -- treating
                # them as banner toggles would promote every short line after
                # an odd-numbered rule into a heading.
                if banner:
                    banner, banner_allowed = False, False   # one banner only
                elif banner_allowed and seen_lines <= BANNER_MAX_LINE:
                    banner = True
                ctx = seg
                continue

            if not line:
                yield from emit_body()
                continue

            seen_lines += 1
            if banner and seen_lines > BANNER_MAX_LINE:
                banner, banner_allowed = False, False

            prev_blank = i == 0 or not lines[i - 1].strip()
            next_blank = i + 1 >= len(lines) or not lines[i + 1].strip()
            isolated = prev_blank and next_blank

            rule = ""
            if seg.kind == "heading":
                level, rule = 1, "format"
            elif banner and len(line) <= MAX_HEADING_CHARS:
                # Fenced between two rules: a title block, however phrased.
                level, rule = 1, "banner"
            else:
                level, rule = heading_rule(line, isolated=isolated)

            if level:
                yield from emit_body()
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, line))
                ctx = seg
                blk = Block(**_fields(seg, paged, text=line, kind="heading"),
                            level=level, path=tuple(t for _, t in stack))
                blk.meta["rule"] = rule
                yield blk
            else:
                ctx = seg
                buf.append(line)

        yield from emit_body()

    yield from emit_body()


def _fields(seg: Segment, paged: bool, text: str | None = None,
            kind: str | None = None) -> dict:
    meta = dict(seg.meta)
    meta["paged"] = paged
    return {"text": text if text is not None else seg.text, "page": seg.page,
            "source": seg.source, "kind": kind or seg.kind,
            "heading": seg.heading, "meta": meta}