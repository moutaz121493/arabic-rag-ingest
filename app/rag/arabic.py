"""
Arabic text normalization and quality diagnostics.

Two normalization tracks:
  normalize_display() -> text kept readable, for the LLM and the UI
  normalize_index()   -> aggressively folded + stemmed, for BM25 only

Plus diagnostics that answer "did extraction actually work?" objectively
instead of by eyeballing the output.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, asdict

# --------------------------------------------------------------------------
# Unicode ranges
# --------------------------------------------------------------------------

ARABIC_LETTERS = re.compile(r"[\u0621-\u064A\u0671-\u06D3]")

# Shaped/ligature forms. Their presence means the PDF stored *glyphs*, not
# characters. They must be folded to base letters or search will never match.
PRESENTATION_FORMS = re.compile(r"[\uFB50-\uFDFF\uFE70-\uFEFF]")

TATWEEL = "\u0640"          # ـ  decorative letter-stretching, carries no meaning
DIACRITICS = re.compile(r"[\u064B-\u0652\u0670\u0653-\u0655\u06D6-\u06ED]")

# Zero-width and directional marks. PDF extractors sprinkle these everywhere
# and they silently break exact matching.
INVISIBLES = re.compile(r"[\u200B-\u200F\u202A-\u202E\u2066-\u2069\uFEFF\u00AD]")

ARABIC_INDIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

# Arabic punctuation -> spacing normalization (keep the marks, fix the spacing).
# CRITICAL: match only spaces and tabs, never \s -- \s includes newlines, so a
# greedy version silently swallows the paragraph break after any sentence that
# ends in punctuation, which is nearly all of them. That collapses a whole
# document into one paragraph and destroys every heading boundary downstream.
PUNCT_SPACING = re.compile(r"[ \t]*([،؛؟!:.])[ \t]*")


# --------------------------------------------------------------------------
# Residual presentation forms that NFKC cannot fold
# --------------------------------------------------------------------------
# 41 codepoints in the presentation blocks have NO Unicode decomposition, so
# NFKC leaves them intact. They are common in Islamic and classical Arabic
# texts -- honorific ligatures, Quranic annotation marks, ornate parentheses.
#
# This matters for retrieval, not just tidiness: a single glyph ﷺ is
# semantically the phrase "صلى الله عليه وسلم". Left unexpanded, a question
# about that phrase can never match the passage containing it, and the
# tokenizer sees one unknown character where the author wrote four words.

LIGATURE_EXPANSIONS = {
    "\ufdfd": "بسم الله الرحمن الرحيم",
    "\ufdfa": "صلى الله عليه وسلم",
    "\ufdfb": "جل جلاله",
    "\ufdfe": "سبحانه وتعالى",
    "\ufdff": "عز وجل",
    "\ufdcf": "سلامه علينا",
    "\ufd40": "رحمه الله",
    "\ufd41": "رضي الله عنه",
    "\ufd42": "رضي الله عنها",
    "\ufd43": "رضي الله عنهم",
    "\ufd44": "رضي الله عنهما",
    "\ufd45": "رضي الله عنهن",
    "\ufd46": "صلى الله عليه وآله",
    "\ufd47": "عليه السلام",
    "\ufd48": "عليهم السلام",
    "\ufd49": "عليهما السلام",
    "\ufd4a": "عليه الصلاة والسلام",
    "\ufd4b": "قدس سره",
    "\ufd4c": "صلى الله عليه وآله وسلم",
    "\ufd4d": "عليها السلام",
    "\ufd4e": "تبارك وتعالى",
    "\ufd4f": "رحمهم الله",
    # Ornate parentheses enclose Quranic quotations -- keep the boundary,
    # drop the ornament, so the quotation stays visibly delimited.
    "\ufd3e": "(",
    "\ufd3f": ")",
}

# Editorial marks with no textual content: Quranic dot/tah/wasla symbols and
# the stray tail fragment. Deleting them is correct -- keeping them injects
# noise tokens into every chunk.
_DROP_SYMBOLS = {chr(c) for c in range(0xFBB2, 0xFBC3)} | {"\ufe73"}

_RESIDUAL = re.compile(
    "[" + "".join(LIGATURE_EXPANSIONS) + "".join(sorted(_DROP_SYMBOLS)) + "]"
)


def expand_ligatures(text: str) -> str:
    """Fold the presentation forms NFKC leaves behind."""
    return _RESIDUAL.sub(
        lambda m: LIGATURE_EXPANSIONS.get(m.group(), ""), text
    )


# --------------------------------------------------------------------------
# Mirrored-text detection
# --------------------------------------------------------------------------
# Some PDF producers write Arabic already visually reordered. Extractors then
# hand you character-reversed words: "نم" instead of "من".
#
# Detection: count how many high-frequency function words appear in correct
# vs reversed orientation. These words are short, extremely common, and their
# reversals are not themselves common Arabic words -- so the signal is clean.

_PROBE_WORDS = [
    "من", "في", "على", "التي", "الذي", "هذا", "هذه", "أن", "إلى",
    "عن", "مع", "كان", "بين", "بعد", "قبل", "ذلك", "كما", "لكن",
]
_FORWARD = {w for w in _PROBE_WORDS}
_REVERSED = {w[::-1] for w in _PROBE_WORDS} - _FORWARD


def detect_mirrored(text: str) -> bool:
    """True if the text looks character-reversed (visual order, not logical)."""
    words = re.findall(r"[\u0621-\u064A]+", text)
    if len(words) < 20:
        return False
    fwd = sum(1 for w in words if w in _FORWARD)
    rev = sum(1 for w in words if w in _REVERSED)
    # Require a clear margin so we never "fix" text that was already correct.
    return rev > fwd * 2 and rev >= 3


def unmirror(text: str) -> str:
    """Reverse each line's characters, restoring logical order."""
    out = []
    for line in text.split("\n"):
        if ARABIC_LETTERS.search(line):
            out.append(line[::-1])
        else:
            out.append(line)
    return "\n".join(out)


# --------------------------------------------------------------------------
# Lam-alef reversal
# --------------------------------------------------------------------------
# The lam-alef ligature (ﻻ ﻷ ﻹ ﻵ) is one glyph made of two letters, written
# lam-then-alef. Many PDF producers -- LibreOffice among them -- emit the two
# letters in VISUAL order, so extraction yields alef-then-lam:
#
#     الأول  (ا ل أ و ل)   comes out as   األول  (ا أ ل و ل)
#     الاستجابة             comes out as   االستجابة
#
# The word still LOOKS almost right to a human skimming it, which is why this
# goes unnoticed -- but it destroys every exact match, every BM25 hit, and
# every embedding for the affected word. Arabic's definite article means a
# large share of words are affected.
#
# Safe repair: the sequence <alef-family><alef-family><lam> cannot occur in
# correct Arabic -- two consecutive alefs are impossible. Where we see it, the
# ligature was definitely reversed, so we swap the last two characters.
# Ambiguous word-initial cases (أل- which may be genuine, as in ألف, إلى) are
# detected and reported but NOT auto-repaired.

ALEF = "اأإآٱ"
_LAM_ALEF_REVERSED = re.compile(f"([{ALEF}])([{ALEF}])(ل)")
_IMPOSSIBLE_BIGRAM = re.compile(f"[{ALEF}][{ALEF}]")


def repair_lam_alef(text: str) -> str:
    """Swap reversed lam-alef ligatures. Only fires on impossible sequences."""
    return _LAM_ALEF_REVERSED.sub(r"\1\3\2", text)


def count_lam_alef_damage(text: str) -> int:
    """Remaining impossible alef-alef bigrams. Should be 0 after repair."""
    return len(_IMPOSSIBLE_BIGRAM.findall(text))


# --------------------------------------------------------------------------
# Track 1: display normalization (for LLM context + UI)
# --------------------------------------------------------------------------

def normalize_display(text: str, fix_mirrored: bool = True) -> str:
    """
    Make the text clean and searchable while keeping it readable.
    Diacritics are removed (they hurt matching and models ignore them anyway)
    but letter identity is preserved -- أ stays أ, ة stays ة.
    """
    if not text:
        return ""

    if PRESENTATION_FORMS.search(text):
        # NFKC maps shaped/ligature glyphs back to base letters, then
        # expand_ligatures handles the 41 it cannot.
        text = unicodedata.normalize("NFKC", text)
        text = expand_ligatures(text)
    else:
        text = unicodedata.normalize("NFC", text)

    text = INVISIBLES.sub("", text)

    if fix_mirrored and detect_mirrored(text):
        text = unmirror(text)

    text = repair_lam_alef(text)
    text = text.replace(TATWEEL, "")
    text = DIACRITICS.sub("", text)
    text = text.translate(ARABIC_INDIC_DIGITS)

    text = PUNCT_SPACING.sub(r"\1 ", text)
    text = re.sub(r"[ \t\u00A0]+", " ", text)
    text = re.sub(r"[ \t]+\n", "\n", text)      # no trailing space before a break
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# --------------------------------------------------------------------------
# Track 2: index normalization (for BM25 only)
# --------------------------------------------------------------------------

_FOLD = str.maketrans({
    "إ": "ا", "أ": "ا", "آ": "ا", "ٱ": "ا",
    "ى": "ي", "ئ": "ي",
    "ة": "ه", "ؤ": "و",
})

# Longest-first so "وال" is stripped before "و".
PREFIXES = ("وبال", "فبال", "وكال", "بال", "كال", "فال", "وال", "لل", "ال",
            "و", "ف", "ب", "ك", "ل")
SUFFIXES = ("تهما", "تكما", "هما", "كما", "تها", "هن", "هم", "كن", "كم",
            "نا", "ان", "ات", "ون", "ين", "ية", "يه", "ها", "ه", "ك", "ي")

MIN_STEM = 3


def light_stem(word: str) -> str:
    """Conservative affix stripping. Never shortens a word below MIN_STEM."""
    for p in PREFIXES:
        if word.startswith(p) and len(word) - len(p) >= MIN_STEM:
            word = word[len(p):]
            break
    for s in SUFFIXES:
        if word.endswith(s) and len(word) - len(s) >= MIN_STEM:
            word = word[: -len(s)]
            break
    return word


def normalize_index(text: str) -> list[str]:
    """Tokenize + fold + stem. Output feeds BM25, never the LLM."""
    text = normalize_display(text).translate(_FOLD)
    tokens = re.findall(r"[\u0621-\u064A]+|[A-Za-z][A-Za-z0-9]*|\d+", text.lower())
    return [light_stem(t) if ARABIC_LETTERS.match(t) else t for t in tokens]


# --------------------------------------------------------------------------
# Diagnostics -- this is how you prove extraction worked
# --------------------------------------------------------------------------

@dataclass
class TextQuality:
    chars: int
    arabic_ratio: float          # share of letters that are Arabic
    presentation_forms: int      # must be 0 after normalization
    invisibles: int              # must be 0 after normalization
    diacritics: int              # must be 0 after normalization
    mirrored: bool               # must be False after normalization
    words: int                   # word count, gates the weak-signal checks
    probe_hits: int              # common Arabic words found, higher is better
    lam_alef_damage: int         # impossible alef-alef bigrams, must be 0
    isolated_ratio: float        # share of 1-char "words" -- shaping damage
    mean_word_len: float
    words_per_line: float        # low = tabular/list, not prose

    def problems(self) -> list[str]:
        p = []
        if self.chars == 0:
            p.append("EMPTY: no text layer -- page is scanned, needs OCR")
            return p
        if self.presentation_forms:
            p.append(f"SHAPED: {self.presentation_forms} presentation-form glyphs remain")
        if self.invisibles:
            p.append(f"INVISIBLES: {self.invisibles} zero-width/bidi marks remain")
        if self.diacritics:
            p.append(f"DIACRITICS: {self.diacritics} harakat remain")
        if self.lam_alef_damage:
            p.append(f"LAM_ALEF: {self.lam_alef_damage} reversed lam-alef ligature(s)")
        if self.mirrored:
            p.append("MIRRORED: text is in visual order, words are reversed")
        # Short segments (headings, captions) legitimately contain no
        # function words -- do not judge them.
        if self.words < 12:
            return p
        # Tables and lists are column values, not sentences: they legitimately
        # contain no function words either. Few words per line is the giveaway,
        # and unlike `kind` it works for PDFs, where nothing tells us a block
        # was a table.
        prose = self.words_per_line >= 4
        if prose and self.arabic_ratio > 0.3 and self.probe_hits == 0:
            p.append("NO_PROBES: Arabic present but no common words found -- encoding broken")
        if self.isolated_ratio > 0.25:
            p.append(f"FRAGMENTED: {self.isolated_ratio:.0%} single-char tokens -- letters not joined")
        if self.mean_word_len < 2.0 and self.chars > 200:
            p.append("SHORT_WORDS: mean word length suspiciously low")
        return p

    def ok(self) -> bool:
        return not self.problems()

    def as_dict(self) -> dict:
        return asdict(self)


def assess(text: str) -> TextQuality:
    """Objective quality report for a piece of extracted text."""
    letters = re.findall(r"[^\W\d_]", text, flags=re.UNICODE)
    arabic = ARABIC_LETTERS.findall(text)
    words = re.findall(r"[\u0621-\u064A]+|[A-Za-z]+", text)
    isolated = sum(1 for w in words if len(w) == 1)

    return TextQuality(
        chars=len(text),
        arabic_ratio=round(len(arabic) / len(letters), 3) if letters else 0.0,
        presentation_forms=len(PRESENTATION_FORMS.findall(text)),
        invisibles=len(INVISIBLES.findall(text)),
        diacritics=len(DIACRITICS.findall(text)),
        mirrored=detect_mirrored(text),
        words=len(words),
        probe_hits=sum(1 for w in words if w in _FORWARD),
        lam_alef_damage=count_lam_alef_damage(text),
        isolated_ratio=round(isolated / len(words), 3) if words else 0.0,
        mean_word_len=round(sum(len(w) for w in words) / len(words), 2) if words else 0.0,
        words_per_line=round(len(words) / max(1, text.count("\n") + 1), 2),
    )