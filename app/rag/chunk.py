"""
Parent-child chunking.

Small chunks retrieve precisely but read badly: the model gets a fragment with
no context. Large chunks read well but retrieve imprecisely: the matching
sentence is diluted by a thousand tokens of unrelated text.

Parent-child resolves this. CHILDREN (~250 tokens) are embedded and searched.
PARENTS (~1200 tokens) are what the model actually reads. You retrieve on the
precise unit and generate from the coherent one.

Two rules that decide quality:

1. Count TOKENS with the real tokenizer, not words. Arabic averages roughly
   2.5 subword tokens per word, so "800 words" silently overflows a 512-token
   model and the tail of every chunk is discarded -- invisibly.

2. Never split mid-sentence, and never let a chunk cross a heading. A chunk
   spanning two sections is answerable from neither.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass, field
from typing import Iterable, Iterator, Protocol

from .structure import Block

# --------------------------------------------------------------------------
# Token counting
# --------------------------------------------------------------------------


class Tokenizer(Protocol):
    def count(self, text: str) -> int: ...


class HFTokenizer:
    """Real subword counting. This is the one you want in production."""

    def __init__(self, model: str = "BAAI/bge-m3"):
        from transformers import AutoTokenizer
        self._tok = AutoTokenizer.from_pretrained(model)
        self.name = model

    def count(self, text: str) -> int:
        return len(self._tok.encode(text, add_special_tokens=False))


class EstimatingTokenizer:
    """
    Fallback when transformers is unavailable or the model is not downloaded.

    Calibrated per script: Arabic subword-splits far more aggressively than
    Latin. Deliberately over-estimates, so chunks come out slightly small
    rather than silently truncated -- but measure with the real tokenizer
    before you report any numbers.
    """

    name = "estimate"
    AR_TOKENS_PER_WORD = 2.6
    LAT_TOKENS_PER_WORD = 1.35

    def count(self, text: str) -> int:
        ar = len(re.findall(r"[\u0621-\u064A]+", text))
        lat = len(re.findall(r"[A-Za-z]+", text))
        other = len(re.findall(r"[^\sA-Za-z\u0621-\u064A]+", text))
        return round(ar * self.AR_TOKENS_PER_WORD
                     + lat * self.LAT_TOKENS_PER_WORD + other)


def get_tokenizer(model: str = "BAAI/bge-m3", quiet: bool = False) -> Tokenizer:
    try:
        return HFTokenizer(model)
    except Exception as e:
        if not quiet:
            print(f"  ! Tokenizer '{model}' unavailable ({type(e).__name__}); "
                  f"estimating instead. Install: pip install transformers")
        return EstimatingTokenizer()


# --------------------------------------------------------------------------
# Sentence splitting
# --------------------------------------------------------------------------
# Arabic ends sentences with . ؟ ! … and sometimes ؛. The Arabic comma (،) does
# NOT end a sentence -- treating it as one is a common bug that shreds text
# into fragments. Guard against splitting inside decimals and citation numbers
# such as [أبو داود: 4985].

_SENT_END = re.compile(r"""
    (?<![\d])            # not a decimal point
    ([.؟!…]+|؛)
    (?=\s|$)
    (?![\d])
""", re.VERBOSE)

_ELLIPSIS = re.compile(r"\.\s*\.\s*\.")


def sentences(text: str) -> list[str]:
    """Split into sentences, preserving terminal punctuation."""
    text = _ELLIPSIS.sub("…", text)
    out, start = [], 0
    for m in _SENT_END.finditer(text):
        piece = text[start:m.end()].strip()
        if piece:
            out.append(piece)
        start = m.end()
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out or ([text.strip()] if text.strip() else [])


# --------------------------------------------------------------------------
# Chunk records
# --------------------------------------------------------------------------


@dataclass
class Child:
    """The retrieval unit: embedded, searched, reranked. Never shown alone."""
    id: str
    parent_id: str
    text: str
    tokens: int
    doc_id: str
    source: str
    page: int
    path: tuple[str, ...]
    label: str
    index: int = 0

    def payload(self) -> dict:
        """What goes into Qdrant alongside the vector."""
        return {"parent_id": self.parent_id, "doc_id": self.doc_id,
                "source": self.source, "page": self.page,
                "path": list(self.path), "label": self.label,
                "text": self.text, "index": self.index}


@dataclass
class Parent:
    """The generation unit: stored in Postgres, fed to the model as context."""
    id: str
    text: str
    tokens: int
    doc_id: str
    source: str
    page: int
    path: tuple[str, ...]
    label: str
    children: list[Child] = field(default_factory=list)


def doc_id_for(path: str) -> str:
    return hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------
# Packing
# --------------------------------------------------------------------------


def _pack(units: list[tuple[str, int]], budget: int,
          overlap_units: int = 0) -> Iterator[list[tuple[str, int]]]:
    """
    Greedily pack (text, tokens) units into groups under `budget`.
    A single unit exceeding the budget is emitted alone rather than split,
    because splitting it would cut a sentence in half.
    """
    buf: list[tuple[str, int]] = []
    total = 0
    for unit in units:
        if buf and total + unit[1] > budget:
            yield buf
            buf = buf[-overlap_units:] if overlap_units else []
            total = sum(t for _, t in buf)
        buf.append(unit)
        total += unit[1]
    if buf:
        yield buf


def chunk_blocks(
    blocks: Iterable[Block],
    doc_id: str,
    tokenizer: Tokenizer | None = None,
    parent_tokens: int = 1200,
    child_tokens: int = 250,
    child_overlap: int = 1,
    min_child_tokens: int = 20,
    flush_level: int = 1,
    min_parent_tokens: int = 120,
) -> Iterator[Parent]:
    """
    Turn structured blocks into parents with their children.

    Only a heading at or above `flush_level` closes a parent. Sub-headings
    update the citation path but keep accumulating, because a subsection
    belongs to its section -- and because heading detection over-fires on
    real books. Flushing on every detected heading turns a 1200-token budget
    into a median parent of 77 tokens, which defeats the whole design.

    `min_parent_tokens` merges a section too small to stand alone into the
    next one, so a one-line heading does not become its own parent.

    Streaming: peak memory is one section, not one document.
    """
    tok = tokenizer or get_tokenizer(quiet=True)
    pending: list[tuple[str, int]] = []
    ctx: Block | None = None

    def flush(force: bool = False) -> Iterator[Parent]:
        nonlocal pending
        if not pending or ctx is None:
            return
        # Too small to stand alone: keep accumulating into the next section
        # rather than emitting a stub parent.
        if not force and sum(n for _, n in pending) < min_parent_tokens:
            return
        for group in _pack(pending, parent_tokens):
            yield _make_parent(group, ctx, doc_id, tok,
                               child_tokens, child_overlap, min_child_tokens)
        pending = []

    for block in blocks:
        if block.level:
            # Top-level headings close a section. Deeper ones only re-label it.
            if block.level <= flush_level:
                yield from flush()
            ctx = block
            continue

        if ctx is None or block.page != ctx.page or block.path != ctx.path:
            if pending and (ctx is None or block.path != ctx.path):
                yield from flush()
            ctx = block if ctx is None or block.path != ctx.path else ctx

        for sent in sentences(block.text):
            pending.append((sent, tok.count(sent)))

    yield from flush(force=True)


def _make_parent(group, ctx: Block, doc_id: str, tok: Tokenizer,
                 child_tokens: int, child_overlap: int,
                 min_child_tokens: int) -> Parent:
    text = " ".join(t for t, _ in group)
    pid = str(uuid.uuid4())
    parent = Parent(id=pid, text=text, tokens=sum(n for _, n in group),
                    doc_id=doc_id, source=ctx.source, page=ctx.page,
                    path=ctx.path, label=ctx.label)

    for i, sub in enumerate(_pack(group, child_tokens, child_overlap)):
        ctext = " ".join(t for t, _ in sub)
        ctoks = sum(n for _, n in sub)
        # A trailing scrap is noise in the index; fold it into the previous
        # child rather than embedding a fragment on its own.
        if ctoks < min_child_tokens and parent.children:
            prev = parent.children[-1]
            prev.text = f"{prev.text} {ctext}"
            prev.tokens += ctoks
            continue
        parent.children.append(Child(
            id=str(uuid.uuid4()), parent_id=pid, text=ctext, tokens=ctoks,
            doc_id=doc_id, source=ctx.source, page=ctx.page,
            path=ctx.path, label=ctx.label, index=i,
        ))
    return parent