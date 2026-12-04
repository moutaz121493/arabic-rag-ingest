#!/usr/bin/env python3
"""
Chunk preview: see exactly what will be embedded and what the model will read.

    python tools/preview_chunks.py "corpus/book.txt"
    python tools/preview_chunks.py file.pdf --child 200 --parent 1000 --show 3

Read the output before you index anything. A chunk that reads as nonsense to
you will retrieve as nonsense, and once it is a vector you can no longer see it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "app" / "rag" / "arabic.py").exists():
            sys.path.insert(0, str(parent))
            return parent
    raise SystemExit("Cannot find app/rag/. Run from the project root.")


_project_root()

from app.rag.chunk import chunk_blocks, doc_id_for, get_tokenizer  # noqa: E402
from app.rag.extract import extract  # noqa: E402
from app.rag.structure import PAGED, refine  # noqa: E402

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--parent", type=int, default=1200, help="parent token budget")
    ap.add_argument("--child", type=int, default=250, help="child token budget")
    ap.add_argument("--overlap", type=int, default=1, help="sentences of overlap")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--show", type=int, default=2, help="parents to print in full")
    ap.add_argument("--headings", action="store_true",
                    help="list every detected heading and the rule that fired")
    ap.add_argument("--flush-level", type=int, default=1,
                    help="heading depth that closes a parent (1 = chapters only)")
    args = ap.parse_args()

    path = Path(args.path)
    tok = get_tokenizer(args.model)
    paged = path.suffix.lower() in PAGED

    blocks = list(refine(extract(path), paged=paged))

    if args.headings:
        heads = [b for b in blocks if b.level]
        by_rule: dict[str, int] = {}
        for b in heads:
            r = b.meta.get("rule", "?")
            by_rule[r] = by_rule.get(r, 0) + 1
        print(f"\n{len(heads)} heading(s) detected, by rule:")
        for r, n in sorted(by_rule.items(), key=lambda x: -x[1]):
            print(f"   {r:<20} {n:>5}")
        print(f"\n{'-' * 70}")
        for b in heads:
            print(f" H{b.level} [{b.meta.get('rule', '?'):<18}] {b.text[:60]}")
        print(f"{'-' * 70}")
        print(" A rule with a high count and implausible text is over-firing.\n")

    parents = list(chunk_blocks(blocks, doc_id_for(path), tokenizer=tok,
                                parent_tokens=args.parent,
                                child_tokens=args.child,
                                child_overlap=args.overlap,
                                flush_level=args.flush_level))

    children = [c for p in parents for c in p.children]
    if not children:
        print("No chunks produced. Run inspect_doc.py first.")
        return 1

    ptoks = sorted(p.tokens for p in parents)
    ctoks = sorted(c.tokens for c in children)
    sections = {" › ".join(p.path) for p in parents if p.path}

    def pct(v, q):
        return v[min(len(v) - 1, int(len(v) * q))]

    print(f"\n{'=' * 70}\n {path.name}\n{'=' * 70}")
    print(f" tokenizer : {getattr(tok, 'name', '?')}")
    print(f" parents   : {len(parents):>6}   tokens  med {pct(ptoks, .5):>5} "
          f" p95 {pct(ptoks, .95):>5}  max {ptoks[-1]:>5}")
    print(f" children  : {len(children):>6}   tokens  med {pct(ctoks, .5):>5} "
          f" p95 {pct(ctoks, .95):>5}  max {ctoks[-1]:>5}")
    print(f" sections  : {len(sections):>6}")
    print(f" per parent: {len(children) / len(parents):.1f} children")

    over = [c for c in children if c.tokens > args.child * 1.5]
    if over:
        print(f"\n {len(over)} child(ren) over 1.5x budget — long unsplittable "
              f"sentences. Largest: {max(c.tokens for c in over)} tokens.")
    orphan = [p for p in parents if not p.path]
    if orphan:
        print(f" {len(orphan)} parent(s) with no heading — they will cite by "
              f"position, not section.")

    for p in parents[: args.show]:
        print(f"\n{'-' * 70}")
        print(f" PARENT  {p.tokens} tokens  |  {p.label}")
        print(f"{'-' * 70}")
        print(p.text[:600] + ("…" if len(p.text) > 600 else ""))
        for c in p.children:
            print(f"\n   ├─ child {c.index}  ({c.tokens} tok)  {c.text[:150]}…")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())