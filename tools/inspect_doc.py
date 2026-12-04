#!/usr/bin/env python3
"""
Extraction inspector.

    python tools/inspect_doc.py <file> [--pages 1-5] [--show 3] [--ocr]

Prints an objective quality verdict plus a sample of what the pipeline
actually sees. Run this on EVERY document before you index it -- garbage
here is garbage everywhere downstream, and it is invisible once embedded.

Exit code 0 = usable, 1 = problems found. Safe to use in CI.
"""

from __future__ import annotations

import argparse
import os
import sys
import unicodedata
from collections import Counter
import time
from pathlib import Path


def _project_root() -> Path:
    """Find the directory containing app/rag/ by walking upward. OS-agnostic."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "app" / "rag" / "arabic.py").exists():
            sys.path.insert(0, str(parent))
            return parent
    raise SystemExit(
        "Cannot find app/rag/arabic.py. Expected layout:\n"
        "    <project>/app/rag/arabic.py\n"
        "    <project>/tools/inspect_doc.py\n"
        f"Searched upward from: {Path(__file__).resolve()}"
    )


_project_root()

from app.rag.arabic import (  # noqa: E402
    INVISIBLES, PRESENTATION_FORMS, assess,
)
from app.rag.extract import extract  # noqa: E402

def _enable_colour() -> bool:
    """
    Windows consoles need ANSI escape processing switched on explicitly,
    and older conhost cannot do it at all -- then we print without colour
    instead of spraying escape codes over the report.
    """
    if os.environ.get("NO_COLOR") or not sys.stdout.isatty():
        return False
    if sys.platform != "win32":
        return True
    try:
        import ctypes
        k = ctypes.windll.kernel32
        return bool(k.SetConsoleMode(k.GetStdHandle(-11), 7))
    except Exception:
        return False


if _enable_colour():
    GREEN, RED, YELLOW, DIM, RESET = (
        "\033[32m", "\033[31m", "\033[33m", "\033[2m", "\033[0m")
else:
    GREEN = RED = YELLOW = DIM = RESET = ""

# PowerShell defaults to a legacy code page; force UTF-8 so Arabic prints.
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def parse_pages(spec: str | None) -> set[int] | None:
    if not spec:
        return None
    out: set[int] = set()
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--pages", help="e.g. 1-5 or 1,7,12")
    ap.add_argument("--show", type=int, default=3, help="sample segments to print")
    ap.add_argument("--ocr", action="store_true", help="OCR image-only pages")
    ap.add_argument("--force-ocr", action="store_true",
                    help="ignore the embedded text layer; OCR every page")
    ap.add_argument("--ocr-dpi", type=int, default=300,
                    help="render resolution; 300 is the floor for Arabic")
    ap.add_argument("--ocr-lang", default="ara",
                    help="tesseract language(s), e.g. ara or ara+eng")
    ap.add_argument("--ocr-psm", type=int, default=6,
                    help="page segmentation; 6 = one uniform block")
    ap.add_argument("--chars", action="store_true",
                    help="list the offending codepoints by name and frequency")
    args = ap.parse_args()

    wanted = parse_pages(args.pages)
    t0 = time.time()

    seen_pages: dict[int, int] = {}
    problems: dict[str, int] = {}
    needs_ocr: list[int] = []
    samples = []
    offenders: Counter = Counter()
    ocr_confs: list[float] = []
    n_seg = n_chars = n_head = n_tab = probes = 0

    ocr_engine = None
    if args.ocr or args.force_ocr:
        from app.rag.ocr import get_engine
        ocr_engine = get_engine("tesseract", lang=args.ocr_lang, psm=args.ocr_psm)

    for seg in extract(args.path, ocr=args.ocr, force_ocr=args.force_ocr,
                       ocr_engine=ocr_engine, ocr_dpi=args.ocr_dpi):
        if wanted and seg.page not in wanted:
            continue
        if seg.meta.get("needs_ocr"):
            needs_ocr.append(seg.page)
            continue

        n_seg += 1
        n_chars += len(seg.text)
        seen_pages[seg.page] = seen_pages.get(seg.page, 0) + len(seg.text)
        n_head += seg.kind == "heading"
        n_tab += seg.kind == "table"

        q = assess(seg.text)
        probes += q.probe_hits
        for p in q.problems():
            key = p.split(":")[0]
            # Tables are column values -- absence of function words is expected.
            if key == "NO_PROBES" and seg.kind == "table":
                continue
            problems[key] = problems.get(key, 0) + 1

        if seg.kind == "ocr" and "ocr_confidence" in seg.meta:
            ocr_confs.append(seg.meta["ocr_confidence"])

        if len(samples) < args.show and len(seg.text) > 80:
            samples.append(seg)

        if args.chars:
            for ch in seg.text:
                if PRESENTATION_FORMS.match(ch) or INVISIBLES.match(ch):
                    offenders[ch] += 1

    elapsed = time.time() - t0
    pages = len(seen_pages)
    cpp = n_chars / pages if pages else 0

    print(f"\n{'=' * 68}")
    print(f" {Path(args.path).name}")
    print(f"{'=' * 68}")
    print(f" pages with text : {pages}")
    print(f" segments        : {n_seg}   (headings {n_head}, tables {n_tab})")
    print(f" characters      : {n_chars:,}   ({cpp:,.0f} per page)")
    print(f" common Ar words : {probes}")
    print(f" time            : {elapsed:.2f}s"
          f"   ({pages / elapsed:.1f} pages/s)" if elapsed else "")

    if ocr_confs:
        mean_conf = sum(ocr_confs) / len(ocr_confs)
        weak = sum(1 for c in ocr_confs if c < 60)
        print(f" OCR confidence  : {mean_conf:.1f}"
              + (f"   ({weak} page(s) below 60)" if weak else ""))

    print(f"\n{'-' * 68}\n VERDICT\n{'-' * 68}")
    fatal = False

    if n_seg == 0:
        print(f" {RED}FAIL{RESET}  no text extracted at all")
        fatal = True
    if needs_ocr:
        shown = ", ".join(map(str, needs_ocr[:12]))
        more = f" (+{len(needs_ocr) - 12} more)" if len(needs_ocr) > 12 else ""
        print(f" {YELLOW}WARN{RESET}  {len(needs_ocr)} image-only page(s): {shown}{more}")
        print(f"       -> re-run with --ocr")
    if 0 < cpp < 200:
        print(f" {YELLOW}WARN{RESET}  only {cpp:.0f} chars/page -- partially scanned?")
    for key, count in sorted(problems.items(), key=lambda x: -x[1]):
        colour = RED if key in {"SHAPED", "MIRRORED", "NO_PROBES", "FRAGMENTED"} else YELLOW
        print(f" {colour}{key}{RESET}  in {count} segment(s)")
        fatal |= colour == RED
    if not fatal and not problems and n_seg:
        print(f" {GREEN}PASS{RESET}  text is clean and ready to chunk")

    if args.chars:
        print(f"\n{'-' * 68}\n OFFENDING CODEPOINTS\n{'-' * 68}")
        if not offenders:
            print(" none -- normalization folded everything")
        for ch, count in offenders.most_common(30):
            try:
                name = unicodedata.name(ch)
            except ValueError:
                name = "<unnamed>"
            print(f" U+{ord(ch):04X}  x{count:<6} {name}")

    if samples:
        print(f"\n{'-' * 68}\n SAMPLE (what the model will see)\n{'-' * 68}")
        for s in samples:
            head = f" | under: {s.heading}" if s.heading else ""
            print(f"\n{DIM}[p{s.page} {s.kind}{head}]{RESET}")
            print(s.text[:400] + ("…" if len(s.text) > 400 else ""))

    print()
    return 1 if fatal else 0


if __name__ == "__main__":
    raise SystemExit(main())