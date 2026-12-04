#!/usr/bin/env python3
"""
OCR accuracy measurement.

    python tools/eval_ocr.py book.pdf --ref book.txt
    python tools/eval_ocr.py book.pdf --ref book.txt --pages 1-5 --sweep
    python tools/eval_ocr.py scan.pdf --pages 1-3          # no reference: preview only

Without a reference it shows you what OCR produces so you can judge it.
With a reference it gives you a NUMBER: character and word error rate.

Getting a reference is the hard part, and you may already have one. A book
that exists both as a PDF with a broken text layer and as a clean .txt is a
ground-truth pair: the .txt is the answer key. That pairing is what turns
"OCR looked alright" into "CER 7.2% at 300 DPI, 11.8% at 150 DPI" -- a
result rather than an impression.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path


def _project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "app" / "rag" / "arabic.py").exists():
            sys.path.insert(0, str(parent))
            return parent
    raise SystemExit("Cannot find app/rag/. Run from the project root.")


_project_root()

from app.rag.arabic import assess, normalize_display  # noqa: E402
from app.rag.extract import extract  # noqa: E402
from app.rag.ocr import (  # noqa: E402
    available_languages, error_rates, find_tesseract, get_engine, read_page,
)

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Settings worth sweeping. DPI dominates for Arabic; PSM matters for layout.
SWEEP = [
    {"dpi": 150, "psm": 6}, {"dpi": 300, "psm": 6}, {"dpi": 400, "psm": 6},
    {"dpi": 300, "psm": 3}, {"dpi": 300, "psm": 4}, {"dpi": 300, "psm": 11},
]


def parse_pages(spec: str | None, total: int) -> list[int]:
    if not spec:
        return list(range(total))
    out: set[int] = set()
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a) - 1, int(b)))
        else:
            out.add(int(part) - 1)
    return sorted(p for p in out if 0 <= p < total)


def load_reference(path: Path) -> str:
    return " ".join(s.text for s in extract(path))


def run(doc, pages, dpi, psm, lang, deskew) -> tuple[str, float, float]:
    engine = get_engine("tesseract", lang=lang, psm=psm)
    parts, confs = [], []
    t0 = time.time()
    for pno in pages:
        r = read_page(doc.load_page(pno), engine=engine, dpi=dpi, deskew=deskew)
        parts.append(normalize_display(r.text))
        confs.append(r.confidence)
    elapsed = time.time() - t0
    mean_conf = round(sum(confs) / len(confs), 1) if confs else 0.0
    return "\n".join(parts), mean_conf, elapsed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--ref", help="reference text file (the answer key)")
    ap.add_argument("--pages", help="e.g. 1-5 or 1,4,9 (default: all)")
    ap.add_argument("--lang", default="ara")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--psm", type=int, default=6)
    ap.add_argument("--no-deskew", action="store_true")
    ap.add_argument("--sweep", action="store_true", help="try several settings")
    ap.add_argument("--csv", help="write results to CSV")
    ap.add_argument("--show", type=int, default=400, help="chars of output to print")
    args = ap.parse_args()

    if not find_tesseract():
        print("Tesseract not found.\n"
              "  Windows: https://github.com/UB-Mannheim/tesseract/wiki\n"
              "           tick 'Arabic' under Additional language data\n"
              "  Linux:   sudo apt install tesseract-ocr tesseract-ocr-ara",
              file=sys.stderr)
        return 2

    langs = available_languages()
    print(f" tesseract languages: {', '.join(langs) or 'unknown'}")
    if "ara" not in langs:
        from app.rag.ocr import TESSDATA_HELP, tessdata_dir
        print("\n" + TESSDATA_HELP, file=sys.stderr)
        where = tessdata_dir()
        if where:
            print(f"\nYour tessdata folder: {where}", file=sys.stderr)
        return 2

    import pymupdf
    doc = pymupdf.open(args.pdf)
    pages = parse_pages(args.pages, doc.page_count)
    print(f" {Path(args.pdf).name}: {doc.page_count} page(s), "
          f"reading {len(pages)}\n")

    ref = None
    if args.ref:
        ref = load_reference(Path(args.ref))
        q = assess(normalize_display(ref))
        print(f" reference: {q.chars:,} chars, {q.probe_hits} common Arabic words")
        if q.problems():
            print(f" ! reference has its own problems: {'; '.join(q.problems())}")
            print("   A corrupted answer key measures the wrong thing.")
        print()

    configs = SWEEP if args.sweep else [{"dpi": args.dpi, "psm": args.psm}]
    header = (f"{'dpi':>5} {'psm':>4} {'conf':>6} {'chars':>8} {'ar-words':>9} "
              f"{'CER':>7} {'WER':>7} {'sec':>6}")
    print(header)
    print("-" * len(header))

    rows, best, first_text = [], None, None
    for cfg in configs:
        text, conf, elapsed = run(doc, pages, cfg["dpi"], cfg["psm"],
                                  args.lang, not args.no_deskew)
        if first_text is None:
            first_text = text
        q = assess(text)
        m = error_rates(text, ref) if ref else {}
        cer = m.get("cer")
        wer = m.get("wer")
        print(f"{cfg['dpi']:>5} {cfg['psm']:>4} {conf:>6.1f} {q.chars:>8,} "
              f"{q.probe_hits:>9} "
              f"{(f'{cer:.3f}' if cer is not None else '—'):>7} "
              f"{(f'{wer:.3f}' if wer is not None else '—'):>7} {elapsed:>6.1f}")
        rows.append({"file": Path(args.pdf).name, "pages": len(pages),
                     "lang": args.lang, **cfg, "confidence": conf,
                     "chars": q.chars, "arabic_words": q.probe_hits,
                     "cer": cer, "wer": wer, "seconds": round(elapsed, 1),
                     "problems": " ".join(q.problems())})
        if cer is not None and (best is None or cer < best[0]):
            best = (cer, cfg, text)

    if best:
        cer, cfg, text = best
        print(f"\n best: {cfg['dpi']} DPI, PSM {cfg['psm']} — CER {cer:.1%}")
        if cer > 0.15:
            print(" CER above ~15% makes retrieval unreliable. Try a higher DPI,\n"
                  " check the scan quality, or compare another OCR engine.")
        first_text = text

    if first_text and args.show:
        print(f"\n{'-' * len(header)}\n OUTPUT SAMPLE\n{'-' * len(header)}")
        print(first_text[: args.show] + ("…" if len(first_text) > args.show else ""))
        q = assess(first_text)
        if q.problems():
            print(f"\n flags: {'; '.join(q.problems())}")

    if args.csv:
        fields = list(rows[0])
        with open(args.csv, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"\n written: {Path(args.csv).resolve()}")

    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())