#!/usr/bin/env python3
"""
Corpus audit: run the extraction quality check across a whole folder.

    python tools/audit_corpus.py C:\\Users\\me\\Documents\\thesis-docs
    python tools/audit_corpus.py ./docs --csv audit.csv --ocr

Prints a per-file table plus a corpus summary, and writes a CSV.

The CSV is thesis data. "We audited N Arabic documents and found lam-alef
reversal in X%, reversed digit runs in Y%, and no text layer in Z%" is an
empirical result. Nobody using framework defaults can report it, because
they never measured extraction at all.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import Counter
from pathlib import Path


def _project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "app" / "rag" / "arabic.py").exists():
            sys.path.insert(0, str(parent))
            return parent
    raise SystemExit(
        "Cannot find app/rag/arabic.py. Expected layout:\n"
        "    <project>/app/rag/arabic.py\n"
        "    <project>/tools/audit_corpus.py\n"
        f"Searched upward from: {Path(__file__).resolve()}"
    )


_project_root()

from app.rag.extract import EXTRACTORS, report  # noqa: E402

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

SUPPORTED = set(EXTRACTORS)

# Flags that make a document unsafe to index as-is.
FATAL = {"SHAPED", "MIRRORED", "NO_PROBES", "FRAGMENTED", "LAM_ALEF"}

ACTIONS = {
    "SHAPED":     "Glyphs not folded to letters. Re-export the PDF, or use the source file.",
    "LAM_ALEF":   "Reversed lam-alef ligatures remain. Report this file — repair missed a case.",
    "MIRRORED":   "Text in visual order. Repaired automatically; verify a sample by eye.",
    "FRAGMENTED": "Letters not joined into words. Broken font map — OCR this file instead.",
    "NO_PROBES":  "Arabic present but no real words. Encoding is broken — OCR or re-export.",
    "INVISIBLES": "Zero-width/bidi marks. Stripped automatically; no action needed.",
    "DIACRITICS": "Harakat remain. Stripped automatically; no action needed.",
    "SHORT_WORDS": "Suspiciously short words. Inspect this file manually.",
    "EMPTY":      "No text layer. Scanned document — re-run with --ocr.",
}


def iter_docs(root: Path):
    if root.is_file():
        yield root
        return
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            yield path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="file or folder to audit")
    ap.add_argument("--csv", default="corpus_audit.csv")
    ap.add_argument("--ocr", action="store_true", help="OCR image-only pages")
    ap.add_argument("--force-ocr", action="store_true",
                    help="ignore embedded text layers; OCR everything")
    ap.add_argument("--limit", type=int, help="stop after N files")
    args = ap.parse_args()

    root = Path(args.folder).expanduser()
    if not root.exists():
        print(f"No such path: {root}", file=sys.stderr)
        return 2

    docs = list(iter_docs(root))
    if args.limit:
        docs = docs[: args.limit]
    if not docs:
        print(f"No {', '.join(sorted(SUPPORTED))} files found under {root}")
        return 2

    print(f"\nAuditing {len(docs)} file(s) under {root}\n")
    header = f"{'file':<42} {'pages':>6} {'chars':>9} {'ch/pg':>6}  verdict"
    print(header)
    print("-" * len(header))

    rows, flag_counts, verdicts = [], Counter(), Counter()
    t0 = time.time()

    for path in docs:
        name = path.name if len(path.name) <= 40 else path.name[:37] + "..."
        try:
            r = report(path, ocr=args.ocr, force_ocr=args.force_ocr)
        except Exception as e:
            verdicts["ERROR"] += 1
            print(f"{name:<42} {'-':>6} {'-':>9} {'-':>6}  ERROR: {type(e).__name__}")
            rows.append({"file": str(path), "verdict": "ERROR",
                         "error": f"{type(e).__name__}: {e}"})
            continue

        flags = sorted(r["problems"])
        for f in flags:
            flag_counts[f] += 1

        if r["segments"] == 0:
            verdict = "UNREADABLE"
        elif r["needs_ocr"]:
            verdict = f"OCR({len(r['needs_ocr'])}p)"
        elif any(f in FATAL for f in flags):
            verdict = "FAIL"
        elif flags:
            verdict = "WARN"
        else:
            verdict = "PASS"
        verdicts[verdict.split("(")[0]] += 1

        detail = f"{verdict}  {' '.join(flags)}".strip()
        print(f"{name:<42} {r['pages']:>6} {r['chars']:>9,} "
              f"{r['chars_per_page']:>6.0f}  {detail}")

        rows.append({
            "file": str(path), "type": path.suffix.lower(),
            "size_mb": round(path.stat().st_size / 1048576, 2),
            "pages": r["pages"], "segments": r["segments"],
            "chars": r["chars"], "chars_per_page": r["chars_per_page"],
            "headings": r["headings"], "tables": r["tables"],
            "pages_needing_ocr": len(r["needs_ocr"]),
            "verdict": verdict, "flags": " ".join(flags), "error": "",
        })

    # ---------------- summary ----------------
    n = len(rows)
    print(f"\n{'=' * len(header)}")
    print(f" {n} file(s) in {time.time() - t0:.1f}s")
    print(f"{'=' * len(header)}")

    for v in ("PASS", "WARN", "OCR", "FAIL", "UNREADABLE", "ERROR"):
        if verdicts[v]:
            print(f"  {v:<12} {verdicts[v]:>4}  ({verdicts[v] / n:.0%})")

    if flag_counts:
        print("\n Incidence by problem:")
        for flag, count in flag_counts.most_common():
            print(f"  {flag:<12} {count:>4}  ({count / n:.0%})  {ACTIONS.get(flag, '')}")

    fields = ["file", "type", "size_mb", "pages", "segments", "chars",
              "chars_per_page", "headings", "tables", "pages_needing_ocr",
              "verdict", "flags", "error"]
    with open(args.csv, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print(f"\n Written: {os.path.abspath(args.csv)}")
    print(" Inspect any single file with:  python tools/inspect_doc.py <file>\n")

    return 1 if (verdicts["FAIL"] or verdicts["UNREADABLE"] or verdicts["ERROR"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())