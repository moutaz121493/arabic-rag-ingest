#!/usr/bin/env python3
"""
Font diagnostic: explain WHY a PDF extracts as garbage.

    python tools/check_fonts.py "corpus/file.pdf"

A PDF stores glyph codes, not characters. The ToUnicode CMap is the table
that maps them back to real text. When it is MISSING, extraction returns the
raw glyph indices of a subset font -- which look like random Arabic letters,
Latin digits and punctuation. The page still renders correctly, because
rendering needs only the glyph shapes.

If this reports MISSING, no extractor and no normalization can recover the
text. OCR is the only route. Run it to prove the cause rather than guess it.
"""

import sys

import pymupdf

doc = pymupdf.open(sys.argv[1])
seen = {}
for pno in range(min(doc.page_count, 20)):
    for f in doc.load_page(pno).get_fonts(full=True):
        xref, ext, ftype, base, name, enc = f[0], f[1], f[2], f[3], f[4], f[5]
        seen.setdefault(base, (ext, ftype, enc, xref))
print(f"{'font':<40} {'embedded':<9} {'type':<10} {'encoding':<14} ToUnicode")
print("-" * 88)
for base, (ext, ftype, enc, xref) in seen.items():
    embedded = "yes" if ext != "n/a" else "NO"
    has_tu = "?"
    try:
        d = doc.xref_object(xref)
        has_tu = "yes" if "ToUnicode" in d else "MISSING"
    except Exception:
        pass
    print(f"{base[:39]:<40} {embedded:<9} {ftype:<10} {(enc or '-'):<14} {has_tu}")
