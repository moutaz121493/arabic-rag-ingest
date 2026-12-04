# arabic-rag-ingest

[![tests](https://github.com/moutaz121493/arabic-rag-ingest/actions/workflows/tests.yml/badge.svg)](https://github.com/moutaz121493/arabic-rag-ingest/actions/workflows/tests.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-4fd1ff?style=flat-square&labelColor=0b1118)
![no GPU](https://img.shields.io/badge/GPU-none-45e08f?style=flat-square&labelColor=0b1118)
![MIT](https://img.shields.io/badge/license-MIT-8d9ca8?style=flat-square&labelColor=0b1118)

The ingestion layer of my M.Sc. thesis on cross-lingual RAG (Arabic ↔ German): extraction, normalization,
structure, chunking and OCR for **Arabic** documents.

Most RAG failures on Arabic happen here, before any embedding. A PDF can look fine on screen and still extract as
reversed lam-alef pairs, shaped presentation forms or digit runs in the wrong order. Once that text is a vector,
nobody can see the error any more. The model then cites `748` when the page says `847`. This layer finds those
errors, repairs what can be repaired, and flags the rest instead of indexing garbage.

| What | Result |
| :--- | :--- |
| Test suite | **82 passed**, 5 skipped (PDF and OCR tests need LibreOffice and `tesseract` with Arabic data). CI on Python 3.11–3.13 |
| Real corpus audit | A 111-page Arabic book PDF is **correctly failed** (`FRAGMENTED LAM_ALEF NO_PROBES`: broken font map → OCR path). Its clean `.txt` went from `SHAPED` → **PASS** after the normalization fix ([`results/`](results/)) |
| Footprint | CPU only, no GPU, no server. PyMuPDF + python-docx |

## Bugs this layer fixes

| Bug | Symptom | Detection |
|---|---|---|
| Presentation forms | Shaped glyphs instead of letters; nothing ever matches | `SHAPED` |
| Lam-alef reversal | الأول extracted as األول | `LAM_ALEF` |
| Reversed digit runs | 847 extracted as 748, so the model cites wrong numbers | geometry-based repair |
| Mirrored text | Words character-reversed (visual order) | `MIRRORED` |
| Zero-width / bidi marks | Invisible chars break exact match | `INVISIBLES` |
| Scanned pages | Empty text layer | `needs_ocr` flag |
| Islamic/classical ligatures | ﷺ ﷽ ﴾﴿ survive NFKC; phrases unsearchable | expanded to full text |
| Broken font maps | Arabic-looking mojibake | `NO_PROBES` |
| Fragmented shaping | Letters not joined into words | `FRAGMENTED` |

## Quick start

```bash
pip install -r requirements.txt
python tests/make_fixtures.py tests/fixtures     # generates Arabic test docs with known content
pytest tests/ -q
python tools/inspect_doc.py tests/fixtures/fixture_ar.docx
```

Audit a folder of your own documents. This writes `corpus_audit.csv`; exit code 0 means every file is safe to index:

```bash
python tools/audit_corpus.py path/to/corpus
python tools/inspect_doc.py path/to/flagged.pdf --chars   # name the bad code points
```

## Layout

```
app/rag/
  arabic.py       normalization (display + index tracks), diagnostics
  extract.py      streaming extraction: PDF / DOCX / TXT
  structure.py    paragraphs, headings, honest citation labels
  chunk.py        parent-child chunking, token-counted
  ocr.py          pluggable OCR, Arabic preprocessing, CER/WER
tests/            unit + fixture tests (fixtures are generated, never committed)
tools/
  inspect_doc.py      quality report for one document
  audit_corpus.py     the same check across a folder, as CSV
  check_fonts.py      explains WHY a PDF extracts as garbage
  preview_chunks.py   see what will be embedded before indexing
  eval_ocr.py         OCR accuracy as CER/WER against a reference text
```

## Chunking

Children (~250 tokens) are embedded and searched. Parents (~1,200 tokens) are what the model reads: retrieve on the
precise unit, generate from the coherent one. Chunks never cross a heading, and tokens are counted with the real
tokenizer. Arabic averages ~2.5 subword tokens per word, so a word-based budget silently truncates every chunk.

Read the preview before indexing (`tools/preview_chunks.py`). A chunk that reads as nonsense to you will retrieve as
nonsense, and once it is a vector you can no longer see it.

## OCR

Two different situations, and only one is detected automatically:

- **Scanned** pages have no text layer. The automatic fallback catches them.
- **Broken** pages have a text layer whose character map is wrong. They look full, so nothing detects them. Use
  `--force-ocr` after reading the sample from `inspect_doc.py`.

```bash
python tools/inspect_doc.py book.pdf --force-ocr --pages 1-3 --show 2
python tools/eval_ocr.py book.pdf --ref book.txt --sweep --csv ocr.csv
```

Four things drive Arabic OCR accuracy more than the choice of engine:

- **Language data:** use `tessdata_best`, not the 1.4 MB `tessdata_fast` that OS packages ship.
- **Resolution:** 300 DPI at least, because ب ت ث differ only by dots that vanish below it.
- **Page segmentation:** PSM 6 for book pages.
- **No binarization** of a clean render.

Use `-l ara` alone, not `ara+eng`: on Arabic-dominant pages the English model competes for ambiguous glyphs and
measurably worsens CER.

## Known limitation

Heavily vocalised Arabic (full harakat, e.g. classical texts) is mangled by some PDF producers at render time. The
glyphs are not in the file, so no extractor can recover them. This layer detects and reports it; use the source file.

## Data

No documents are in this repository, on purpose: published books are not mine to redistribute. Only the
measurements taken from them are in [`results/`](results/).

## Next

Retrieval: bge-m3 embeddings of the child chunks, hybrid with BM25, fused with reciprocal rank fusion, and a
cross-lingual evaluation set (Arabic questions over German documents and the reverse). The same hybrid design
already runs live on [moutazm.com](https://moutazm.com): Recall@5 0.95 against 0.83 with keyword search only.

## License

MIT
