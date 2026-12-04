"""
OCR for PDFs with no usable text layer.

Two situations need this, and they are not the same:

  1. SCANNED pages -- no text layer at all. The automatic fallback catches
     these, because the page yields almost no characters.

  2. BROKEN pages -- a text layer exists but its ToUnicode CMap is wrong, so
     extraction returns thousands of meaningless characters. Nothing detects
     this automatically: the page looks full. It needs force_ocr, decided by
     a human reading inspect_doc.py output.

Arabic OCR is materially harder than Latin OCR. Three things drive accuracy
more than engine choice:

  - RESOLUTION. Arabic distinguishes letters by dots (ب ت ث) and marks
    diacritics above and below the line. At 150 DPI those dots merge or
    vanish and ب becomes ت. 300 DPI is the floor; 400 is better for small type.
  - PAGE SEGMENTATION. Tesseract's default mode looks for columns and often
    splits an Arabic body block down the middle. PSM 6 (one uniform block)
    is the right default for book pages.
  - BINARIZATION RESTRAINT. A PDF rendered to an image is already clean.
    Thresholding it again destroys thin strokes and dots. Only binarize
    when the image actually looks like a photographed or scanned page.

Engines are pluggable so they can be compared and reported, rather than
picked by assumption.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Protocol

# Resolution floor for Arabic. Below this, dots merge and letters change identity.
DEFAULT_DPI = 300

# Pages scoring below this mean confidence are worth a human look.
LOW_CONFIDENCE = 60.0


@dataclass
class OcrResult:
    text: str
    confidence: float = 0.0        # 0-100, mean over recognised words
    engine: str = "?"
    words: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def weak(self) -> bool:
        return self.confidence < LOW_CONFIDENCE or self.words < 5


class OcrEngine(Protocol):
    name: str
    def read(self, image) -> OcrResult: ...


# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------

def _to_grayscale(img):
    return img.convert("L") if img.mode != "L" else img


def looks_scanned(img, sample: int = 4000) -> bool:
    """
    True if the image has the tonal spread of a photograph or scan rather
    than a clean digital render.

    A rendered PDF page is almost pure black and white already. A scan has a
    grey mid-range from paper texture, shadow and JPEG noise. Binarizing the
    first kind erodes Arabic dots; binarizing the second kind helps a lot.
    """
    small = _to_grayscale(img).resize((100, 100))
    px = list(small.convert('L').tobytes())[:sample]
    mid = sum(1 for v in px if 60 < v < 200)
    return mid / len(px) > 0.08


def binarize(img, block: int = 35, offset: int = 12):
    """
    Adaptive (local) thresholding. Global Otsu fails on scans with uneven
    lighting -- one side of the page goes solid black and its text is lost.
    """
    try:
        import numpy as np
    except ImportError:
        return img

    a = np.asarray(_to_grayscale(img), dtype=np.float32)
    h, w = a.shape
    block = max(3, min(block | 1, min(h, w)))     # odd, and never bigger than the page
    pad = block // 2

    # Local mean via a summed-area table: O(1) per pixel regardless of window.
    padded = np.pad(a, pad + 1, mode="edge")
    integral = padded.cumsum(0).cumsum(1)
    local = (integral[block:block + h, block:block + w]
             - integral[:h, block:block + w]
             - integral[block:block + h, :w]
             + integral[:h, :w]) / (block * block)

    out = np.where(a > local - offset, 255, 0).astype("uint8")

    from PIL import Image
    return Image.fromarray(out)


def estimate_skew(img, limit: float = 4.0, step: float = 0.5) -> float:
    """
    Find page rotation by maximising the variance of the horizontal
    projection profile. Straight text lines make sharp peaks; tilted text
    smears them. Arabic OCR degrades fast past about one degree of skew.
    """
    try:
        import numpy as np
    except ImportError:
        return 0.0

    small = _to_grayscale(img)
    small = small.resize((small.width // 4 or 1, small.height // 4 or 1))
    base = 255 - np.asarray(small, dtype=np.float32)

    best_angle, best_score = 0.0, -1.0
    angle = -limit
    while angle <= limit:
        from PIL import Image
        rotated = Image.fromarray(base.astype("uint8")).rotate(
            angle, resample=Image.BILINEAR, fillcolor=0)
        profile = np.asarray(rotated, dtype=np.float32).sum(axis=1)
        score = float(((profile[1:] - profile[:-1]) ** 2).sum())
        if score > best_score:
            best_score, best_angle = score, angle
        angle += step
    return best_angle


def preprocess(img, deskew: bool = True, force_binarize: bool | None = None):
    """Grayscale, optionally deskew, optionally binarize. Order matters."""
    img = _to_grayscale(img)

    if deskew:
        angle = estimate_skew(img)
        if abs(angle) >= 0.5:
            from PIL import Image
            img = img.rotate(angle, resample=Image.BICUBIC, fillcolor=255,
                             expand=False)

    do_bin = looks_scanned(img) if force_binarize is None else force_binarize
    if do_bin:
        img = binarize(img)
    return img


# --------------------------------------------------------------------------
# Tesseract
# --------------------------------------------------------------------------

def find_tesseract() -> str | None:
    """Locate the binary. On Windows it installs off PATH."""
    found = shutil.which("tesseract")
    if found:
        return found
    if sys.platform == "win32":
        import os
        from pathlib import Path
        for var in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
            base = os.environ.get(var)
            if not base:
                continue
            for sub in ("Tesseract-OCR", "Programs/Tesseract-OCR"):
                p = Path(base) / sub / "tesseract.exe"
                if p.exists():
                    return str(p)
    return None


# Where to get Arabic data, and which one. Three variants exist and the
# packaged default is usually the weakest.
TESSDATA_HELP = """Arabic language data ('ara') is not installed.

Tesseract ships no Arabic by default, and three variants exist:
    tessdata_fast    1.4 MB   fastest, lowest accuracy  (most OS packages)
    tessdata         2.4 MB   balanced
    tessdata_best   12.0 MB   slowest, highest accuracy  <- use this

Download ara.traineddata from:
    https://github.com/tesseract-ocr/tessdata_best/raw/main/ara.traineddata

Put it in the tessdata folder next to the ones already there:
    Windows  C:\\Program Files\\Tesseract-OCR\\tessdata\\
    Linux    /usr/share/tesseract-ocr/*/tessdata/
    macOS    $(brew --prefix)/share/tessdata/

Or re-run the Windows installer and tick 'Arabic' under
'Additional language data (download)'.

Verify with:  tesseract --list-langs      ('ara' must appear)"""


def tessdata_dir(binary: str | None = None) -> str | None:
    """Locate the tessdata folder, so the error message can name a real path."""
    import os
    from pathlib import Path
    env = os.environ.get("TESSDATA_PREFIX")
    if env and Path(env).is_dir():
        return env
    binary = binary or find_tesseract()
    if not binary:
        return None
    root = Path(binary).resolve().parent
    for cand in (root / "tessdata", root.parent / "share" / "tessdata"):
        if cand.is_dir():
            return str(cand)
    for cand in Path("/usr/share/tesseract-ocr").glob("*/tessdata"):
        return str(cand)
    return None


def available_languages(binary: str | None = None) -> list[str]:
    binary = binary or find_tesseract()
    if not binary:
        return []
    try:
        out = subprocess.run([binary, "--list-langs"], capture_output=True,
                             text=True, timeout=30)
        return [l.strip() for l in out.stdout.splitlines()[1:] if l.strip()]
    except Exception:
        return []


class TesseractEngine:
    """
    Tesseract 5 with the LSTM engine.

    Still the right default for Arabic book pages: it runs on CPU, needs no
    model download beyond the language file, and on printed Arabic it holds
    up well against much heavier vision-language models. Its weaknesses are
    tables, multi-column layouts and handwriting -- see the module notes on
    when to reach for something else.
    """

    def __init__(self, lang: str = "ara", psm: int = 6, oem: int = 1,
                 binary: str | None = None, extra: str = ""):
        self.binary = binary or find_tesseract()
        if not self.binary:
            raise RuntimeError(
                "Tesseract not found.\n"
                "  Windows: https://github.com/UB-Mannheim/tesseract/wiki\n"
                "           tick 'Arabic' under Additional language data\n"
                "  Linux:   sudo apt install tesseract-ocr tesseract-ocr-ara"
            )
        langs = available_languages(self.binary)
        for part in lang.split("+"):
            if langs and part not in langs:
                if part == "ara":
                    where = tessdata_dir(self.binary)
                    hint = f"\n\nYour tessdata folder: {where}" if where else ""
                    raise RuntimeError(TESSDATA_HELP + hint)
                raise RuntimeError(
                    f"Tesseract language '{part}' is not installed. "
                    f"Available: {', '.join(langs) or 'none'}."
                )
        self.lang, self.psm, self.oem, self.extra = lang, psm, oem, extra
        self.name = f"tesseract-{lang}-psm{psm}"

    def _config(self) -> str:
        # preserve_interword_spaces keeps Arabic word boundaries, which the
        # default settings collapse and which BM25 then cannot tokenize.
        return (f"--oem {self.oem} --psm {self.psm} "
                f"-c preserve_interword_spaces=1 {self.extra}").strip()

    def read(self, image) -> OcrResult:
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd = self.binary

        data = pytesseract.image_to_data(
            image, lang=self.lang, config=self._config(),
            output_type=pytesseract.Output.DICT)

        confs, words = [], 0
        for txt, conf in zip(data["text"], data["conf"]):
            try:
                c = float(conf)
            except (TypeError, ValueError):
                continue
            if c >= 0 and txt.strip():
                confs.append(c)
                words += 1

        text = pytesseract.image_to_string(
            image, lang=self.lang, config=self._config())

        return OcrResult(
            text=text,
            confidence=round(sum(confs) / len(confs), 1) if confs else 0.0,
            engine=self.name, words=words,
            meta={"psm": self.psm, "oem": self.oem, "lang": self.lang},
        )


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

ENGINES: dict[str, type] = {"tesseract": TesseractEngine}


def get_engine(name: str = "tesseract", **kw) -> OcrEngine:
    """
    Build an engine by name.

    Extension point for the comparative study. Adding PaddleOCR, Surya or an
    Arabic-tuned vision-language model such as QARI-OCR means implementing
    `read(image) -> OcrResult` and registering it here; nothing else in the
    pipeline changes, so engines can be swapped in an ablation run.
    """
    cls = ENGINES.get(name)
    if cls is None:
        raise ValueError(f"Unknown OCR engine '{name}'. "
                         f"Available: {', '.join(ENGINES)}")
    return cls(**kw)


# --------------------------------------------------------------------------
# Page rendering + reading
# --------------------------------------------------------------------------

def render_page(page, dpi: int = DEFAULT_DPI):
    """Rasterize a PyMuPDF page to a PIL image."""
    import io

    from PIL import Image
    pix = page.get_pixmap(dpi=dpi)
    return Image.open(io.BytesIO(pix.tobytes("png")))


def read_page(page, engine: OcrEngine | None = None, dpi: int = DEFAULT_DPI,
              deskew: bool = True, binarize_mode: bool | None = None) -> OcrResult:
    """Render one PDF page, preprocess it, and OCR it."""
    engine = engine or get_engine("tesseract")
    img = render_page(page, dpi=dpi)
    img = preprocess(img, deskew=deskew, force_binarize=binarize_mode)
    result = engine.read(img)
    result.meta["dpi"] = dpi
    return result


# --------------------------------------------------------------------------
# Accuracy measurement
# --------------------------------------------------------------------------

def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def error_rates(hypothesis: str, reference: str) -> dict:
    """
    Character and word error rate against a known-correct reference.

    This is how OCR quality gets a number instead of an impression. Compare
    on NORMALIZED text: penalising the engine for diacritics that the
    pipeline strips anyway would measure the wrong thing.
    """
    def norm(t: str) -> str:
        from .arabic import normalize_display
        return re.sub(r"\s+", " ", normalize_display(t)).strip()

    hyp, ref = norm(hypothesis), norm(reference)
    if not ref:
        return {"cer": 1.0, "wer": 1.0, "ref_chars": 0, "ref_words": 0}

    hyp_w, ref_w = hyp.split(), ref.split()
    return {
        "cer": round(_levenshtein(hyp, ref) / len(ref), 4),
        "wer": round(_levenshtein(hyp_w, ref_w) / max(1, len(ref_w)), 4),
        "ref_chars": len(ref),
        "ref_words": len(ref_w),
        "hyp_chars": len(hyp),
        "hyp_words": len(hyp_w),
    }