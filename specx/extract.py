"""Step 1 - PDF text extraction.

Returns a list of raw pages. Works with the original PDF (PyMuPDF, with a pypdf
fallback) and with an already-extracted .txt dump of the same manual.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

# Every printed page of this manual ends with a browser footer like:
#   file:///C:/TSO/tsocache/.../SE2~us~en~file=SE240003.HTM~gen~ref.HT... 2014-03-01
FOOTER_RE = re.compile(r"^file:///.*$", re.MULTILINE)
log = logging.getLogger(__name__)


@dataclass
class RawPage:
    page_no: int   # 1-based, in the order of the source file
    text: str


def extract_pages(path: str | Path, ocr: bool = False) -> list[RawPage]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _extract_pdf(path, ocr)
    if suffix == ".txt":
        return _split_text_dump(path.read_text(encoding="utf-8", errors="ignore"))
    raise ValueError(f"Unsupported file type: {path.suffix} (expected .pdf or .txt)")


def _extract_pdf(path: Path, ocr: bool = False) -> list[RawPage]:
    try:
        import fitz  # PyMuPDF

        pages = []
        with fitz.open(path) as doc:
            for i, page in enumerate(doc, start=1):
                # sort=True orders text blocks top-to-bottom, left-to-right,
                # which keeps table rows on one line far more often.
                text = page.get_text("text", sort=True)
                if ocr and len(text.strip()) < 30:   # scanned page: no text layer
                    text = _ocr_page(page)
                pages.append(RawPage(i, text))
        return pages
    except ImportError:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return [RawPage(i, p.extract_text() or "") for i, p in enumerate(reader.pages, start=1)]


def _split_text_dump(text: str) -> list[RawPage]:
    """A plain-text dump has no page objects, so split on the footer line."""
    if "\f" in text:  # pdftotext-style form feeds
        parts = text.split("\f")
    else:
        parts, last = [], 0
        for m in FOOTER_RE.finditer(text):
            parts.append(text[last : m.end()])
            last = m.end()
        parts.append(text[last:])
    return [RawPage(i, p) for i, p in enumerate((p for p in parts if p.strip()), start=1)]


def _ocr_page(page) -> str:
    """Basic OCR fallback for scanned pages (bonus). Needs `pip install pytesseract pillow`
    and the tesseract binary (apt install tesseract-ocr / brew install tesseract)."""
    try:
        import io

        import pytesseract
        from PIL import Image
    except ImportError:
        log.warning("OCR requested but pytesseract/Pillow are not installed; page left empty")
        return ""
    pix = page.get_pixmap(dpi=300)
    return pytesseract.image_to_string(Image.open(io.BytesIO(pix.tobytes("png"))))
