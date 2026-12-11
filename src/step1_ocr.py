"""Step 1: Load & Extract — Convert scanned PDF pages to images and extract text via OCR."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List

import pymupdf
import pytesseract
from PIL import Image

from src.config import PAGES_DIR, PDF_PATH


def _configure_tesseract() -> None:
    """Ensure pytesseract locates the Tesseract binary on macOS Homebrew paths."""
    if shutil.which("tesseract"):
        return
    for candidate in ("/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract"):
        if Path(candidate).exists():
            pytesseract.pytesseract.tesseract_cmd = candidate
            return


@dataclass
class PageOCR:
    page_number: int
    image_path: Path
    raw_text: str
    embedded_pdf_chars: int

    @property
    def ocr_char_count(self) -> int:
        return len(self.raw_text)


def load_and_extract_ocr(
    pdf_path: Path = PDF_PATH,
    pages_dir: Path = PAGES_DIR,
    dpi: int = 200,
) -> List[PageOCR]:
    """Render each page of the scanned PDF to PNG and run Tesseract OCR, preserving page_number."""
    _configure_tesseract()
    pages_dir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(str(pdf_path))
    results: List[PageOCR] = []

    zoom = dpi / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)

    for idx, page in enumerate(doc, start=1):
        embedded_chars = len(page.get_text("text").strip())
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        img_path = pages_dir / f"page_{idx:02d}.png"
        pix.save(str(img_path))

        with Image.open(img_path) as img:
            raw_text = pytesseract.image_to_string(img, lang="eng")

        results.append(
            PageOCR(
                page_number=idx,
                image_path=img_path,
                raw_text=raw_text,
                embedded_pdf_chars=embedded_chars,
            )
        )

    doc.close()
    return results
