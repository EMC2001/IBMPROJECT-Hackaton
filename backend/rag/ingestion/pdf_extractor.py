"""
PDF text extractor using pdfplumber.

Extracts text page-by-page, preserving page numbers and basic structure.
Returns a list of RawPage dicts — one per page that has extractable text.

Usage:
    from backend.rag.ingestion.pdf_extractor import extract_pages
    pages = extract_pages("data/raw/iss_crewsafety.pdf")
    # pages = [{"page": 1, "text": "...", "char_count": 512}, ...]

Your teammate can add new PDFs to data/raw/ and run scripts/ingest.py on them —
no changes to this file are needed.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TypedDict

import pdfplumber

logger = logging.getLogger(__name__)


class RawPage(TypedDict):
    page: int           # 1-based page number
    text: str           # extracted text for this page
    char_count: int     # number of characters (useful for QA)


def extract_pages(pdf_path: str | Path) -> list[RawPage]:
    """Extract text from every page of a PDF.

    Pages with no extractable text (e.g. scanned images) are skipped with
    a warning log rather than crashing — some NASA PDFs have image-only pages.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        List of RawPage dicts, one per page with extractable text.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages: list[RawPage] = []

    with pdfplumber.open(pdf_path) as pdf:
        total = len(pdf.pages)
        logger.info("Extracting %s (%d pages)", pdf_path.name, total)

        for i, page in enumerate(pdf.pages, start=1):
            try:
                text = page.extract_text(x_tolerance=2, y_tolerance=2) or ""
            except Exception as exc:
                logger.warning("Page %d/%d extraction error: %s", i, total, exc)
                text = ""

            if not text.strip():
                logger.debug("Page %d/%d: no extractable text, skipping", i, total)
                continue

            pages.append(
                RawPage(
                    page=i,
                    text=text,
                    char_count=len(text),
                )
            )

    logger.info(
        "Extracted %d/%d pages with text from %s",
        len(pages),
        total,
        pdf_path.name,
    )
    return pages
