"""
Text cleaner for raw PDF-extracted pages.

Fixes common artifacts introduced by PDF-to-text extraction:
  - Hyphenated line breaks ("proce-\ndure" → "procedure")
  - Excessive whitespace and blank lines
  - Repeated running headers/footers (same short line appearing on many pages)
  - Non-breaking spaces and other Unicode whitespace

This runs after pdf_extractor and before chunker.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter


def clean_text(text: str) -> str:
    """Clean a single page's extracted text.

    Steps applied in order:
    1. Normalize Unicode (NFKC) — converts non-breaking spaces, ligatures, etc.
    2. Re-join hyphenated line breaks
    3. Collapse runs of whitespace within lines
    4. Remove lines that are purely numeric (page numbers)
    5. Collapse multiple blank lines into one
    6. Strip leading/trailing whitespace

    Args:
        text: Raw text from one PDF page.

    Returns:
        Cleaned text string.
    """
    # 1. Unicode normalization — handles \xa0, ligatures like ﬁ→fi, etc.
    text = unicodedata.normalize("NFKC", text)

    # 2. Re-join soft-hyphenated line breaks: "proce-\ndure" → "procedure"
    text = re.sub(r"-\n(\S)", r"\1", text)

    # 3. Collapse mid-line whitespace runs (tabs, multiple spaces)
    text = re.sub(r"[ \t]+", " ", text)

    # 4. Remove lines that are only digits or only a few chars (page numbers, folio)
    lines = text.splitlines()
    lines = [ln for ln in lines if not re.fullmatch(r"\s*\d{1,4}\s*", ln)]

    # 5. Collapse 3+ consecutive blank lines into two
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def remove_repeated_headers_footers(pages_text: list[str], threshold: int = 3) -> list[str]:
    """Remove lines that appear identically across many pages (headers/footers).

    NASA documents often repeat the document number, title, and revision on
    every page. These add noise to chunks without adding retrieval value.

    Args:
        pages_text: List of cleaned text strings, one per page.
        threshold:  A line appearing on this many pages or more is treated as
                    a header/footer and removed from all pages.

    Returns:
        List of text strings with repeated lines stripped.
    """
    # Count how many pages each non-empty line appears on
    line_page_count: Counter[str] = Counter()
    for text in pages_text:
        # Use a set so a line repeated within one page isn't double-counted
        for line in set(text.splitlines()):
            stripped = line.strip()
            if stripped:
                line_page_count[stripped] += 1

    repeated = {line for line, count in line_page_count.items() if count >= threshold}

    if repeated:
        cleaned = []
        for text in pages_text:
            lines = [ln for ln in text.splitlines() if ln.strip() not in repeated]
            cleaned.append("\n".join(lines))
        return cleaned

    return pages_text
