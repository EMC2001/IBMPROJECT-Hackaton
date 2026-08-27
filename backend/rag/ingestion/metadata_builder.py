"""
Metadata builder for document chunks.

Assembles the metadata dict attached to every chunk before it is stored in
ChromaDB. Metadata is what makes citations possible — every retrieved chunk
carries enough information to tell the user exactly where the text came from.

Metadata fields per chunk:
    chunk_id        Unique ID: "{doc_id}_p{page}_c{chunk_index}"
    document_id     Slugified filename, e.g. "iss_crewsafety"
    document_title  Human-readable title passed at ingestion time
    page            Page number the chunk starts on (best-effort for multi-page chunks)
    chunk_index     0-based chunk index within the document
    section         Best-effort detected section heading (may be empty string)
    char_count      Number of characters in the chunk
    source_path     Original PDF file path

Your teammate can add new documents by running:
    python scripts/ingest.py --doc data/raw/their_doc.pdf --title "Their Doc Title"
No changes to this file are needed.
"""

from __future__ import annotations

import re
from pathlib import Path


# Section heading patterns found in NASA/ISS documents:
#   "4.2 OXYGEN SYSTEMS"  /  "Section 3 — Emergency Procedures"  /  "A. INTRODUCTION"
_HEADING_PATTERNS = [
    re.compile(r"^(\d+(?:\.\d+)*)\s+([A-Z][A-Z0-9 /\-–—]{3,})$", re.MULTILINE),
    re.compile(r"^(Section\s+\d+(?:\.\d+)*)[^\n]*$", re.MULTILINE | re.IGNORECASE),
    re.compile(r"^([A-Z][A-Z0-9 /\-–—]{4,})$", re.MULTILINE),
]


def _slugify(name: str) -> str:
    """Convert a filename or title to a safe lowercase slug."""
    name = Path(name).stem  # strip extension if present
    name = name.lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return name.strip("_")


def _detect_section(text: str) -> str:
    """Return the first detected section heading in the chunk text, or ''."""
    for pattern in _HEADING_PATTERNS:
        match = pattern.search(text)
        if match:
            heading = match.group(0).strip()
            # Reject headings that are suspiciously long (likely a full sentence)
            if len(heading) <= 120:
                return heading
    return ""


def build_chunk_metadata(
    chunk_text: str,
    chunk_index: int,
    page: int,
    document_id: str,
    document_title: str,
    source_path: str | Path,
) -> dict:
    """Build the metadata dict for a single chunk.

    Args:
        chunk_text:     The text content of this chunk.
        chunk_index:    0-based index within the document.
        page:           Page number this chunk comes from.
        document_id:    Slugified document identifier.
        document_title: Human-readable document title.
        source_path:    Path to the original PDF.

    Returns:
        Metadata dict suitable for storing in ChromaDB.
    """
    chunk_id = f"{document_id}_p{page:04d}_c{chunk_index:04d}"
    section = _detect_section(chunk_text)

    return {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "document_title": document_title,
        "page": page,
        "chunk_index": chunk_index,
        "section": section,
        "char_count": len(chunk_text),
        "source_path": str(source_path),
    }


def make_document_id(source_path: str | Path) -> str:
    """Derive a stable document_id slug from a file path."""
    return _slugify(Path(source_path).name)
