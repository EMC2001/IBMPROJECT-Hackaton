"""
Sliding-window text chunker.

Splits a document's cleaned text into overlapping chunks suitable for embedding.
Chunk boundaries are placed at sentence endings where possible to avoid
cutting a procedure step in half.

Design decisions:
  - Default chunk_size=512 tokens (approximated as ~4 chars/token → ~2048 chars).
    This matches the context window sweet-spot for IBM Slate embedding models.
  - Default overlap=64 tokens (~256 chars) ensures a procedure step that starts
    near the end of one chunk also appears at the start of the next.
  - Sentence-boundary splitting: we prefer to break at ". ", ".\n", "! ", "? "
    rather than mid-sentence.

Your teammate can call chunk_text() directly with their own chunk_size if their
documents benefit from larger or smaller chunks.
"""

from __future__ import annotations

import re
from typing import TypedDict


# Approximation: 1 token ≈ 4 characters (conservative for technical English)
CHARS_PER_TOKEN = 4


class TextChunk(TypedDict):
    text: str           # chunk content
    char_start: int     # character offset within the full document text
    char_end: int       # character offset end
    chunk_index: int    # 0-based index within the document


def chunk_text(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
) -> list[TextChunk]:
    """Split text into overlapping chunks.

    Args:
        text:       Full document text (all pages concatenated).
        chunk_size: Target chunk size in tokens.
        overlap:    Overlap between adjacent chunks in tokens.

    Returns:
        List of TextChunk dicts.
    """
    if not text.strip():
        return []

    max_chars = chunk_size * CHARS_PER_TOKEN
    overlap_chars = overlap * CHARS_PER_TOKEN

    # Sentence boundary pattern — prefer to break after these
    sentence_end = re.compile(r'(?<=[.!?])\s+')

    chunks: list[TextChunk] = []
    start = 0
    chunk_index = 0

    while start < len(text):
        end = min(start + max_chars, len(text))

        # If we're not at the end, try to snap to a sentence boundary
        if end < len(text):
            # Search backward from `end` for the nearest sentence boundary
            search_region = text[start:end]
            matches = list(sentence_end.finditer(search_region))
            if matches:
                # Use the last sentence boundary in the window
                snap = matches[-1].start() + 1  # +1 to include the punctuation
                end = start + snap

        chunk_text_str = text[start:end].strip()

        if chunk_text_str:
            chunks.append(
                TextChunk(
                    text=chunk_text_str,
                    char_start=start,
                    char_end=end,
                    chunk_index=chunk_index,
                )
            )
            chunk_index += 1

        # Advance start, stepping back by overlap so the next chunk overlaps
        next_start = end - overlap_chars
        if next_start <= start:
            # Safety: always advance at least one character to prevent infinite loop
            next_start = start + max(1, max_chars // 2)

        start = next_start

    return chunks
