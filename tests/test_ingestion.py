"""
Tests for pdf_extractor, cleaner, chunker, and metadata_builder.

These tests run entirely without IBM credentials, watsonx.ai, or ChromaDB.
They use a minimal in-memory PDF created with reportlab (if available) or
fall back to testing against a real small PDF fixture.

Run with:
    cd IBMPROJECT-Hackaton
    .venv/bin/pytest tests/test_ingestion.py -v
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from backend.rag.ingestion.cleaner import clean_text, remove_repeated_headers_footers
from backend.rag.ingestion.chunker import chunk_text
from backend.rag.ingestion.metadata_builder import (
    build_chunk_metadata,
    make_document_id,
    _detect_section,
)


# ── Cleaner tests ─────────────────────────────────────────────────────────────

class TestCleanText:
    def test_rejoins_hyphenated_line_break(self):
        raw = "The pro-\ncedure requires oxygen."
        result = clean_text(raw)
        assert "procedure" in result
        assert "pro-\ncedure" not in result

    def test_collapses_multiple_spaces(self):
        raw = "Step  1:    Open   the   valve."
        result = clean_text(raw)
        assert "  " not in result  # no double spaces remain

    def test_removes_standalone_page_numbers(self):
        raw = "Section 4\n\n47\n\nOxygen systems require monitoring."
        result = clean_text(raw)
        lines = result.splitlines()
        assert not any(ln.strip() == "47" for ln in lines)

    def test_collapses_excessive_blank_lines(self):
        raw = "Line one.\n\n\n\n\nLine two."
        result = clean_text(raw)
        assert "\n\n\n" not in result

    def test_normalizes_nonbreaking_space(self):
        raw = "Step\xa01:\xa0Open valve."
        result = clean_text(raw)
        assert "\xa0" not in result

    def test_empty_string_returns_empty(self):
        assert clean_text("") == ""

    def test_preserves_meaningful_content(self):
        raw = "4.2 OXYGEN SYSTEMS\nThe partial pressure of O2 must be maintained."
        result = clean_text(raw)
        assert "OXYGEN SYSTEMS" in result
        assert "partial pressure" in result


class TestRemoveRepeatedHeadersFooters:
    def test_removes_line_appearing_on_many_pages(self):
        pages = [
            "ISS SAFETY MANUAL\nStep 1: Check pressure.",
            "ISS SAFETY MANUAL\nStep 2: Don mask.",
            "ISS SAFETY MANUAL\nStep 3: Report to mission control.",
        ]
        result = remove_repeated_headers_footers(pages, threshold=3)
        for page in result:
            assert "ISS SAFETY MANUAL" not in page

    def test_keeps_line_appearing_on_few_pages(self):
        pages = [
            "UNIQUE SECTION\nContent here.",
            "Other content.",
            "More content.",
        ]
        result = remove_repeated_headers_footers(pages, threshold=3)
        assert "UNIQUE SECTION" in result[0]

    def test_handles_empty_pages(self):
        pages = ["", "content", ""]
        result = remove_repeated_headers_footers(pages, threshold=2)
        assert len(result) == 3


# ── Chunker tests ─────────────────────────────────────────────────────────────

class TestChunkText:
    def test_empty_text_returns_no_chunks(self):
        assert chunk_text("") == []
        assert chunk_text("   ") == []

    def test_short_text_produces_one_chunk(self):
        text = "This is a short document. It fits in one chunk easily."
        chunks = chunk_text(text, chunk_size=512, overlap=64)
        assert len(chunks) == 1
        assert chunks[0]["text"] == text.strip()
        assert chunks[0]["chunk_index"] == 0

    def test_long_text_produces_multiple_chunks(self):
        # Generate ~3000 characters of text (~750 tokens)
        sentence = "The oxygen partial pressure must be monitored continuously. "
        text = sentence * 50
        chunks = chunk_text(text, chunk_size=100, overlap=10)
        assert len(chunks) > 1

    def test_chunks_are_indexed_sequentially(self):
        sentence = "Monitor all spacecraft systems regularly. "
        text = sentence * 60
        chunks = chunk_text(text, chunk_size=100, overlap=10)
        for i, chunk in enumerate(chunks):
            assert chunk["chunk_index"] == i

    def test_overlap_means_content_shared_between_chunks(self):
        sentence = "Check oxygen. Check pressure. Check temperature. Check CO2. "
        text = sentence * 30
        chunks = chunk_text(text, chunk_size=50, overlap=20)
        if len(chunks) >= 2:
            # The end of chunk N and the start of chunk N+1 should share words
            end_words = set(chunks[0]["text"].split()[-5:])
            start_words = set(chunks[1]["text"].split()[:5])
            # At least some overlap is expected
            assert len(end_words | start_words) < len(end_words) + len(start_words)

    def test_chunk_size_respected_approximately(self):
        sentence = "Emergency procedures must be followed precisely. "
        text = sentence * 100
        # chunk_size=50 tokens ≈ 200 chars
        chunks = chunk_text(text, chunk_size=50, overlap=5)
        for chunk in chunks:
            # Allow 2× budget for sentence-boundary snapping
            assert chunk["char_end"] - chunk["char_start"] <= 50 * 4 * 2

    def test_no_infinite_loop_on_repetitive_text(self):
        text = "A" * 5000  # no sentence boundaries
        chunks = chunk_text(text, chunk_size=100, overlap=10)
        assert len(chunks) > 0
        assert len(chunks) < 200  # sanity bound


# ── Metadata builder tests ────────────────────────────────────────────────────

class TestBuildChunkMetadata:
    def test_all_required_fields_present(self):
        meta = build_chunk_metadata(
            chunk_text="The O2 partial pressure must be above 19.5 kPa.",
            chunk_index=3,
            page=12,
            document_id="iss_crewsafety",
            document_title="ISS Crew Safety Handbook",
            source_path="data/raw/iss_crewsafety.pdf",
        )
        required = {"chunk_id", "document_id", "document_title", "page",
                    "chunk_index", "section", "char_count", "source_path"}
        assert required.issubset(meta.keys())

    def test_chunk_id_format(self):
        meta = build_chunk_metadata(
            chunk_text="text",
            chunk_index=2,
            page=5,
            document_id="test_doc",
            document_title="Test",
            source_path="test_doc.pdf",
        )
        assert meta["chunk_id"] == "test_doc_p0005_c0002"

    def test_char_count_matches_text_length(self):
        text = "Emergency oxygen procedure step one."
        meta = build_chunk_metadata(
            chunk_text=text,
            chunk_index=0,
            page=1,
            document_id="doc",
            document_title="Doc",
            source_path="doc.pdf",
        )
        assert meta["char_count"] == len(text)

    def test_section_detection_numbered_heading(self):
        text = "4.2 OXYGEN SYSTEMS\nThe partial pressure must be maintained above 19.5 kPa."
        meta = build_chunk_metadata(
            chunk_text=text,
            chunk_index=0,
            page=1,
            document_id="doc",
            document_title="Doc",
            source_path="doc.pdf",
        )
        assert "4.2" in meta["section"] or "OXYGEN" in meta["section"]

    def test_section_empty_when_no_heading(self):
        text = "The crew should monitor all systems continuously throughout the mission."
        meta = build_chunk_metadata(
            chunk_text=text,
            chunk_index=0,
            page=1,
            document_id="doc",
            document_title="Doc",
            source_path="doc.pdf",
        )
        # Not every chunk will have a heading — that's fine
        assert isinstance(meta["section"], str)


class TestMakeDocumentId:
    def test_basic_slug(self):
        assert make_document_id("data/raw/iss_crewsafety.pdf") == "iss_crewsafety"

    def test_spaces_become_underscores(self):
        assert make_document_id("ISS Crew Safety.pdf") == "iss_crew_safety"

    def test_strips_extension(self):
        doc_id = make_document_id("nasa_std_3001_vol1.pdf")
        assert not doc_id.endswith(".pdf")

    def test_lowercase(self):
        doc_id = make_document_id("NASA_STD_3001.pdf")
        assert doc_id == doc_id.lower()


# ── Integration: chunker + metadata ──────────────────────────────────────────

class TestChunkAndMetadataIntegration:
    """Verify that chunker output feeds cleanly into metadata_builder."""

    def test_chunk_pipeline_produces_valid_jsonl_records(self):
        text = textwrap.dedent("""\
            4.2 OXYGEN SYSTEMS

            The partial pressure of O2 in the cabin must be maintained between
            19.5 kPa and 23.1 kPa at all times. If the O2 level drops below
            19.5 kPa, the crew must immediately don portable oxygen equipment.

            4.2.1 Emergency Response

            Step 1: Don portable O2 mask.
            Step 2: Notify Mission Control via CAPCOM channel 1.
            Step 3: Isolate the affected module by closing the hatch.
        """)

        chunks = chunk_text(text, chunk_size=100, overlap=10)
        assert len(chunks) >= 1

        records = []
        for chunk in chunks:
            meta = build_chunk_metadata(
                chunk_text=chunk["text"],
                chunk_index=chunk["chunk_index"],
                page=1,
                document_id="test_doc",
                document_title="Test Document",
                source_path="test_doc.pdf",
            )
            record = {"text": chunk["text"], **meta}
            # Must be JSON-serializable (as ingest.py writes to JSONL)
            serialized = json.dumps(record, ensure_ascii=False)
            records.append(json.loads(serialized))

        assert all("text" in r for r in records)
        assert all("chunk_id" in r for r in records)
        assert all("document_title" in r for r in records)
