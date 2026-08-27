"""
Document ingestion CLI.

Processes a PDF through the full ingestion pipeline and writes chunks to:
  data/processed/<document_id>.jsonl  — one JSON object per line, one chunk per line

Usage:
    # Ingest a single document
    python scripts/ingest.py --doc data/raw/iss_crewsafety.pdf --title "ISS Crew Safety Handbook"

    # Ingest all PDFs in data/raw/ at once
    python scripts/ingest.py --all

    # Override chunk size (tokens) and overlap
    python scripts/ingest.py --doc data/raw/iss_crewsafety.pdf --title "ISS Crew Safety" --chunk-size 256 --overlap 32

Your teammate can drop any PDF into data/raw/ and run:
    python scripts/ingest.py --all
This will process every PDF in data/raw/ that doesn't already have a processed
JSONL file in data/processed/.

Each line in the output JSONL looks like:
{
  "text": "...",
  "chunk_id": "iss_crewsafety_p0004_c0002",
  "document_id": "iss_crewsafety",
  "document_title": "ISS Crew Safety Handbook",
  "page": 4,
  "chunk_index": 2,
  "section": "4.2 OXYGEN SYSTEMS",
  "char_count": 1843,
  "source_path": "data/raw/iss_crewsafety.pdf"
}
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Allow running as `python scripts/ingest.py` from the repo root
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.rag.ingestion.pdf_extractor import extract_pages
from backend.rag.ingestion.cleaner import clean_text, remove_repeated_headers_footers
from backend.rag.ingestion.chunker import chunk_text
from backend.rag.ingestion.metadata_builder import build_chunk_metadata, make_document_id
from backend.rag.embeddings.embedder import get_embedder
from backend.rag.vector_store.chroma_store import ChromaStore
from backend.config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

DATA_RAW = Path(__file__).parent.parent / "data" / "raw"
DATA_PROCESSED = Path(__file__).parent.parent / "data" / "processed"


def ingest_document(
    pdf_path: Path,
    title: str | None,
    chunk_size: int,
    overlap: int,
    force: bool = False,
    embedder=None,
    store: "ChromaStore | None" = None,
) -> int:
    """Run the full ingestion pipeline for one PDF.

    Steps: extract → clean → chunk → write JSONL → embed → upsert to ChromaDB.
    Returns the number of chunks written.
    """
    document_id = make_document_id(pdf_path)
    document_title = title or document_id.replace("_", " ").title()
    output_path = DATA_PROCESSED / f"{document_id}.jsonl"

    if output_path.exists() and not force:
        logger.info("SKIP  %s (already processed — use --force to re-ingest)", document_id)
        return 0

    # ── Step 1: Extract raw pages ──────────────────────────────────────────────
    logger.info("Extracting pages from %s ...", pdf_path.name)
    raw_pages = extract_pages(pdf_path)
    if not raw_pages:
        logger.warning("No extractable text found in %s — skipping.", pdf_path.name)
        return 0

    # ── Step 2: Clean each page ────────────────────────────────────────────────
    logger.info("Cleaning %d pages ...", len(raw_pages))
    page_texts = [clean_text(p["text"]) for p in raw_pages]
    page_texts = remove_repeated_headers_footers(page_texts, threshold=3)

    # ── Step 3: Chunk the full document text ───────────────────────────────────
    # We concatenate all page texts with a page marker so the chunker can
    # work across the full document while we track page boundaries.
    full_text_parts: list[tuple[int, str]] = []  # (page_number, text)
    for raw_page, cleaned in zip(raw_pages, page_texts):
        if cleaned.strip():
            full_text_parts.append((raw_page["page"], cleaned))

    # Build a combined text with page boundary markers
    combined_parts: list[tuple[int, int, int]] = []  # (page, char_start, char_end)
    combined_text = ""
    for page_num, text in full_text_parts:
        start = len(combined_text)
        combined_text += text + "\n\n"
        combined_parts.append((page_num, start, len(combined_text)))

    logger.info("Chunking %d characters (chunk_size=%d, overlap=%d) ...",
                len(combined_text), chunk_size, overlap)
    chunks = chunk_text(combined_text, chunk_size=chunk_size, overlap=overlap)

    if not chunks:
        logger.warning("No chunks produced for %s — skipping.", pdf_path.name)
        return 0

    # ── Step 4: Build metadata and write JSONL ─────────────────────────────────
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    def _page_for_char_offset(char_offset: int) -> int:
        """Find which page a character offset falls on."""
        for page_num, start, end in combined_parts:
            if start <= char_offset < end:
                return page_num
        return combined_parts[-1][0] if combined_parts else 1

    # ── Step 4: Build metadata and write JSONL ─────────────────────────────────
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    all_records: list[dict] = []
    with open(output_path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            page = _page_for_char_offset(chunk["char_start"])
            metadata = build_chunk_metadata(
                chunk_text=chunk["text"],
                chunk_index=chunk["chunk_index"],
                page=page,
                document_id=document_id,
                document_title=document_title,
                source_path=pdf_path,
            )
            record = {"text": chunk["text"], **metadata}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            all_records.append(record)

    written = len(all_records)
    logger.info("JSONL  %s → %s  (%d chunks)", pdf_path.name, output_path.name, written)

    # ── Step 5: Embed and upsert to ChromaDB ───────────────────────────────────
    if embedder is not None and store is not None:
        batch_size = 32
        logger.info("Embedding %d chunks in batches of %d ...", written, batch_size)
        for i in range(0, written, batch_size):
            batch = all_records[i : i + batch_size]
            texts = [r["text"] for r in batch]
            vectors = embedder.embed_texts(texts)
            store.upsert_chunks(batch, vectors)
            logger.info(
                "  Embedded batch %d/%d (%d chunks)",
                i // batch_size + 1,
                (written + batch_size - 1) // batch_size,
                len(batch),
            )
        logger.info("DONE  %s — embedded and upserted to ChromaDB", pdf_path.name)
    else:
        logger.info(
            "DONE  %s — JSONL written (skipping embedding: no embedder/store provided)",
            pdf_path.name,
        )

    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest PDF documents into the ASTRID knowledge base.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--doc",
        type=Path,
        help="Path to a single PDF file to ingest.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default=None,
        help="Human-readable document title (used in citations). "
             "Defaults to a titlecased version of the filename.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Ingest all PDFs in data/raw/ that haven't been processed yet.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-ingest even if a processed JSONL already exists.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=512,
        help="Target chunk size in tokens (default: 512).",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=64,
        help="Chunk overlap in tokens (default: 64).",
    )

    args = parser.parse_args()

    if not args.doc and not args.all:
        parser.error("Specify --doc <path> to ingest one file, or --all to ingest everything in data/raw/.")

    docs_to_process: list[tuple[Path, str | None]] = []

    if args.doc:
        docs_to_process.append((args.doc, args.title))

    if args.all:
        pdfs = sorted(DATA_RAW.glob("*.pdf"))
        if not pdfs:
            logger.warning("No PDFs found in %s. Run scripts/download_nasa_docs.py first.", DATA_RAW)
            sys.exit(0)
        for pdf in pdfs:
            docs_to_process.append((pdf, None))

    # Initialise embedder and ChromaDB store once, shared across all documents
    embedder = get_embedder(settings)
    store = ChromaStore(
        db_path=settings.chroma_db_path,
        embedding_dimension=embedder.dimension,
    )
    logger.info(
        "Embedder: %s (dim=%d) | ChromaDB: %s (existing chunks: %d)",
        type(embedder).__name__,
        embedder.dimension,
        settings.chroma_db_path,
        store.count(),
    )

    total_chunks = 0
    for pdf_path, title in docs_to_process:
        total_chunks += ingest_document(
            pdf_path=pdf_path,
            title=title,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            force=args.force,
            embedder=embedder,
            store=store,
        )

    logger.info(
        "Ingestion complete. Chunks written: %d | ChromaDB total: %d",
        total_chunks,
        store.count(),
    )


if __name__ == "__main__":
    main()
