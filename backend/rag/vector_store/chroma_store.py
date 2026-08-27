"""
ChromaDB vector store wrapper for ASTRID.

Provides a clean interface over ChromaDB's persistent local store so the rest
of the system can upsert chunks and run similarity queries without knowing
ChromaDB internals.

Collection schema (metadata stored per chunk):
    chunk_id        str   — unique ID: "{doc_id}_p{page}_c{chunk_index}"
    document_id     str   — slugified filename, e.g. "iss_crewsafety"
    document_title  str   — human-readable title for citations
    page            int   — source page number
    chunk_index     int   — 0-based index within the document
    section         str   — detected section heading, or "" if none
    char_count      int   — character count of the chunk text
    source_path     str   — original PDF path

IMPORTANT: ChromaDB metadata values must be str, int, float, or bool.
           None values are converted to "" or 0 before storage.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TypedDict

import chromadb
from chromadb.config import Settings as ChromaSettings

logger = logging.getLogger(__name__)

# Name of the ChromaDB collection — changing this requires re-ingestion
COLLECTION_NAME = "astrid_knowledge_base"


class QueryResult(TypedDict):
    text: str
    score: float          # cosine similarity (0–1; higher = more relevant)
    chunk_id: str
    document_id: str
    document_title: str
    page: int
    chunk_index: int
    section: str
    char_count: int
    source_path: str


class ChromaStore:
    """Persistent ChromaDB vector store.

    Usage:
        store = ChromaStore("./data/chroma_db", embedding_dimension=384)
        store.upsert_chunks(chunks, embeddings)
        results = store.query(query_embedding, top_k=5)
    """

    def __init__(self, db_path: str | Path, embedding_dimension: int) -> None:
        self._db_path = Path(db_path)
        self._db_path.mkdir(parents=True, exist_ok=True)
        self._dimension = embedding_dimension

        self._client = chromadb.PersistentClient(
            path=str(self._db_path),
            settings=ChromaSettings(anonymized_telemetry=False),
        )

        # Get or create the collection — no embedding function since we
        # provide pre-computed vectors directly.
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},  # cosine similarity
        )
        logger.info(
            "ChromaStore ready — collection=%s, count=%d, db=%s",
            COLLECTION_NAME,
            self._collection.count(),
            self._db_path,
        )

    # ── Write ─────────────────────────────────────────────────────────────────

    def upsert_chunks(
        self,
        chunks: list[dict],
        embeddings: list[list[float]],
    ) -> None:
        """Upsert chunks with their precomputed embeddings.

        Uses upsert (not add) so re-ingesting a document is safe — it will
        update existing chunks rather than duplicate them.

        Args:
            chunks:     List of chunk dicts from metadata_builder.
                        Each must have 'text' and all metadata fields.
            embeddings: Parallel list of embedding vectors.
        """
        if not chunks:
            return

        ids = [c["chunk_id"] for c in chunks]
        documents = [c["text"] for c in chunks]
        metadatas = [_sanitize_metadata(c) for c in chunks]

        self._collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        logger.debug("Upserted %d chunks", len(chunks))

    # ── Read ──────────────────────────────────────────────────────────────────

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 10,
        where: dict | None = None,
    ) -> list[QueryResult]:
        """Run a similarity search against the collection.

        Args:
            query_embedding: Pre-computed query vector.
            top_k:           Number of results to return.
            where:           Optional ChromaDB metadata filter dict.
                             e.g. {"document_id": "iss_crewsafety"}

        Returns:
            List of QueryResult dicts sorted by score descending (most
            relevant first). Score is cosine similarity (0–1).
        """
        count = self._collection.count()
        if count == 0:
            logger.warning("ChromaDB collection is empty — run scripts/ingest.py first")
            return []

        # Don't request more results than what's in the collection
        k = min(top_k, count)

        kwargs: dict = dict(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        if where:
            kwargs["where"] = where

        raw = self._collection.query(**kwargs)

        results: list[QueryResult] = []
        for doc, meta, dist in zip(
            raw["documents"][0],
            raw["metadatas"][0],
            raw["distances"][0],
        ):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score 0–1
            score = max(0.0, 1.0 - (dist / 2.0))

            results.append(
                QueryResult(
                    text=doc,
                    score=round(score, 4),
                    chunk_id=meta.get("chunk_id", ""),
                    document_id=meta.get("document_id", ""),
                    document_title=meta.get("document_title", ""),
                    page=int(meta.get("page", 0)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    section=meta.get("section", ""),
                    char_count=int(meta.get("char_count", 0)),
                    source_path=meta.get("source_path", ""),
                )
            )

        return results

    def count(self) -> int:
        """Return the number of chunks currently stored."""
        return self._collection.count()

    def delete_document(self, document_id: str) -> None:
        """Remove all chunks for a given document_id.

        Useful when re-ingesting a single updated document.
        """
        self._collection.delete(where={"document_id": document_id})
        logger.info("Deleted all chunks for document_id=%s", document_id)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _sanitize_metadata(chunk: dict) -> dict:
    """Convert chunk dict to ChromaDB-safe metadata.

    ChromaDB only accepts str, int, float, bool for metadata values.
    None values and missing keys are replaced with safe defaults.
    The 'text' key is excluded (stored as the document, not metadata).
    """
    skip_keys = {"text"}
    result: dict = {}
    for key, value in chunk.items():
        if key in skip_keys:
            continue
        if value is None:
            result[key] = "" if key in ("section", "source_path", "document_title") else 0
        elif isinstance(value, (str, int, float, bool)):
            result[key] = value
        else:
            result[key] = str(value)
    return result
