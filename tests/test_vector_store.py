"""
Phase 3 smoke tests — embedder and ChromaDB vector store.

These tests run without IBM credentials (LocalEmbedder only).
They use a temporary in-memory ChromaDB so they don't touch the real data.

Run with:
    cd IBMPROJECT-Hackaton
    .venv/bin/pytest tests/test_vector_store.py -v
"""

from __future__ import annotations

import os
import tempfile

import pytest

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from backend.rag.embeddings.embedder import LocalEmbedder
from backend.rag.vector_store.chroma_store import ChromaStore


@pytest.fixture(scope="module")
def embedder():
    return LocalEmbedder()


@pytest.fixture
def tmp_store(embedder, tmp_path):
    """Isolated ChromaDB in a temp dir — discarded after each test."""
    return ChromaStore(db_path=str(tmp_path / "test_chroma"), embedding_dimension=embedder.dimension)


# ── Embedder tests ────────────────────────────────────────────────────────────

class TestLocalEmbedder:
    def test_dimension_is_384(self, embedder):
        assert embedder.dimension == 384

    def test_embed_single_text(self, embedder):
        vectors = embedder.embed_texts(["oxygen pressure dropped"])
        assert len(vectors) == 1
        assert len(vectors[0]) == 384

    def test_embed_multiple_texts(self, embedder):
        texts = ["oxygen systems", "CO2 scrubber", "pressure nominal"]
        vectors = embedder.embed_texts(texts)
        assert len(vectors) == 3
        assert all(len(v) == 384 for v in vectors)

    def test_empty_list_returns_empty(self, embedder):
        assert embedder.embed_texts([]) == []

    def test_vectors_are_normalized(self, embedder):
        import math
        vec = embedder.embed_texts(["test sentence"])[0]
        magnitude = math.sqrt(sum(x * x for x in vec))
        assert abs(magnitude - 1.0) < 0.01  # normalized vectors have magnitude ≈ 1

    def test_similar_texts_have_higher_score_than_dissimilar(self, embedder):
        """Semantic similarity test — the core RAG assumption."""
        q = embedder.embed_texts(["oxygen level emergency"])[0]
        similar = embedder.embed_texts(["O2 partial pressure drop"])[0]
        dissimilar = embedder.embed_texts(["crew meal preparation schedule"])[0]

        def cosine(a, b):
            dot = sum(x * y for x, y in zip(a, b))
            return dot  # already normalized, so dot = cosine

        assert cosine(q, similar) > cosine(q, dissimilar)


# ── ChromaStore tests ─────────────────────────────────────────────────────────

class TestChromaStore:
    def _make_chunks(self, embedder, texts: list[str], doc_id: str = "test_doc") -> tuple[list[dict], list[list[float]]]:
        chunks = [
            {
                "text": text,
                "chunk_id": f"{doc_id}_p0001_c{i:04d}",
                "document_id": doc_id,
                "document_title": "Test Document",
                "page": 1,
                "chunk_index": i,
                "section": "",
                "char_count": len(text),
                "source_path": f"data/raw/{doc_id}.pdf",
            }
            for i, text in enumerate(texts)
        ]
        vectors = embedder.embed_texts(texts)
        return chunks, vectors

    def test_empty_store_has_count_zero(self, tmp_store):
        assert tmp_store.count() == 0

    def test_upsert_increases_count(self, tmp_store, embedder):
        chunks, vectors = self._make_chunks(embedder, ["text one", "text two", "text three"])
        tmp_store.upsert_chunks(chunks, vectors)
        assert tmp_store.count() == 3

    def test_upsert_is_idempotent(self, tmp_store, embedder):
        chunks, vectors = self._make_chunks(embedder, ["idempotent text"])
        tmp_store.upsert_chunks(chunks, vectors)
        tmp_store.upsert_chunks(chunks, vectors)  # second upsert same IDs
        assert tmp_store.count() == 1  # not 2

    def test_query_returns_closest_chunk(self, tmp_store, embedder):
        texts = [
            "oxygen partial pressure must be maintained above 19.5 kPa",
            "crew meal preparation and food storage requirements",
            "radiation shielding materials for deep space missions",
        ]
        chunks, vectors = self._make_chunks(embedder, texts)
        tmp_store.upsert_chunks(chunks, vectors)

        query = "O2 pressure emergency threshold"
        q_vec = embedder.embed_texts([query])[0]
        results = tmp_store.query(q_vec, top_k=3)

        assert len(results) == 3
        # The oxygen chunk should be ranked first
        assert "oxygen" in results[0]["text"].lower() or "kPa" in results[0]["text"]

    def test_query_scores_are_between_0_and_1(self, tmp_store, embedder):
        chunks, vectors = self._make_chunks(embedder, ["some spacecraft text"])
        tmp_store.upsert_chunks(chunks, vectors)
        q_vec = embedder.embed_texts(["spacecraft"])[0]
        results = tmp_store.query(q_vec, top_k=1)
        assert 0.0 <= results[0]["score"] <= 1.0

    def test_query_returns_all_required_fields(self, tmp_store, embedder):
        chunks, vectors = self._make_chunks(embedder, ["habitat pressure systems"])
        tmp_store.upsert_chunks(chunks, vectors)
        q_vec = embedder.embed_texts(["pressure"])[0]
        results = tmp_store.query(q_vec, top_k=1)
        result = results[0]
        required = {"text", "score", "chunk_id", "document_id", "document_title",
                    "page", "chunk_index", "section", "char_count", "source_path"}
        assert required.issubset(result.keys())

    def test_query_empty_store_returns_empty(self, tmp_store, embedder):
        q_vec = embedder.embed_texts(["anything"])[0]
        results = tmp_store.query(q_vec, top_k=5)
        assert results == []

    def test_delete_document_removes_its_chunks(self, tmp_store, embedder):
        chunks_a, vecs_a = self._make_chunks(embedder, ["doc A text one", "doc A text two"], doc_id="doc_a")
        chunks_b, vecs_b = self._make_chunks(embedder, ["doc B text one"], doc_id="doc_b")
        tmp_store.upsert_chunks(chunks_a, vecs_a)
        tmp_store.upsert_chunks(chunks_b, vecs_b)
        assert tmp_store.count() == 3

        tmp_store.delete_document("doc_a")
        assert tmp_store.count() == 1

    def test_semantic_variation_retrieval(self, tmp_store, embedder):
        """Core ASTRID requirement: 'losing oxygen' retrieves 'O2 partial pressure' chunk."""
        texts = [
            "decreased cabin O2 partial pressure requires immediate crew action",
            "fire suppression system activation procedure",
            "water recovery system maintenance schedule",
        ]
        chunks, vectors = self._make_chunks(embedder, texts)
        tmp_store.upsert_chunks(chunks, vectors)

        # Vocabulary mismatch: user says "losing oxygen", doc says "O2 partial pressure"
        q_vec = embedder.embed_texts(["we are losing oxygen"])[0]
        results = tmp_store.query(q_vec, top_k=3)

        # The O2 pressure chunk must be the top result
        assert "O2" in results[0]["text"] or "oxygen" in results[0]["text"].lower()
        assert results[0]["score"] > results[1]["score"]
