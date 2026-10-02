"""
Embedding abstraction for ASTRID.

Provides a unified interface so the rest of the system doesn't need to know
whether embeddings are coming from IBM watsonx.ai or a local model.

Two implementations:
    WatsonxEmbedder  — uses ibm-watsonx-ai SDK with ibm/slate-30m-english-rtrvr-v2
                       Used in production when WATSONX_API_KEY is present.

    LocalEmbedder    — uses sentence-transformers all-MiniLM-L6-v2 locally
                       Used in development/mock mode. No IBM credentials needed.
                       Produces 384-dim vectors vs 768-dim for Slate, so the
                       ChromaDB collection must be re-created if you switch models.

Factory:
    get_embedder(config) -> EmbedderInterface
    Returns WatsonxEmbedder if credentials are present, else LocalEmbedder.

Both models are retrieval-optimised and produce cosine-comparable vectors.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from backend.config import Settings

logger = logging.getLogger(__name__)


# ── Interface ─────────────────────────────────────────────────────────────────

class EmbedderInterface(ABC):
    """Common interface for all embedding backends."""

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of strings.

        Args:
            texts: Non-empty list of strings to embed.

        Returns:
            List of float vectors, one per input string.
        """

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Vector dimension produced by this embedder."""


# ── IBM watsonx.ai Embedder ───────────────────────────────────────────────────

class WatsonxEmbedder(EmbedderInterface):
    """Embeds text using IBM Slate via the watsonx.ai SDK.

    Model: ibm/slate-30m-english-rtrvr-v2
    Dimension: 768
    """

    _DIMENSION = 768

    def __init__(self, settings: Settings) -> None:
        from ibm_watsonx_ai import Credentials
        from ibm_watsonx_ai.foundation_models import Embeddings

        logger.info(
            "Initialising WatsonxEmbedder (model=%s)", settings.embedding_model_id
        )
        credentials = Credentials(
            url=settings.watsonx_url,
            api_key=settings.watsonx_api_key,
        )
        self._client = Embeddings(
            model_id=settings.embedding_model_id,
            credentials=credentials,
            project_id=settings.watsonx_project_id,
        )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self._client.embed_documents(texts)
        return response

    @property
    def dimension(self) -> int:
        return self._DIMENSION


# ── Local Embedder (sentence-transformers) ────────────────────────────────────

class LocalEmbedder(EmbedderInterface):
    """Embeds text locally using sentence-transformers all-MiniLM-L6-v2.

    Model: all-MiniLM-L6-v2
    Dimension: 384
    No IBM credentials required. Good for development and testing.

    NOTE: If you switch from LocalEmbedder to WatsonxEmbedder in production,
    you must delete data/chroma_db/ and re-run scripts/ingest.py --all --force
    because the vector dimensions differ (384 vs 768).
    """

    _MODEL_NAME = "all-MiniLM-L6-v2"
    _DIMENSION = 384

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        logger.info("Initialising LocalEmbedder (model=%s)", self._MODEL_NAME)
        self._model = SentenceTransformer(self._MODEL_NAME)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return vectors.tolist()

    @property
    def dimension(self) -> int:
        return self._DIMENSION


# ── Factory ───────────────────────────────────────────────────────────────────

def get_embedder(settings: Settings) -> EmbedderInterface:
    """Return the appropriate embedder based on available credentials.

    Returns WatsonxEmbedder if WATSONX_API_KEY and WATSONX_PROJECT_ID are set
    and MOCK_MODE is False. Otherwise returns LocalEmbedder.
    """
    if not settings.mock_mode and settings.has_watsonx_credentials:
        logger.info("Using WatsonxEmbedder (credentials present, MOCK_MODE=false)")
        return WatsonxEmbedder(settings)

    logger.info(
        "Using LocalEmbedder (mock_mode=%s, has_credentials=%s)",
        settings.mock_mode,
        settings.has_watsonx_credentials,
    )
    return LocalEmbedder()
