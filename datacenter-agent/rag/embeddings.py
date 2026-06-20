"""
Gemini Embedding Wrapper — provides text embedding via shared GeminiClient
for use with ChromaDB.

Uses GeminiClient via composition (no independent API key configuration).
"""

import asyncio
from typing import List, Optional

from rag.base import BaseEmbedder


class GeminiEmbedder(BaseEmbedder):
    """
    Wraps GeminiClient's embedding methods for use as a standalone embedder.
    Implements BaseEmbedder ABC for pluggable embedding backends.

    Usage:
        client = GeminiClient()
        embedder = GeminiEmbedder(client)
        vectors = await embedder.embed(["text1", "text2"])
    """

    def __init__(self, gemini_client=None):
        """
        Args:
            gemini_client: A GeminiClient instance. If None, embeddings
                           will be unavailable (returns zero vectors).
        """
        self._client = gemini_client

    @property
    def is_available(self) -> bool:
        return self._client is not None and self._client.is_available

    async def embed(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of texts into vectors (async)."""
        if not self.is_available:
            raise RuntimeError("Gemini embedder not available")
        return await self._client.embed(texts)

    async def embed_query(self, text: str) -> List[float]:
        """Embed a single query text (async)."""
        if not self.is_available:
            raise RuntimeError("Gemini embedder not available")
        return await self._client.embed_query(text)

    def embed_sync(self, texts: List[str]) -> List[List[float]]:
        """
        Synchronous embedding — used by ChromaDB's embedding function adapter.
        Delegates to GeminiClient.embed_sync().
        """
        if not self.is_available:
            raise RuntimeError("Gemini embedder not available")
        return self._client.embed_sync(texts)


class GeminiChromaEmbeddingFunction:
    """
    Adapter that implements the ChromaDB EmbeddingFunction interface
    using GeminiEmbedder's synchronous path.

    ChromaDB calls __call__ synchronously, so this uses the sync API.
    Provides fallback to ChromaDB default embeddings if Gemini is unavailable.
    """

    def __init__(self, embedder: Optional[GeminiEmbedder] = None):
        self._embedder = embedder
        from chromadb.utils import embedding_functions
        # Fallback to local sentence-transformers (Chroma default)
        self._fallback = embedding_functions.DefaultEmbeddingFunction()

    def __call__(self, input: List[str]) -> List[List[float]]:
        """ChromaDB calls this to embed documents and queries."""
        if self._embedder is None or not self._embedder.is_available:
            return self._fallback(input)

        try:
            return self._embedder.embed_sync(input)
        except Exception as e:
            print(f"[GeminiChromaEmbeddingFunction] Gemini embedding failed: {e}. Using fallback.")
            return self._fallback(input)
            
    def embed_query(self, query: str = None, **kwargs) -> List[float]:
        """Langchain-compatible single query embedding."""
        text = query or kwargs.get("input")
        if isinstance(text, list):
            text = text[0]
        return self.__call__([text])[0]
        
    def embed_documents(self, documents: List[str]) -> List[List[float]]:
        """Langchain-compatible document embedding."""
        return self.__call__(documents)

    def name(self) -> str:
        return "gemini-embedding-function"
