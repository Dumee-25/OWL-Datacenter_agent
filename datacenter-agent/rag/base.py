"""
RAG Pipeline — Abstract Base Classes.

Defines the contracts for all pluggable components:
  - BaseEmbedder: text → embedding vectors
  - BaseChunker: document → structured chunks
  - BaseRetriever: query → ranked results
  - BaseVectorStore: CRUD on a vector collection
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from rag.chunking import Chunk


class BaseEmbedder(ABC):
    """
    Embeds text into dense vector representations.
    Implementations: GeminiEmbedder, SentenceTransformerEmbedder, etc.
    """

    @abstractmethod
    async def embed(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of texts into vectors."""
        ...

    @abstractmethod
    async def embed_query(self, text: str) -> List[float]:
        """Embed a single query text."""
        ...

    @property
    @abstractmethod
    def is_available(self) -> bool:
        """Whether the embedding backend is ready."""
        ...


class BaseChunker(ABC):
    """
    Splits a document into semantically meaningful chunks.
    Implementations: MarkdownSectionChunker, SensorSchemaChunker, etc.
    """

    @abstractmethod
    def chunk(self, text: str, source: str) -> List["Chunk"]:
        """
        Split text into a list of Chunk objects.

        Args:
            text: Raw document text.
            source: Source identifier (e.g. filename).

        Returns:
            Ordered list of Chunk objects with metadata populated.
        """
        ...


class BaseRetriever(ABC):
    """
    Retrieves relevant documents for a query.
    Implementations: RAGRetriever (with routing, reranking, context budgeting).
    """

    @abstractmethod
    async def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve the top-K most relevant documents for a query.

        Returns:
            List of dicts with keys: document, collection, metadata, distance.
        """
        ...

    @abstractmethod
    async def retrieve_context(self, query: str, top_k: int = 5) -> str:
        """
        Retrieve and format context as a string for prompt injection.
        """
        ...


class BaseVectorStore(ABC):
    """
    Interface over a vector database (ChromaDB, FAISS, etc.).
    Implementations: KnowledgeStore.
    """

    @abstractmethod
    async def search(
        self,
        query: str,
        top_k: int = 5,
        collection_names: Optional[List[str]] = None,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Search for documents matching a query."""
        ...

    @abstractmethod
    async def add(
        self,
        collection_name: str,
        documents: List[str],
        ids: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Add documents to a collection."""
        ...

    @abstractmethod
    def get_stats(self) -> Dict[str, int]:
        """Get document counts per collection."""
        ...
