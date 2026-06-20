"""
Knowledge Store — manages ChromaDB collections for RAG retrieval.
Handles creation, insertion, and querying across all 4 collections.

Now supports:
  - Async search via asyncio.to_thread (ChromaDB is synchronous)
  - Hybrid search: keyword pre-filtering via where_document
  - Weighted scoring: α × semantic_score + (1-α) × keyword_score

Implements BaseVectorStore ABC.
"""

import asyncio
import chromadb
from typing import List, Dict, Any, Optional
from pathlib import Path

from config.settings import (
    CHROMA_DIR,
    CHROMA_COLLECTION_EVENTS,
    CHROMA_COLLECTION_SENSORS,
    CHROMA_COLLECTION_RULES,
    CHROMA_COLLECTION_PROCEDURES,
)
from rag.base import BaseVectorStore
from config.logging_config import get_logger

logger = get_logger("rag.store")


class KnowledgeStore(BaseVectorStore):
    """
    Manages ChromaDB persistent storage with 4 collections:
    - anomaly_events: detected anomaly events + Gemini explanations
    - sensor_docs: sensor column documentation + normal ranges
    - datacenter_rules: physical rules + anomaly catalog
    - procedures: remediation procedures per anomaly type

    ChromaDB is a synchronous library, so async methods use
    asyncio.to_thread() for non-blocking I/O on the event loop.
    """

    # Weight for hybrid search scoring (semantic vs keyword)
    HYBRID_ALPHA = 0.7  # 70% semantic, 30% keyword

    def __init__(
        self,
        persist_dir: Optional[Path] = None,
        embed_fn=None,
    ):
        """
        Args:
            persist_dir: Path to ChromaDB storage directory.
            embed_fn: A ChromaDB-compatible embedding function.
                      If None, collections use default embeddings.
        """
        self._persist_dir = str(persist_dir or CHROMA_DIR)
        self._embed_fn = embed_fn

        # Initialize ChromaDB persistent client with self-healing
        try:
            self._client = chromadb.PersistentClient(path=self._persist_dir)
            self._init_collections()
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB or load collections: {e}")
            logger.warning("Attempting self-healing: purging ChromaDB persist directory...")
            import shutil
            try:
                shutil.rmtree(self._persist_dir, ignore_errors=True)
                # Re-initialize client and collections
                self._client = chromadb.PersistentClient(path=self._persist_dir)
                self._init_collections()
                logger.info("Self-healing complete. Database reset.")
            except Exception as heal_error:
                logger.error(f"Self-healing failed: {heal_error}")
                raise heal_error

    def _init_collections(self):
        """Initialize or load all Chroma collections."""
        self._collections = {}
        for name in [
            CHROMA_COLLECTION_EVENTS,
            CHROMA_COLLECTION_SENSORS,
            CHROMA_COLLECTION_RULES,
            CHROMA_COLLECTION_PROCEDURES,
        ]:
            kwargs = {
                "name": name,
                "metadata": {"hnsw:space": "cosine"},
            }
            if self._embed_fn:
                kwargs["embedding_function"] = self._embed_fn
            self._collections[name] = self._client.get_or_create_collection(**kwargs)
            count = self._collections[name].count()
            logger.info(f"Collection '{name}': {count} documents")

    def get_collection(self, name: str):
        """Get a ChromaDB collection by name."""
        return self._collections.get(name)

    # ── Insert Methods ──

    def add_documents(
        self,
        collection_name: str,
        documents: List[str],
        ids: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Add documents to a collection (sync). Skips duplicates silently."""
        coll = self._collections.get(collection_name)
        if coll is None:
            logger.error(f"Collection '{collection_name}' not found")
            return

        # Filter out existing IDs
        existing = set()
        try:
            result = coll.get(ids=ids)
            if result and result["ids"]:
                existing = set(result["ids"])
        except Exception:
            pass

        new_docs, new_ids, new_metas = [], [], []
        for i, doc_id in enumerate(ids):
            if doc_id not in existing:
                new_docs.append(documents[i])
                new_ids.append(doc_id)
                if metadatas:
                    new_metas.append(metadatas[i])

        if not new_docs:
            return

        try:
            coll.add(
                documents=new_docs,
                ids=new_ids,
                metadatas=new_metas if new_metas else None,
            )
        except Exception as e:
            logger.error(f"Error adding to '{collection_name}': {e}")

    async def add(
        self,
        collection_name: str,
        documents: List[str],
        ids: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Add documents to a collection (async wrapper)."""
        await asyncio.to_thread(
            self.add_documents, collection_name, documents, ids, metadatas
        )

    def add_event(
        self,
        event_id: str,
        anomaly_id: str,
        anomaly_name: str,
        subsystem: str,
        severity: int,
        confidence: float,
        timestamp: str,
        explanation: str,
        contributing_sensors: List[str],
    ) -> None:
        """Add a single anomaly event to the events collection."""
        doc = (
            f"Anomaly Event: {anomaly_id} — {anomaly_name}\n"
            f"Subsystem: {subsystem} | Severity: {severity} | Confidence: {confidence:.0%}\n"
            f"Time: {timestamp}\n"
            f"Contributing sensors: {', '.join(contributing_sensors)}\n"
            f"Explanation: {explanation}"
        )
        self.add_documents(
            collection_name=CHROMA_COLLECTION_EVENTS,
            documents=[doc],
            ids=[f"event_{event_id}"],
            metadatas=[{
                "anomaly_id": anomaly_id,
                "subsystem": subsystem,
                "severity": severity,
                "timestamp": timestamp,
                "type": "anomaly_event",
            }],
        )

    # ── Query Methods ──

    def _search_sync(
        self,
        query: str,
        top_k: int = 5,
        collection_names: Optional[List[str]] = None,
        where: Optional[Dict[str, Any]] = None,
        where_document: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Synchronous search across one or more collections.
        Supports keyword pre-filtering via where_document for hybrid search.
        """
        collections = collection_names or list(self._collections.keys())
        all_results = []

        for name in collections:
            coll = self._collections.get(name)
            if coll is None or coll.count() == 0:
                continue

            try:
                # Validate where filter
                valid_where = None
                if where:
                    valid_where = {k: v for k, v in where.items() if v is not None}
                    if not valid_where:
                        valid_where = None

                # Validate where_document filter
                valid_where_doc = None
                if where_document:
                    valid_where_doc = {k: v for k, v in where_document.items() if v is not None}
                    if not valid_where_doc:
                        valid_where_doc = None

                query_kwargs = {
                    "query_texts": [query],
                    "n_results": min(top_k, coll.count()),
                }
                if valid_where:
                    query_kwargs["where"] = valid_where
                if valid_where_doc:
                    query_kwargs["where_document"] = valid_where_doc

                results = coll.query(**query_kwargs)

                if results and results["documents"] and results["documents"][0]:
                    for i, doc in enumerate(results["documents"][0]):
                        all_results.append({
                            "document": doc,
                            "collection": name,
                            "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                            "distance": results["distances"][0][i] if results["distances"] else 0.0,
                        })
            except Exception as e:
                logger.error(f"Search error in '{name}': {e}")

        # Sort by distance (lower = more relevant) and return top_k
        all_results.sort(key=lambda x: x["distance"])
        return all_results[:top_k]

    async def search(
        self,
        query: str,
        top_k: int = 5,
        collection_names: Optional[List[str]] = None,
        where: Optional[Dict[str, Any]] = None,
        where_document: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Async search across one or more collections.
        Wraps synchronous ChromaDB calls in asyncio.to_thread().
        """
        return await asyncio.to_thread(
            self._search_sync, query, top_k, collection_names, where, where_document
        )

    async def hybrid_search(
        self,
        query: str,
        keywords: Optional[List[str]] = None,
        top_k: int = 5,
        collection_names: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Hybrid search: combines semantic vector search with keyword pre-filtering.

        Strategy:
          1. Run semantic search (full vector similarity)
          2. If keywords provided, also run keyword-filtered search
          3. Merge results with weighted scoring:
             final_score = α × semantic_score + (1-α) × keyword_score
        """
        # Semantic search (always)
        semantic_results = await self.search(
            query=query,
            top_k=top_k * 2,  # Over-retrieve for merging
            collection_names=collection_names,
        )

        if not keywords:
            return semantic_results[:top_k]

        # Keyword-filtered search
        keyword_results = []
        for kw in keywords[:3]:  # Limit to top 3 keywords
            kw_results = await self.search(
                query=query,
                top_k=top_k,
                collection_names=collection_names,
                where_document={"$contains": kw},
            )
            keyword_results.extend(kw_results)

        # Merge and score
        doc_scores = {}  # doc_id → final_score

        for r in semantic_results:
            doc_key = r["document"][:100]  # Use first 100 chars as key
            semantic_score = max(0, 1 - r.get("distance", 0))
            doc_scores[doc_key] = {
                "result": r,
                "semantic": semantic_score,
                "keyword": 0.0,
            }

        for r in keyword_results:
            doc_key = r["document"][:100]
            keyword_score = max(0, 1 - r.get("distance", 0))
            if doc_key in doc_scores:
                doc_scores[doc_key]["keyword"] = max(
                    doc_scores[doc_key]["keyword"], keyword_score
                )
            else:
                doc_scores[doc_key] = {
                    "result": r,
                    "semantic": 0.0,
                    "keyword": keyword_score,
                }

        # Compute weighted final scores
        scored = []
        for doc_key, data in doc_scores.items():
            final = (
                self.HYBRID_ALPHA * data["semantic"]
                + (1 - self.HYBRID_ALPHA) * data["keyword"]
            )
            scored.append((final, data["result"]))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [r for _, r in scored[:top_k]]

    async def search_events(
        self,
        query: str,
        top_k: int = 5,
        subsystem: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Search the anomaly events collection specifically."""
        where = {"subsystem": subsystem} if subsystem else None
        return await self.search(
            query=query,
            top_k=top_k,
            collection_names=[CHROMA_COLLECTION_EVENTS],
            where=where,
        )

    # ── Stats ──

    def get_stats(self) -> Dict[str, int]:
        """Get document counts per collection."""
        return {name: coll.count() for name, coll in self._collections.items()}
