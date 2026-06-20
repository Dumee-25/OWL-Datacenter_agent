"""
AppContext — Dependency Injection Container.

Manages component lifecycle and wiring for the datacenter agent.
All components are created and connected in initialize(), and
torn down in shutdown().

Replaces the manual wiring in main.py with a centralized container.
"""

from typing import Optional

from config.settings import (
    GEMINI_API_KEY, GEMINI_MODEL, GEMINI_EMBEDDING_MODEL,
    STREAM_SPEED_MULTIPLIER,
)
from config.logging_config import get_logger

logger = get_logger("context")


class AppContext:
    """
    Manages component lifecycle and dependency wiring.

    Components are created lazily in initialize() and cleaned up in shutdown().
    Downstream code receives fully-wired components — no need to know
    about internal dependencies.

    Usage:
        ctx = AppContext()
        await ctx.initialize(speed_multiplier=10.0, max_rows=100)
        # ... use ctx.buffer, ctx.detector, ctx.chatbot, etc.
        await ctx.shutdown()
    """

    def __init__(self):
        # Core Agent
        self.gemini_client = None
        self.streamer = None
        self.buffer = None
        self.detector = None
        self.alert_manager = None
        self.event_store = None
        self.explainer = None

        # RAG
        self.embedder = None
        self.embed_fn = None
        self.knowledge_store = None
        self.retriever = None

        # API
        self.chatbot = None

        # State
        self._initialized = False

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    async def initialize(
        self,
        speed_multiplier: float = STREAM_SPEED_MULTIPLIER,
        max_rows: Optional[int] = None,
    ) -> None:
        """
        Create and wire all components.

        Dependency order:
          1. GeminiClient (shared API client)
          2. Core agent components (streamer, buffer, detector, alert_manager)
          3. AsyncEventStore (requires async init)
          4. GeminiExplainer (uses GeminiClient)
          5. RAG pipeline (embedder → knowledge_store → retriever)
          6. GeminiChatbot (uses retriever + GeminiClient)
        """
        logger.info("Initializing components...")

        # 1. Shared Gemini client
        from gemini_client import GeminiClient
        self.gemini_client = GeminiClient()

        # 2. Core agent
        from agent.streamer import ParquetStreamer
        from agent.buffer import RollingBuffer
        from agent.detector import AnomalyDetector
        from agent.alert_manager import AlertManager

        self.streamer = ParquetStreamer(
            speed_multiplier=speed_multiplier,
            max_rows=max_rows,
        )
        self.buffer = RollingBuffer()
        self.detector = AnomalyDetector()
        self.detector.load_models()
        self.alert_manager = AlertManager()

        # 3. Async event store
        from agent.event_store import AsyncEventStore
        self.event_store = AsyncEventStore()
        await self.event_store.initialize()

        # 4. Gemini explainer (uses shared client)
        from agent.gemini_explainer import GeminiExplainer
        self.explainer = GeminiExplainer(gemini_client=self.gemini_client)

        # 5. RAG pipeline
        from rag.embeddings import GeminiEmbedder, GeminiChromaEmbeddingFunction
        from rag.knowledge_store import KnowledgeStore
        from rag.retriever import RAGRetriever
        from rag.query_router import QueryRouter
        from rag.reranker import RecencyReRanker, LLMReRanker, CombinedReRanker
        from rag.indexer import run_full_indexing

        self.embedder = GeminiEmbedder(gemini_client=self.gemini_client)
        self.embed_fn = GeminiChromaEmbeddingFunction(self.embedder)
        self.knowledge_store = KnowledgeStore(embed_fn=self.embed_fn)

        # Run indexing
        logger.info("Setting up RAG pipeline...")
        await run_full_indexing(self.knowledge_store)

        # Retriever with router + combined reranker (Recency + LLM) + SQL context fusion
        self.retriever = RAGRetriever(
            knowledge_store=self.knowledge_store,
            query_router=QueryRouter(gemini_client=self.gemini_client),
            reranker=CombinedReRanker(
                recency_reranker=RecencyReRanker(),
                llm_reranker=LLMReRanker(gemini_client=self.gemini_client)
            ),
            event_store=self.event_store,
        )

        # 6. Chatbot
        from api.gemini_chatbot import GeminiChatbot
        self.chatbot = GeminiChatbot(
            retriever=self.retriever,
            gemini_client=self.gemini_client,
            buffer=self.buffer,
            alert_manager=self.alert_manager,
        )

        self._initialized = True
        logger.info("All components initialized ✓")

    async def shutdown(self) -> None:
        """Gracefully shut down all components."""
        logger.info("Shutting down...")

        if self.event_store:
            await self.event_store.close()
            logger.info("EventStore closed")

        self._initialized = False
        logger.info("Shutdown complete")
