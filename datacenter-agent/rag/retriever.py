"""
RAG Retriever — queries ChromaDB and formats context for Gemini chatbot.

Now integrates:
  - QueryRouter for targeted collection search
  - ReRanker for second-pass result quality improvement
  - ContextWindowManager for token budgeting

Implements BaseRetriever ABC. All methods are async.
"""

from typing import Dict, Any, List, Optional

from config.settings import RAG_TOP_K
from rag.base import BaseRetriever
from rag.knowledge_store import KnowledgeStore
from rag.query_router import QueryRouter
from rag.reranker import ReRanker, RecencyReRanker
from config.logging_config import get_logger

logger = get_logger("rag.retriever")


class ContextWindowManager:
    """
    Manages the token budget for context injection into LLM prompts.
    Prioritizes results by relevance and truncates intelligently
    to stay within the token limit.
    """

    def __init__(self, max_tokens: int = 4000):
        """
        Args:
            max_tokens: Maximum token budget for the context window.
        """
        self._max_tokens = max_tokens

    def build_context(
        self,
        results: List[Dict[str, Any]],
        live_sensors: Optional[Dict[str, float]] = None,
        active_alerts: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Build a context string from retrieval results + live state,
        fitting within the token budget.

        Priority order:
          1. Active alerts (highest priority — always included)
          2. RAG results (ordered by relevance)
          3. Live sensor data (truncated if needed)
        """
        parts = []
        remaining_tokens = self._max_tokens

        # 1. Active alerts (highest priority)
        if active_alerts:
            alert_section = self._format_alerts(active_alerts)
            alert_tokens = self._estimate_tokens(alert_section)
            if alert_tokens <= remaining_tokens:
                parts.append(alert_section)
                remaining_tokens -= alert_tokens

        # 2. RAG results (by relevance)
        if results:
            rag_section_parts = ["=== RELEVANT KNOWLEDGE ==="]
            for i, r in enumerate(results, 1):
                source = r.get("collection", "unknown")
                distance = r.get("distance", 0)
                relevance = max(0, 1 - distance)
                entry = (
                    f"\n--- Source: {source} (relevance: {relevance:.0%}) ---\n"
                    f"{r['document']}"
                )
                entry_tokens = self._estimate_tokens(entry)
                if entry_tokens <= remaining_tokens:
                    rag_section_parts.append(entry)
                    remaining_tokens -= entry_tokens
                else:
                    # Truncate this entry to fit
                    max_chars = remaining_tokens * 4  # ~4 chars per token
                    if max_chars > 50:
                        truncated = entry[:max_chars] + "\n[... truncated]"
                        rag_section_parts.append(truncated)
                        remaining_tokens = 0
                    break  # No more room

            if len(rag_section_parts) > 1:
                parts.append("\n".join(rag_section_parts))

        # 3. Live sensor snapshot (lowest priority)
        if live_sensors and remaining_tokens > 100:
            sensor_section = self._format_sensors(live_sensors, remaining_tokens)
            parts.append(sensor_section)

        return "\n\n".join(parts)

    def _format_alerts(self, alerts: Dict[str, Any]) -> str:
        lines = ["=== ACTIVE ALERTS ==="]
        for aid, info in alerts.items():
            lines.append(
                f"  {aid}: {info.get('anomaly_name', '?')} "
                f"(severity {info.get('severity', '?')}, "
                f"confidence {info.get('confidence', 0):.0%})"
            )
        return "\n".join(lines)

    def _format_sensors(
        self, sensors: Dict[str, float], max_tokens: int
    ) -> str:
        lines = ["=== CURRENT SENSOR READINGS ==="]
        for sensor, value in sensors.items():
            line = f"  {sensor}: {value}"
            if self._estimate_tokens("\n".join(lines + [line])) > max_tokens:
                break
            lines.append(line)
        return "\n".join(lines)

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """Approximate token count (1 token ≈ 4 chars)."""
        return max(1, len(text) // 4)


class RAGRetriever(BaseRetriever):
    """
    Retrieves relevant context from ChromaDB and formats it for injection
    into the Gemini chatbot prompt.

    Pipeline:
      1. QueryRouter classifies intent → selects target collections
      2. KnowledgeStore searches selected collections (vector + optional keyword)
      3. ReRanker re-scores results for quality
      4. ContextWindowManager fits results into token budget
    """

    def __init__(
        self,
        knowledge_store: KnowledgeStore,
        query_router: Optional[QueryRouter] = None,
        reranker: Optional[ReRanker] = None,
        context_manager: Optional[ContextWindowManager] = None,
        event_store: Optional[Any] = None,
    ):
        """
        Args:
            knowledge_store: ChromaDB-backed vector store.
            query_router: Routes queries to relevant collections (default: search all).
            reranker: Re-ranks results after retrieval (default: RecencyReRanker).
            context_manager: Manages token budget (default: 4000 tokens).
            event_store: AsyncEventStore for SQL event history context.
        """
        self._store = knowledge_store
        self._router = query_router or QueryRouter()
        self._reranker = reranker or RecencyReRanker()
        self._context_manager = context_manager or ContextWindowManager()
        self._event_store = event_store

    async def _retrieve_sql_context(self, query: str) -> str:
        """
        Query the SQLite Event DB for recent logs and stats,
        fusing SQL results into the RAG context.
        """
        if self._event_store is None:
            return ""

        query_lower = query.lower()
        sql_context_parts = []

        # 1. Check for stats/statistics query
        stats_keywords = {"stats", "statistics", "summary", "count", "total", "frequency", "how many"}
        if any(kw in query_lower for kw in stats_keywords):
            try:
                stats = await self._event_store.get_anomaly_stats()
                total = stats.get("total_events", 0)
                subsystem_stats = stats.get("by_subsystem", {})
                severity_stats = stats.get("by_severity", {})

                stats_str = (
                    f"=== RECENT ANOMALY STATISTICS ===\n"
                    f"Total anomalies recorded: {total}\n"
                    f"Breakdown by Subsystem:\n"
                )
                for sub, cnt in subsystem_stats.items():
                    stats_str += f"  - {sub}: {cnt} alerts\n"
                stats_str += f"Breakdown by Severity (1=low, 5=critical):\n"
                for sev, cnt in severity_stats.items():
                    stats_str += f"  - Severity {sev}: {cnt} alerts\n"
                sql_context_parts.append(stats_str)
            except Exception as e:
                logger.error(f"Error fetching SQL stats: {e}")

        # 2. Check for subsystem specific queries
        subsystems = {
            "power": ["power", "pwr", "voltage", "current", "ups", "pdu", "battery"],
            "cooling": ["cooling", "hvac", "thermal", "temp", "temperature", "crac", "chw", "chilled", "flow"],
            "it": ["it", "cpu", "network", "ingress", "egress", "packet", "loss", "storage"],
            "environmental": ["environmental", "env", "leak", "smoke", "vesda", "door"]
        }

        matched_subsystem = None
        for sub, keywords in subsystems.items():
            if any(kw in query_lower for kw in keywords):
                matched_subsystem = sub.upper()
                break

        if matched_subsystem:
            try:
                events = await self._event_store.get_events_by_subsystem(matched_subsystem, limit=3)
                if events:
                    evt_str = f"=== RECENT EVENTS FOR SUBSYSTEM: {matched_subsystem} ===\n"
                    for e in events:
                        ack_str = f" (ACKNOWLEDGED: '{e.get('ack_notes')}')" if e.get('acknowledged') else ""
                        evt_str += (
                            f"  - {e['timestamp_utc']} | Alert {e['anomaly_id']} | "
                            f"{e['anomaly_name']} (Severity {e['severity']}) - "
                            f"Explanation: {e.get('explanation', '')[:120]}...{ack_str}\n"
                        )
                    sql_context_parts.append(evt_str)
            except Exception as e:
                logger.error(f"Error fetching SQL events for subsystem: {e}")

        # 3. Otherwise, if it asks generally about recent events/history, or if we haven't fetched anything yet
        history_keywords = {"history", "past", "recent", "log", "occurred", "happened", "previous", "timeline"}
        if not sql_context_parts and any(kw in query_lower for kw in history_keywords):
            try:
                events = await self._event_store.get_recent_events(limit=5)
                if events:
                    evt_str = "=== RECENT DATABASE INCIDENT LOGS ===\n"
                    for e in events:
                        ack_str = f" (ACKNOWLEDGED: '{e.get('ack_notes')}')" if e.get('acknowledged') else ""
                        evt_str += (
                            f"  - {e['timestamp_utc']} | Alert {e['anomaly_id']} | "
                            f"{e['anomaly_name']} ({e['subsystem']}) - Severity {e['severity']} - "
                            f"Status: {e['event_type'].upper()}{ack_str}\n"
                        )
                    sql_context_parts.append(evt_str)
            except Exception as e:
                logger.error(f"Error fetching recent SQL events: {e}")

        return "\n\n".join(sql_context_parts) if sql_context_parts else ""

    def _extract_keywords(self, query: str) -> List[str]:
        """Extract search keywords from query, filtering out common stop words."""
        import re
        words = re.findall(r"\b[a-zA-Z0-9_\-]{3,}\b", query)
        stopwords = {
            "what", "where", "when", "how", "why", "who", "which",
            "about", "would", "could", "should", "there", "their",
            "these", "those", "please", "detail", "explain",
            "describe", "status", "system", "current", "reading", "value",
            "sensor", "anomaly", "alert", "error", "problem", "issue",
            "subsystem", "active", "history", "recent", "event", "normal",
            "with", "from", "into", "onto", "then", "than", "that", "this",
            "very", "some", "more", "much", "many", "here", "just", "like"
        }
        keywords = [w.lower() for w in words if w.lower() not in stopwords]
        return keywords

    async def retrieve(
        self,
        query: str,
        top_k: int = RAG_TOP_K,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve the top-K most relevant documents for a query.

        Pipeline: route → search → rerank.
        """
        # 1. Route to relevant collections (async)
        target_collections = await self._router.route(query)

        # 2. Extract keywords for hybrid search
        keywords = self._extract_keywords(query)

        # 3. Hybrid Search (Vector + Keyword)
        results = await self._store.hybrid_search(
            query=query,
            keywords=keywords,
            top_k=top_k * 2,  # Over-retrieve for reranking
            collection_names=target_collections,
        )

        # 3.5. Adjust scores based on past user feedback (thumbs up/down)
        if self._event_store is not None:
            try:
                feedback_weights = await self._event_store.get_feedback_weights(query)
                if feedback_weights:
                    for r in results:
                        source = r.get("collection", "unknown")
                        weight = feedback_weights.get(source, 0.0)
                        # Subtracting from distance increases similarity score
                        r["distance"] = r["distance"] - (0.05 * weight)
            except Exception as e:
                logger.warning(f"Failed to adjust search scores using feedback: {e}")

        # 4. Rerank
        reranked = await self._reranker.rerank(query, results, top_k=top_k)

        return reranked

    async def retrieve_context(
        self,
        query: str,
        top_k: int = RAG_TOP_K,
        include_live_sensors: Optional[Dict[str, float]] = None,
    ) -> str:
        """
        Retrieve relevant context for a user query, formatted as a string.

        Uses the full pipeline: route → search → rerank → budget.
        """
        results = await self.retrieve(query=query, top_k=top_k)

        if not results and not include_live_sensors:
            return ""

        return self._context_manager.build_context(
            results=results,
            live_sensors=include_live_sensors,
        )

    async def retrieve_raw(
        self,
        query: str,
        top_k: int = RAG_TOP_K,
        collection_names: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve raw search results (for MCP tool / API exposure).
        Bypasses routing if collection_names is specified.
        """
        if collection_names:
            # Direct search — skip routing
            return await self._store.search(
                query=query,
                top_k=top_k,
                collection_names=collection_names,
            )

        return await self.retrieve(query=query, top_k=top_k)

    async def build_chatbot_prompt(
        self,
        user_message: str,
        system_prompt: str,
        top_k: int = RAG_TOP_K,
        live_sensors: Optional[Dict[str, float]] = None,
        active_alerts: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Build the full prompt for the Gemini chatbot:
        [system_prompt] + [context (RAG + live state + alerts)] + [user query]

        Uses ContextWindowManager for intelligent token budgeting.
        """
        parts = []
        if system_prompt:
            parts.append(system_prompt)

        # Retrieve and build context with budget
        results = await self.retrieve(query=user_message, top_k=top_k)
        context = self._context_manager.build_context(
            results=results,
            live_sensors=live_sensors,
            active_alerts=active_alerts,
        )

        # Retrieve SQL context (historical logs/stats)
        sql_context = await self._retrieve_sql_context(user_message)
        if sql_context:
            context = (context + "\n\n" + sql_context) if context else sql_context

        if context:
            parts.append(context)

        # User query
        parts.append(f"\n=== USER QUESTION ===\n{user_message}")

        return "\n\n".join(parts)

    async def build_chatbot_prompt_and_sources(
        self,
        user_message: str,
        system_prompt: str,
        top_k: int = RAG_TOP_K,
        live_sensors: Optional[Dict[str, float]] = None,
        active_alerts: Optional[Dict[str, Any]] = None,
    ) -> tuple[str, List[str]]:
        """
        Build the full prompt for the Gemini chatbot AND retrieve unique source collections,
        executing ChromaDB search only once.
        """
        parts = []
        if system_prompt:
            parts.append(system_prompt)

        # Retrieve and build context with budget
        results = await self.retrieve(query=user_message, top_k=top_k)
        context = self._context_manager.build_context(
            results=results,
            live_sensors=live_sensors,
            active_alerts=active_alerts,
        )

        # Retrieve SQL context (historical logs/stats)
        sql_context = await self._retrieve_sql_context(user_message)
        if sql_context:
            context = (context + "\n\n" + sql_context) if context else sql_context

        if context:
            parts.append(context)

        # User query
        parts.append(f"\n=== USER QUESTION ===\n{user_message}")

        # Unique source collection list
        sources = list(set(r.get("collection", "unknown") for r in results))
        if sql_context:
            sources.append("SQLite Event Database")

        return "\n\n".join(parts), sources
