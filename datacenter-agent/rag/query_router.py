"""
Query Router — classifies incoming queries by intent and routes
to the most relevant ChromaDB collection(s).

Avoids searching all 4 collections for every query by using keyword
heuristics to narrow the search space.
"""

import re
from typing import List

from config.settings import (
    CHROMA_COLLECTION_EVENTS,
    CHROMA_COLLECTION_SENSORS,
    CHROMA_COLLECTION_RULES,
    CHROMA_COLLECTION_PROCEDURES,
)


class QueryRouter:
    """
    Routes queries to the most relevant ChromaDB collections based on intent.

    Intents:
        - sensor_query: questions about sensor readings, ranges, units
        - anomaly_query: questions about anomaly types, rules, detection
        - procedure_query: questions about remediation, procedures, actions
        - status_query: questions about current status, active alerts
        - history_query: questions about past events, trends, timeline
    """

    # Keyword patterns per intent (compiled once)
    _SENSOR_PATTERNS = re.compile(
        r"\b(sensor|reading|temperature|temp|voltage|current|humidity|"
        r"power|pwr|cpu|network|flow|rpm|pressure|kw|ampere|"
        r"cold.?aisle|hot.?aisle|ups|pdu|crac|chw|chilled|"
        r"unit|range|normal|threshold|metric|subsystem)\b",
        re.IGNORECASE,
    )

    _ANOMALY_PATTERNS = re.compile(
        r"\b(anomaly|anomalies|alert|alarm|fault|failure|issue|problem|"
        r"detect|detection|abnormal|unusual|spike|drop|"
        r"pwr-\d{3}|therm-\d{3}|it-\d{3}|env-\d{3}|casc-\d{3}|"
        r"cascade|brownout|undervoltage|ddos|leak|smoke|breach|"
        r"degradation|imbalance|runaway)\b",
        re.IGNORECASE,
    )

    _PROCEDURE_PATTERNS = re.compile(
        r"\b(procedure|remediat|fix|repair|action|step|respond|"
        r"mitigat|resolv|troubleshoot|diagnos|what.?to.?do|"
        r"how.?to|recommend|instruction|playbook|runbook|"
        r"shutdown|restart|escalat|notify)\b",
        re.IGNORECASE,
    )

    _HISTORY_PATTERNS = re.compile(
        r"\b(history|past|previous|recent|last|ago|timeline|"
        r"trend|when|event|log|occurred|happened|"
        r"frequency|count|statistic|summary|report)\b",
        re.IGNORECASE,
    )

    def __init__(self, gemini_client=None):
        self._client = gemini_client

    async def route(self, query: str) -> List[str]:
        """
        Classify query intent and return ordered list of collections to search.

        Args:
            query: Natural language user query.

        Returns:
            List of ChromaDB collection names to search, ordered by relevance.
            Falls back to LLM classification if heuristics fail.
        """
        scores = {
            "sensor": len(self._SENSOR_PATTERNS.findall(query)),
            "anomaly": len(self._ANOMALY_PATTERNS.findall(query)),
            "procedure": len(self._PROCEDURE_PATTERNS.findall(query)),
            "history": len(self._HISTORY_PATTERNS.findall(query)),
        }

        # Map intents to collections
        intent_collections = {
            "sensor": CHROMA_COLLECTION_SENSORS,
            "anomaly": CHROMA_COLLECTION_RULES,
            "procedure": CHROMA_COLLECTION_PROCEDURES,
            "history": CHROMA_COLLECTION_EVENTS,
        }

        # Sort intents by score (descending), filter out zero-score
        ranked = sorted(
            [(intent, score) for intent, score in scores.items() if score > 0],
            key=lambda x: x[1],
            reverse=True,
        )

        if not ranked:
            # Fallback to LLM classification if heuristics fail
            if self._client and self._client.is_available:
                try:
                    prompt = (
                        f"Classify this query into one of these categories: 'sensor', 'anomaly', 'procedure', 'history', or 'general'.\n"
                        f"Return ONLY the category name as a single word. Do not explain.\n\n"
                        f"Query: {query}"
                    )
                    intent_str = await self._client.generate(
                        prompt=prompt,
                        system_instruction="You are a query intent classifier. Return only the single word category.",
                        max_output_tokens=10,
                    )
                    intent_str = intent_str.lower().strip()
                    if intent_str in intent_collections:
                        collections = [intent_collections[intent_str]]
                        if intent_str == "procedure":
                            collections.append(CHROMA_COLLECTION_RULES)
                        return collections
                except Exception as e:
                    print(f"[QueryRouter] Fallback routing failed: {e}")

            # Fallback to all collections
            return [
                CHROMA_COLLECTION_SENSORS,
                CHROMA_COLLECTION_RULES,
                CHROMA_COLLECTION_PROCEDURES,
                CHROMA_COLLECTION_EVENTS,
            ]

        # Return collections for top intents (include up to 3 for multi-intent queries)
        collections = []
        for intent, _ in ranked[:3]:
            coll = intent_collections[intent]
            if coll not in collections:
                collections.append(coll)

        # Always include events for history queries as a secondary source
        if "history" in [r[0] for r in ranked] and CHROMA_COLLECTION_EVENTS not in collections:
            collections.append(CHROMA_COLLECTION_EVENTS)

        return collections

    def classify_intent(self, query: str) -> str:
        """
        Return the primary intent label for a query.
        Useful for logging and debugging.
        """
        scores = {
            "sensor_query": len(self._SENSOR_PATTERNS.findall(query)),
            "anomaly_query": len(self._ANOMALY_PATTERNS.findall(query)),
            "procedure_query": len(self._PROCEDURE_PATTERNS.findall(query)),
            "history_query": len(self._HISTORY_PATTERNS.findall(query)),
        }

        best = max(scores, key=scores.get)
        return best if scores[best] > 0 else "general_query"
