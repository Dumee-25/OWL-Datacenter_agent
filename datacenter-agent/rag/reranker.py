"""
Re-ranker — second-pass result scoring after ChromaDB retrieval.

After the vector store returns top-K candidates, a re-ranker applies
a more expensive scoring function to re-order results by true relevance.

Implementations:
  - RecencyReRanker: boosts recent anomaly events by timestamp proximity
  - LLMReRanker: uses Gemini to score query-document relevance (optional)
  - CrossEncoderReRanker: placeholder for sentence-transformers (future)
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from datetime import datetime, timezone


class ReRanker(ABC):
    """Abstract base class for re-ranking retrieved results."""

    @abstractmethod
    async def rerank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Re-rank a list of retrieval results.

        Args:
            query: The original user query.
            results: List of result dicts from ChromaDB search.
            top_k: Optional limit on returned results.

        Returns:
            Re-ranked list of result dicts (best first).
        """
        ...


class RecencyReRanker(ReRanker):
    """
    Boosts results that have a recent timestamp in their metadata.
    Useful for event-related queries where recent anomalies matter more.

    Score formula:
        final_score = (1 - distance) + recency_weight × recency_factor
    where recency_factor decays exponentially with age in hours.
    """

    def __init__(self, recency_weight: float = 0.15, half_life_hours: float = 24.0):
        """
        Args:
            recency_weight: How much to boost recent results (0.0–1.0).
            half_life_hours: Time in hours for the recency boost to halve.
        """
        self._recency_weight = recency_weight
        self._half_life_hours = half_life_hours

    async def rerank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        now = datetime.now(timezone.utc)

        scored = []
        for r in results:
            # Base relevance: cosine similarity (1 - distance)
            base_score = max(0.0, 1.0 - r.get("distance", 0.0))

            # Recency boost
            recency_boost = 0.0
            ts = r.get("metadata", {}).get("timestamp")
            if ts:
                try:
                    event_time = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                    age_hours = max(0.0, (now - event_time).total_seconds() / 3600)
                    # Exponential decay
                    import math
                    recency_boost = math.exp(-0.693 * age_hours / self._half_life_hours)
                except (ValueError, TypeError):
                    pass

            final_score = base_score + self._recency_weight * recency_boost

            scored.append({**r, "_rerank_score": final_score})

        # Sort by re-rank score descending (best first)
        scored.sort(key=lambda x: x["_rerank_score"], reverse=True)

        if top_k:
            scored = scored[:top_k]

        return scored


class LLMReRanker(ReRanker):
    """
    Uses Gemini to score the relevance of each result to the query.
    More expensive but more accurate than vector distance alone.

    Only applied when result count is small (≤10) to manage API costs.
    """

    def __init__(self, gemini_client=None, max_candidates: int = 10):
        """
        Args:
            gemini_client: A GeminiClient instance for scoring.
            max_candidates: Max results to score (skip LLM for larger sets).
        """
        self._client = gemini_client
        self._max_candidates = max_candidates

    async def rerank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        # Skip LLM scoring if no client or too many candidates
        if not self._client or not self._client.is_available:
            return results[:top_k] if top_k else results

        if len(results) > self._max_candidates:
            # Fall back to distance-based ranking for large sets
            return results[:top_k] if top_k else results

        # Build scoring prompt
        candidates_text = []
        for i, r in enumerate(results):
            doc_preview = r.get("document", "")[:300]
            candidates_text.append(f"[{i}] {doc_preview}")

        prompt = (
            f"Query: {query}\n\n"
            f"Rank these documents by relevance to the query. "
            f"Return ONLY a comma-separated list of indices from most to least relevant.\n\n"
            + "\n\n".join(candidates_text)
        )

        try:
            response = await self._client.generate(
                prompt=prompt,
                system_instruction="You are a relevance scoring system. Return only comma-separated indices.",
                temperature=0.0,
                max_output_tokens=100,
            )

            # Parse ranking
            indices = []
            for part in response.strip().split(","):
                part = part.strip().strip("[]")
                try:
                    idx = int(part)
                    if 0 <= idx < len(results) and idx not in indices:
                        indices.append(idx)
                except ValueError:
                    continue

            # Add any missing indices at the end
            for i in range(len(results)):
                if i not in indices:
                    indices.append(i)

            reranked = [results[i] for i in indices]

        except Exception:
            # On any failure, return original order
            reranked = results

        return reranked[:top_k] if top_k else reranked


class CrossEncoderReRanker(ReRanker):
    """
    Placeholder for sentence-transformers cross-encoder re-ranking.
    Would use a model like 'cross-encoder/ms-marco-MiniLM-L-6-v2' for
    pairwise query-document relevance scoring.

    Not implemented — requires additional dependency (sentence-transformers).
    Falls back to identity (no re-ranking).
    """

    async def rerank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        # Placeholder — return as-is
        return results[:top_k] if top_k else results


class CombinedReRanker(ReRanker):
    """
    Combined Re-ranker:
      1. First applies RecencyReRanker to boost recent anomaly events (if any).
      2. Then takes the top candidates (up to max_llm_candidates) and applies
         LLMReRanker for high-precision semantic relevance scoring.
    """

    def __init__(
        self,
        recency_reranker: RecencyReRanker,
        llm_reranker: LLMReRanker,
        max_llm_candidates: int = 8,
    ):
        self._recency = recency_reranker
        self._llm = llm_reranker
        self._max_llm_candidates = max_llm_candidates

    async def rerank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        if not results:
            return []

        # 1. Run recency re-ranking first (soft boost for events)
        first_pass = await self._recency.rerank(query, results)

        # 2. Extract top candidates for LLM scoring
        llm_candidates = first_pass[:self._max_llm_candidates]
        remaining = first_pass[self._max_llm_candidates:]

        # 3. Apply LLM re-ranking to candidates
        reranked_candidates = await self._llm.rerank(query, llm_candidates)

        # 4. Merge back
        final_results = reranked_candidates + remaining

        if top_k:
            final_results = final_results[:top_k]

        return final_results
