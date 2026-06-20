"""
SystemMetrics — AI Performance & Cost Tracker.

Tracks all Gemini API calls made by OWL at runtime:
  - Total call counts per caller (explainer, chatbot, embedder, reranker)
  - Token usage (prompt + completion)
  - Latency per call
  - Estimated USD cost based on published Gemini pricing
  - ML inference latency (Isolation Forest + LSTM Autoencoder)

All counters are in-memory and reset on restart.
Exposed via GET /api/status/ → "metrics" key.

Design note: this module is intentionally dependency-free (no FastAPI,
no asyncio) so any component can import it without creating cycles.
"""

import time
import threading
from dataclasses import dataclass, field
from typing import Dict, Optional

# ── Gemini pricing (USD per 1M tokens, as of mid-2025) ──────────────────────
# Source: https://ai.google.dev/pricing
# Gemini 1.5 Pro / gemini-2.5-pro-preview: input $3.50, output $10.50
# text-embedding-004: $0.10 per 1M tokens
PRICING = {
    "generate_input":  3.50 / 1_000_000,   # USD per input token
    "generate_output": 10.50 / 1_000_000,  # USD per output token
    "embed":           0.10 / 1_000_000,   # USD per token (embeddings)
}

# Average tokens per character (rough estimate for English text)
_CHARS_PER_TOKEN = 4.0


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 characters per token."""
    return max(1, int(len(text) / _CHARS_PER_TOKEN))


@dataclass
class CallStats:
    """Per-caller aggregated statistics."""
    calls: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_latency_ms: float = 0.0
    errors: int = 0

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.calls if self.calls > 0 else 0.0

    @property
    def estimated_cost_usd(self) -> float:
        return (
            self.total_prompt_tokens * PRICING["generate_input"]
            + self.total_completion_tokens * PRICING["generate_output"]
        )


@dataclass
class EmbedStats:
    """Embedding-specific stats (no completion tokens)."""
    calls: int = 0
    total_tokens: int = 0
    total_latency_ms: float = 0.0
    errors: int = 0

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.calls if self.calls > 0 else 0.0

    @property
    def estimated_cost_usd(self) -> float:
        return self.total_tokens * PRICING["embed"]


@dataclass
class InferenceStats:
    """ML model inference latency stats."""
    calls: int = 0
    total_latency_ms: float = 0.0

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.calls if self.calls > 0 else 0.0


class SystemMetrics:
    """
    Thread-safe in-memory metrics store for OWL.

    Usage:
        metrics = SystemMetrics()

        # Track a Gemini generate call
        with metrics.track_generate("explainer", prompt, response):
            pass

        # Track ML inference
        with metrics.track_inference("isolation_forest"):
            pass

        # Get full snapshot for API
        data = metrics.snapshot()
    """

    def __init__(self):
        self._lock = threading.Lock()

        # Generate (LLM) stats per caller
        self._generate: Dict[str, CallStats] = {
            "explainer":  CallStats(),
            "chatbot":    CallStats(),
            "reranker":   CallStats(),
            "router":     CallStats(),
        }

        # Embedding stats
        self._embed = EmbedStats()

        # ML inference stats
        self._inference: Dict[str, InferenceStats] = {
            "isolation_forest": InferenceStats(),
            "lstm_autoencoder": InferenceStats(),
        }

        self._started_at = time.time()

    # ── Context-manager helpers ──────────────────────────────────────────────

    class _GenerateContext:
        def __init__(self, metrics: "SystemMetrics", caller: str, prompt: str):
            self._metrics = metrics
            self._caller = caller
            self._prompt_tokens = _estimate_tokens(prompt)
            self._t0 = None
            self.response: str = ""  # caller sets this after generation
            self.error: bool = False

        def __enter__(self):
            self._t0 = time.perf_counter()
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            latency_ms = (time.perf_counter() - self._t0) * 1000
            completion_tokens = _estimate_tokens(self.response) if self.response else 0
            self._metrics._record_generate(
                self._caller,
                self._prompt_tokens,
                completion_tokens,
                latency_ms,
                error=exc_type is not None,
            )
            return False  # don't suppress exceptions

    class _EmbedContext:
        def __init__(self, metrics: "SystemMetrics", texts):
            self._metrics = metrics
            self._tokens = sum(_estimate_tokens(t) for t in texts)
            self._t0 = None
            self.error: bool = False

        def __enter__(self):
            self._t0 = time.perf_counter()
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            latency_ms = (time.perf_counter() - self._t0) * 1000
            self._metrics._record_embed(self._tokens, latency_ms, error=exc_type is not None)
            return False

    class _InferenceContext:
        def __init__(self, metrics: "SystemMetrics", model: str):
            self._metrics = metrics
            self._model = model
            self._t0 = None

        def __enter__(self):
            self._t0 = time.perf_counter()
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            latency_ms = (time.perf_counter() - self._t0) * 1000
            self._metrics._record_inference(self._model, latency_ms)
            return False

    # ── Public factory methods ───────────────────────────────────────────────

    def track_generate(self, caller: str, prompt: str) -> _GenerateContext:
        """
        Context manager for tracking a Gemini generate() call.

        Usage:
            ctx = metrics.track_generate("explainer", prompt)
            with ctx:
                response = await client.generate(prompt)
                ctx.response = response
        """
        if caller not in self._generate:
            self._generate[caller] = CallStats()
        return self._GenerateContext(self, caller, prompt)

    def track_embed(self, texts) -> _EmbedContext:
        """Context manager for tracking an embed() call."""
        return self._EmbedContext(self, texts)

    def track_inference(self, model: str) -> _InferenceContext:
        """Context manager for tracking ML model inference."""
        return self._InferenceContext(self, model)

    # ── Internal recorders ───────────────────────────────────────────────────

    def _record_generate(
        self,
        caller: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        error: bool,
    ) -> None:
        with self._lock:
            stats = self._generate.setdefault(caller, CallStats())
            stats.calls += 1
            stats.total_prompt_tokens += prompt_tokens
            stats.total_completion_tokens += completion_tokens
            stats.total_latency_ms += latency_ms
            if error:
                stats.errors += 1

    def _record_embed(self, tokens: int, latency_ms: float, error: bool) -> None:
        with self._lock:
            self._embed.calls += 1
            self._embed.total_tokens += tokens
            self._embed.total_latency_ms += latency_ms
            if error:
                self._embed.errors += 1

    def _record_inference(self, model: str, latency_ms: float) -> None:
        with self._lock:
            stats = self._inference.setdefault(model, InferenceStats())
            stats.calls += 1
            stats.total_latency_ms += latency_ms

    # ── Snapshot for API ─────────────────────────────────────────────────────

    def snapshot(self) -> dict:
        """
        Return a full metrics snapshot as a JSON-serializable dict.
        Called by GET /api/status/ to expose metrics to the frontend and
        assignment evaluators.
        """
        uptime_seconds = time.time() - self._started_at

        with self._lock:
            generate_data = {}
            total_cost = 0.0
            total_generate_calls = 0
            for caller, stats in self._generate.items():
                cost = stats.estimated_cost_usd
                total_cost += cost
                total_generate_calls += stats.calls
                generate_data[caller] = {
                    "calls": stats.calls,
                    "prompt_tokens": stats.total_prompt_tokens,
                    "completion_tokens": stats.total_completion_tokens,
                    "avg_latency_ms": round(stats.avg_latency_ms, 1),
                    "errors": stats.errors,
                    "estimated_cost_usd": round(cost, 6),
                }

            embed_cost = self._embed.estimated_cost_usd
            total_cost += embed_cost

            inference_data = {}
            for model, stats in self._inference.items():
                inference_data[model] = {
                    "calls": stats.calls,
                    "avg_latency_ms": round(stats.avg_latency_ms, 2),
                }

            # Calls-per-hour rate (avoid div/0 in first few seconds)
            safe_uptime_hours = max(uptime_seconds / 3600, 1 / 3600)
            calls_per_hour = round(total_generate_calls / safe_uptime_hours, 1)

        return {
            "uptime_seconds": round(uptime_seconds),
            "llm_generate": generate_data,
            "llm_generate_total_calls": total_generate_calls,
            "llm_calls_per_hour": calls_per_hour,
            "embeddings": {
                "calls": self._embed.calls,
                "total_tokens": self._embed.total_tokens,
                "avg_latency_ms": round(self._embed.avg_latency_ms, 1),
                "errors": self._embed.errors,
                "estimated_cost_usd": round(embed_cost, 6),
            },
            "ml_inference": inference_data,
            "total_estimated_cost_usd": round(total_cost, 6),
            "pricing_note": (
                "Token counts are estimated (~4 chars/token). "
                "Costs based on Gemini 1.5 Pro pricing: "
                "$3.50/M input tokens, $10.50/M output tokens, "
                "$0.10/M embedding tokens."
            ),
        }


# ── Module-level singleton ───────────────────────────────────────────────────
# Import and use this everywhere: `from metrics import metrics`
metrics = SystemMetrics()
