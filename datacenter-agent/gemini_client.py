"""
Shared Gemini Client — configured once, used by Explainer, Chatbot, and Embedder.

Provides async wrappers around the google-genai SDK for:
  - Text generation (generate_content_async)
  - Text embedding (embed_content)

All downstream consumers (GeminiExplainer, GeminiChatbot, GeminiEmbedder) receive
this client via constructor injection instead of creating their own.
"""

import asyncio
import time
from typing import List, Optional, AsyncIterator

from metrics import metrics as _metrics

from config.settings import (
    GEMINI_API_KEY,
    OPENROUTE_API_KEY,
    GEMINI_MODEL,
    GEMINI_EMBEDDING_MODEL,
    GEMINI_TEMPERATURE,
    GEMINI_MAX_TOKENS,
)
from config.logging_config import get_logger

logger = get_logger("gemini_client")


class GeminiClient:
    """
    Shared Gemini API client — configured once, used by Explainer + Chatbot + Embedder.

    Usage:
        client = GeminiClient()
        text = await client.generate("Explain this anomaly...", system_instruction="...")
        vectors = await client.embed(["sensor docs...", "anomaly rules..."])
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        embedding_model: Optional[str] = None,
    ):
        self._api_key = api_key or GEMINI_API_KEY
        self._model_name = model or GEMINI_MODEL
        self._embedding_model = embedding_model or GEMINI_EMBEDDING_MODEL
        self._client = None
        self._available = False
        self._init_client()

    def _init_client(self) -> None:
        """Initialize the google-genai client."""
        if not self._api_key and not OPENROUTE_API_KEY:
            logger.warning("No GEMINI_API_KEY or OPENROUTE_API_KEY set — AI features disabled")
            return

        if self._api_key:
            try:
                from google import genai
                self._client = genai.Client(api_key=self._api_key)
                self._available = True
                logger.info(f"Initialized Gemini (embedding={self._embedding_model})")
            except ImportError:
                logger.warning("google-genai not installed — Gemini features disabled")
            except Exception as e:
                logger.error(f"Failed to initialize Gemini: {e}")

        if OPENROUTE_API_KEY:
            self._available = True
            logger.info(f"Initialized OpenRouter (model={self._model_name})")



    @property
    def is_available(self) -> bool:
        """Whether the text generation API is ready to use."""
        return self._available

    @property
    def is_embedding_available(self) -> bool:
        """Whether the Gemini embedding API is ready (requires Gemini API key)."""
        return self._client is not None

    async def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        _caller: str = "unknown",
    ) -> str:
        """
        Generate text using Gemini (async).

        Args:
            prompt: The user/context prompt.
            system_instruction: Optional system-level instruction.
            temperature: Sampling temperature (defaults to GEMINI_TEMPERATURE).
            max_output_tokens: Max tokens in response (defaults to GEMINI_MAX_TOKENS).
            _caller: Identifier for metrics tracking (e.g. 'explainer', 'chatbot').

        Returns:
            Generated text string.

        Raises:
            RuntimeError: If the client is not available.
        """
        if not self._available:
            raise RuntimeError("GeminiClient not available")

        track_ctx = _metrics.track_generate(_caller, prompt)

        # If OPENROUTE_API_KEY is set, route this request to OpenRouter
        if OPENROUTE_API_KEY:
            import json
            import urllib.request

            messages = []
            if system_instruction:
                messages.append({"role": "system", "content": system_instruction})
            messages.append({"role": "user", "content": prompt})

            data = {
                "model": self._model_name,
                "messages": messages,
                "temperature": temperature or GEMINI_TEMPERATURE,
                "max_tokens": max_output_tokens or GEMINI_MAX_TOKENS
            }

            req = urllib.request.Request(
                "https://openrouter.ai/api/v1/chat/completions",
                data=json.dumps(data).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {OPENROUTE_API_KEY}",
                    "Content-Type": "application/json",
                },
                method="POST"
            )

            def make_req():
                with urllib.request.urlopen(req) as resp:
                    return json.loads(resp.read().decode("utf-8"))

            with track_ctx:
                try:
                    response_json = await asyncio.to_thread(make_req)
                    result = response_json["choices"][0]["message"]["content"].strip()
                    track_ctx.response = result
                    return result
                except urllib.error.HTTPError as e:
                    err_body = e.read().decode("utf-8")
                    logger.error(f"OpenRouter API HTTP Error {e.code}: {err_body}")
                    return f"Error from OpenRouter: HTTP {e.code} - {err_body}"
                except Exception as e:
                    logger.error(f"OpenRouter API error: {e}")
                    return f"Error connecting to OpenRouter: {e}"
        else:
            from google.genai import types

            config = types.GenerateContentConfig(
                temperature=temperature or GEMINI_TEMPERATURE,
                max_output_tokens=max_output_tokens or GEMINI_MAX_TOKENS,
            )
            if system_instruction:
                config.system_instruction = system_instruction

            with track_ctx:
                # Use asyncio.to_thread for non-blocking I/O
                response = await asyncio.to_thread(
                    self._client.models.generate_content,
                    model=self._model_name,
                    contents=prompt,
                    config=config,
                )
                result = response.text.strip() if response.text else ""
                track_ctx.response = result
                return result

    async def generate_stream(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        _caller: str = "unknown",
    ) -> AsyncIterator[str]:
        """
        Generate text stream using Gemini (async generator).

        Args:
            _caller: Identifier for metrics tracking (e.g. 'chatbot').
                     Metrics are recorded once at stream completion.
        """
        if not self._available:
            raise RuntimeError("GeminiClient not available")

        if OPENROUTE_API_KEY:
            res = await self.generate(
                prompt, system_instruction, temperature, max_output_tokens,
                _caller=_caller,
            )
            yield res
            return

        track_ctx = _metrics.track_generate(_caller, prompt)
        full_response = []

        from google.genai import types

        config = types.GenerateContentConfig(
            temperature=temperature or GEMINI_TEMPERATURE,
            max_output_tokens=max_output_tokens or GEMINI_MAX_TOKENS,
        )
        if system_instruction:
            config.system_instruction = system_instruction

        queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def run_stream():
            try:
                response_stream = self._client.models.generate_content_stream(
                    model=self._model_name,
                    contents=prompt,
                    config=config,
                )
                for chunk in response_stream:
                    if chunk.text:
                        loop.call_soon_threadsafe(queue.put_nowait, chunk.text)
            except Exception as e:
                loop.call_soon_threadsafe(queue.put_nowait, e)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        track_ctx.__enter__()
        try:
            asyncio.create_task(asyncio.to_thread(run_stream))

            while True:
                item = await queue.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                full_response.append(item)
                yield item
        except Exception:
            track_ctx.__exit__(*__import__("sys").exc_info())
            raise
        else:
            track_ctx.response = "".join(full_response)
            track_ctx.__exit__(None, None, None)

    async def embed(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a batch of texts into vectors (async).
        Batches in groups of 100 (API limit).

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors.

        Raises:
            RuntimeError: If the client is not available.
        """
        if not self.is_embedding_available:
            raise RuntimeError("Gemini Embeddings not available (requires GEMINI_API_KEY)")

        embeddings = []
        batch_size = 100

        with _metrics.track_embed(texts):
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                result = await asyncio.to_thread(
                    self._client.models.embed_content,
                    model=self._embedding_model,
                    contents=batch,
                )
                for emb in result.embeddings:
                    embeddings.append(emb.values)

        return embeddings

    async def embed_query(self, text: str) -> List[float]:
        """
        Embed a single query text (async).

        Args:
            text: Query string.

        Returns:
            Embedding vector (list of floats).
        """
        if not self.is_embedding_available:
            raise RuntimeError("Gemini Embeddings not available (requires GEMINI_API_KEY)")

        result = await asyncio.to_thread(
            self._client.models.embed_content,
            model=self._embedding_model,
            contents=text,
        )
        return result.embeddings[0].values

    def embed_sync(self, texts: List[str]) -> List[List[float]]:
        """
        Synchronous embedding — used by ChromaDB's embedding function adapter,
        which requires a synchronous __call__ interface.
        """
        if not self.is_embedding_available:
            raise RuntimeError("Gemini Embeddings not available (requires GEMINI_API_KEY)")

        embeddings = []
        batch_size = 100

        with _metrics.track_embed(texts):
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                result = self._client.models.embed_content(
                    model=self._embedding_model,
                    contents=batch,
                )
                for emb in result.embeddings:
                    embeddings.append(emb.values)

        return embeddings
