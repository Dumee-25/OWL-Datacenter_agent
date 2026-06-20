"""
Gemini Chatbot (v2) — RAG-enhanced chatbot using ChromaDB context retrieval.
Uses GeminiClient via composition for async, non-blocking API calls.
"""

from typing import Dict, Any, Optional, AsyncIterator

from config.settings import (
    GEMINI_CHATBOT_SYSTEM_PROMPT,
)
from rag.retriever import RAGRetriever


class GeminiChatbot:
    """
    RAG-enhanced Gemini chatbot for datacenter queries.
    Retrieves relevant context from ChromaDB and injects it into
    the Gemini prompt for context-aware responses.

    Uses a shared GeminiClient injected via constructor.
    """

    def __init__(
        self,
        retriever: RAGRetriever,
        gemini_client=None,
        buffer=None,
        alert_manager=None,
    ):
        """
        Args:
            retriever: RAGRetriever for context retrieval.
            gemini_client: Shared GeminiClient instance.
            buffer: RollingBuffer for live sensor data.
            alert_manager: AlertManager for active alerts.
        """
        self._retriever = retriever
        self._client = gemini_client
        self._buffer = buffer
        self._alert_manager = alert_manager
        self._history = []

    @property
    def is_available(self) -> bool:
        return self._client is not None and self._client.is_available

    def clear_history(self) -> None:
        """Clear the conversational memory."""
        self._history = []

    async def chat(self, message: str) -> Dict[str, Any]:
        """
        Process a user message using RAG + Gemini (async).

        1. Retrieve relevant context from ChromaDB
        2. Get live state and database summaries
        3. Build enriched prompt and detect report generation intent
        4. Send to Gemini
        5. Return response, appending a PDF report download link if requested
        """
        if not self.is_available:
            return {
                "response": "Chatbot is not available. Please set GEMINI_API_KEY in your .env file.",
                "sources": [],
            }

        # Check if the user is asking to generate/download an operations/trend report
        msg_lower = message.lower()
        report_keywords = [
            "generate report", "download report", "summary report", 
            "trend report", "pdf report", "ops report", "operations report",
            "get report", "create report"
        ]
        is_report_request = any(kw in msg_lower for kw in report_keywords)
        
        # Subsystem detection
        subsystem_param = ""
        if "power" in msg_lower or "pwr" in msg_lower or "battery" in msg_lower:
            subsystem_param = "?subsystem=power"
        elif "cooling" in msg_lower or "hvac" in msg_lower or "thermal" in msg_lower or "temp" in msg_lower:
            subsystem_param = "?subsystem=cooling"
        elif "it" in msg_lower or "cpu" in msg_lower or "network" in msg_lower:
            subsystem_param = "?subsystem=it"
        elif "environmental" in msg_lower or "env" in msg_lower or "leak" in msg_lower:
            subsystem_param = "?subsystem=environmental"

        # Get live state for context injection
        live_sensors = self._buffer.get_all_current_sensors() if self._buffer else None

        active_alerts = {}
        if self._alert_manager:
            for aid, alert in self._alert_manager.active_alerts.items():
                active_alerts[aid] = {
                    "anomaly_name": alert.anomaly_name,
                    "subsystem": alert.subsystem,
                    "severity": alert.severity,
                    "confidence": alert.confidence,
                }

        # Build RAG-enriched prompt and retrieve unique sources in a single pass
        full_prompt, sources = await self._retriever.build_chatbot_prompt_and_sources(
            user_message=message,
            system_prompt="",  # System instruction sent via GenerateContentConfig
            live_sensors=live_sensors,
            active_alerts=active_alerts if active_alerts else None,
        )

        history_context = ""
        if self._history:
            history_context = "## Conversation History:\n"
            for turn in self._history:
                role = "User" if turn["role"] == "user" else "OWL"
                history_context += f"{role}: {turn['content']}\n"
            history_context += "\n"

        if history_context:
            full_prompt = history_context + full_prompt

        try:
            text = await self._client.generate(
                prompt=full_prompt,
                system_instruction=GEMINI_CHATBOT_SYSTEM_PROMPT,
                _caller="chatbot",
            )
            if not text:
                text = "I couldn't process that request."

            # Append PDF report link if requested
            if is_report_request:
                sub_label = f" {subsystem_param.split('=')[1].upper()}" if subsystem_param else ""
                report_link = f"\n\n📥 **[Download Operations & Trend{sub_label} Report (PDF)](http://localhost:8000/api/alerts/reports/summary{subsystem_param})**"
                text += report_link
                # Add Report Database to sources
                if "SQLite Event Database" not in sources:
                    sources.append("SQLite Event Database")

            # Append to history
            self._history.append({"role": "user", "content": message})
            self._history.append({"role": "assistant", "content": text})
            if len(self._history) > 20:
                self._history = self._history[-20:]

            return {
                "response": text,
                "sources": sources,
            }

        except Exception as e:
            return {
                "response": f"Error processing your request: {str(e)}",
                "sources": [],
            }

    async def chat_stream(self, message: str) -> AsyncIterator[dict]:
        """
        Process a user message using RAG + Gemini with chunked SSE streaming (async).
        """
        if not self.is_available:
            yield {
                "token": "Chatbot is not available. Please set GEMINI_API_KEY in your .env file.",
                "done": True,
                "sources": [],
            }
            return

        # Check if the user is asking to generate/download an operations/trend report
        msg_lower = message.lower()
        report_keywords = [
            "generate report", "download report", "summary report", 
            "trend report", "pdf report", "ops report", "operations report",
            "get report", "create report"
        ]
        is_report_request = any(kw in msg_lower for kw in report_keywords)
        
        # Subsystem detection
        subsystem_param = ""
        if "power" in msg_lower or "pwr" in msg_lower or "battery" in msg_lower:
            subsystem_param = "?subsystem=power"
        elif "cooling" in msg_lower or "hvac" in msg_lower or "thermal" in msg_lower or "temp" in msg_lower:
            subsystem_param = "?subsystem=cooling"
        elif "it" in msg_lower or "cpu" in msg_lower or "network" in msg_lower:
            subsystem_param = "?subsystem=it"
        elif "environmental" in msg_lower or "env" in msg_lower or "leak" in msg_lower:
            subsystem_param = "?subsystem=environmental"

        # Get live state for context injection
        live_sensors = self._buffer.get_all_current_sensors() if self._buffer else None

        active_alerts = {}
        if self._alert_manager:
            for aid, alert in self._alert_manager.active_alerts.items():
                active_alerts[aid] = {
                    "anomaly_name": alert.anomaly_name,
                    "subsystem": alert.subsystem,
                    "severity": alert.severity,
                    "confidence": alert.confidence,
                }

        # Build RAG-enriched prompt and retrieve unique sources in a single pass
        full_prompt, sources = await self._retriever.build_chatbot_prompt_and_sources(
            user_message=message,
            system_prompt="",  # System instruction sent via GenerateContentConfig
            live_sensors=live_sensors,
            active_alerts=active_alerts if active_alerts else None,
        )

        history_context = ""
        if self._history:
            history_context = "## Conversation History:\n"
            for turn in self._history:
                role = "User" if turn["role"] == "user" else "OWL"
                history_context += f"{role}: {turn['content']}\n"
            history_context += "\n"

        if history_context:
            full_prompt = history_context + full_prompt

        full_response_text = ""
        try:
            async for chunk in self._client.generate_stream(
                prompt=full_prompt,
                system_instruction=GEMINI_CHATBOT_SYSTEM_PROMPT,
                _caller="chatbot",
            ):
                full_response_text += chunk
                yield {"token": chunk, "done": False}

            # Append PDF report link if requested
            if is_report_request:
                sub_label = f" {subsystem_param.split('=')[1].upper()}" if subsystem_param else ""
                report_link = f"\n\n📥 **[Download Operations & Trend{sub_label} Report (PDF)](http://localhost:8000/api/alerts/reports/summary{subsystem_param})**"
                full_response_text += report_link
                yield {"token": report_link, "done": False}
                if "SQLite Event Database" not in sources:
                    sources.append("SQLite Event Database")

            # Final token package yielding the sources
            yield {"token": "", "done": True, "sources": sources}

            # Append to history
            self._history.append({"role": "user", "content": message})
            self._history.append({"role": "assistant", "content": full_response_text})
            if len(self._history) > 20:
                self._history = self._history[-20:]

        except Exception as e:
            err_msg = f"Error processing your request: {str(e)}"
            yield {"token": err_msg, "done": True, "sources": []}
