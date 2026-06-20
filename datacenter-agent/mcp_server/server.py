"""
MCP Server — exposes datacenter tools, resources, and prompts via
Model Context Protocol.

Refactored as DatacenterMCPServer class:
  - No module-level globals — all dependencies injected via constructor
  - All tools are async def
  - Resource templates for parameterized URIs
  - MCP prompts for reusable prompt templates
  - Internal _get_enriched_context() for tool composition

Run standalone:    python -m mcp_server.server
Connect via stdio: used by Claude Desktop, Cursor, or custom MCP clients.
"""

import json
import sys
from pathlib import Path
from typing import Optional

# Ensure project root is on sys.path (needed for standalone: python -m mcp_server.server)
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from mcp.server.fastmcp import FastMCP

try:
    from config.settings import MCP_SERVER_NAME, ANOMALY_NAMES, ANOMALY_SUBSYSTEM
except ImportError:
    MCP_SERVER_NAME = "datacenter-agent"
    ANOMALY_NAMES = {}
    ANOMALY_SUBSYSTEM = {}


class DatacenterMCPServer:
    """
    MCP server wrapping all datacenter agent capabilities.

    Eliminates module-level globals by accepting all dependencies
    via constructor injection.

    Provides:
      - 9 async tools (sensors, alerts, RAG, chatbot)
      - 6 resources (3 static + 3 parameterized templates)
      - 3 prompt templates (diagnose, explain, summarize)
    """

    def __init__(
        self,
        buffer,
        event_store,
        alert_manager,
        knowledge_store,
        retriever,
        chatbot,
    ):
        self._buffer = buffer
        self._event_store = event_store
        self._alert_manager = alert_manager
        self._knowledge_store = knowledge_store
        self._retriever = retriever
        self._chatbot = chatbot

        self.mcp = FastMCP(MCP_SERVER_NAME)
        self._register_tools()
        self._register_resources()
        self._register_prompts()
        try:
            from config.logging_config import get_logger
            logger = get_logger("mcp")
            logger.info("DatacenterMCPServer initialized with all components")
        except ImportError:
            print("[MCP Server] DatacenterMCPServer initialized with all components")

    # ═══════════════════════════════════════════
    # INTERNAL HELPER
    # ═══════════════════════════════════════════

    async def _get_enriched_context(self, query: str) -> dict:
        """
        Internal method used by multiple tools to gather enriched context.
        Combines active alerts with RAG knowledge retrieval.
        """
        alerts_data = self._get_active_alerts_data()
        knowledge = await self._retriever.retrieve_raw(query)
        return {
            "active_alerts": alerts_data,
            "knowledge": [
                {
                    "document": r["document"],
                    "collection": r["collection"],
                    "relevance": round(max(0, 1 - r.get("distance", 0)), 3),
                }
                for r in knowledge
            ],
        }

    def _get_active_alerts_data(self) -> dict:
        """Get active alerts as a serializable dict."""
        if self._alert_manager is None:
            return {}
        active = {}
        for aid, alert in self._alert_manager.active_alerts.items():
            active[aid] = {
                "anomaly_id": alert.anomaly_id,
                "anomaly_name": alert.anomaly_name,
                "subsystem": alert.subsystem,
                "severity": alert.severity,
                "confidence": alert.confidence,
                "contributing_sensors": alert.contributing_sensors,
                "onset_timestamp": alert.onset_timestamp,
                "tick_count": alert.tick_count,
                "explanation": alert.explanation,
            }
        return active

    # ═══════════════════════════════════════════
    # TOOL REGISTRATION
    # ═══════════════════════════════════════════

    def _register_tools(self):
        """Register all MCP tools."""

        # ── Sensor Tools ──

        @self.mcp.tool()
        async def get_current_sensors() -> str:
            """Get latest readings from all 37 datacenter sensors including timestamp and buffer state."""
            if self._buffer is None:
                return json.dumps({"error": "Buffer not initialized"})

            sensors = self._buffer.get_all_current_sensors()
            snapshot = self._buffer.get_current_snapshot()

            return json.dumps({
                "sensors": sensors,
                "timestamp_utc": snapshot.get("timestamp_utc", "") if snapshot else "",
                "buffer_fill": self._buffer.fill_level,
                "cold_start": self._buffer.is_cold_start,
            }, default=str)

        @self.mcp.tool()
        async def get_sensor_history(sensor_name: str, start: str, end: str) -> str:
            """Get time-series data for a specific sensor within a time range.

            Args:
                sensor_name: Name of the sensor (e.g., 'env_cold_aisle_temp_c')
                start: Start time in ISO format
                end: End time in ISO format
            """
            if self._event_store is None:
                return json.dumps({"error": "Event store not initialized"})

            snapshots = await self._event_store.get_sensor_history(start, end, limit=500)

            series = []
            for snap in snapshots:
                if sensor_name in snap:
                    series.append({
                        "timestamp_utc": snap.get("timestamp_utc", ""),
                        "value": snap[sensor_name],
                    })

            return json.dumps({"sensor": sensor_name, "data": series, "count": len(series)}, default=str)

        @self.mcp.tool()
        async def get_system_status() -> str:
            """Get current agent system status including buffer state, model status, and connection info."""
            if self._buffer is None:
                return json.dumps({"status": "not_initialized"})

            active_count = len(self._alert_manager.active_alerts) if self._alert_manager else 0

            return json.dumps({
                "status": "running",
                "buffer_fill": self._buffer.fill_level,
                "cold_start": self._buffer.is_cold_start,
                "active_alerts": active_count,
                "knowledge_stats": self._knowledge_store.get_stats() if self._knowledge_store else {},
            }, default=str)

        # ── Alert Tools ──

        @self.mcp.tool()
        async def get_active_alerts() -> str:
            """Get currently active (unresolved) anomaly alerts with severity, confidence, and Gemini explanation."""
            if self._alert_manager is None:
                return json.dumps({"error": "Alert manager not initialized"})

            active = self._get_active_alerts_data()
            return json.dumps({"active_alerts": active, "count": len(active)}, default=str)

        @self.mcp.tool()
        async def get_anomaly_history(start: str, end: str, subsystem: Optional[str] = None) -> str:
            """Get past anomaly events filtered by time range and optionally by subsystem.

            Args:
                start: Start time in ISO format
                end: End time in ISO format
                subsystem: Optional filter — POWER, THERMAL, IT, ENVIRONMENTAL, SECURITY
            """
            if self._event_store is None:
                return json.dumps({"error": "Event store not initialized"})

            events = await self._event_store.get_events_by_time_range(start, end, subsystem)
            return json.dumps({"events": events[:50], "total": len(events)}, default=str)

        @self.mcp.tool()
        async def get_alert_details(event_id: str) -> str:
            """Get full details of a specific anomaly event by its UUID.

            Args:
                event_id: The UUID of the event
            """
            if self._event_store is None:
                return json.dumps({"error": "Event store not initialized"})

            event = await self._event_store.get_event_by_id(event_id)
            if event is None:
                return json.dumps({"error": f"Event '{event_id}' not found"})

            return json.dumps(event, default=str)

        @self.mcp.tool()
        async def get_anomaly_stats() -> str:
            """Get aggregated anomaly statistics — total counts by type, subsystem, and severity."""
            if self._event_store is None:
                return json.dumps({"error": "Event store not initialized"})

            stats = await self._event_store.get_anomaly_stats()
            return json.dumps(stats, default=str)

        # ── RAG / Knowledge Tools ──

        @self.mcp.tool()
        async def search_knowledge(query: str, top_k: int = 5) -> str:
            """Search the datacenter knowledge base for relevant events, sensor docs, anomaly rules, and procedures.

            Args:
                query: Natural language search query
                top_k: Number of results to return (default 5)
            """
            if self._retriever is None:
                return json.dumps({"error": "RAG retriever not initialized"})

            results = await self._retriever.retrieve_raw(query, top_k=top_k)

            formatted = []
            for r in results:
                formatted.append({
                    "document": r["document"],
                    "collection": r["collection"],
                    "relevance": round(max(0, 1 - r.get("distance", 0)), 3),
                    "metadata": r.get("metadata", {}),
                })

            return json.dumps({"results": formatted, "count": len(formatted)}, default=str)

        @self.mcp.tool()
        async def ask_chatbot(message: str) -> str:
            """Ask the datacenter AI assistant a question. Uses RAG + Gemini for context-aware responses.

            Args:
                message: Your question about datacenter status, history, sensors, or procedures
            """
            if self._chatbot is None:
                return json.dumps({"error": "Chatbot not initialized"})

            result = await self._chatbot.chat(message)
            return json.dumps(result, default=str)

    # ═══════════════════════════════════════════
    # RESOURCE REGISTRATION
    # ═══════════════════════════════════════════

    def _register_resources(self):
        """Register all MCP resources (static + parameterized templates)."""

        # ── Static Resources ──

        @self.mcp.resource("dc://sensors/current")
        async def sensor_resource() -> str:
            """Current sensor readings from the datacenter."""
            if self._buffer is None:
                return json.dumps({"error": "not initialized"})
            return json.dumps(self._buffer.get_all_current_sensors(), default=str)

        @self.mcp.resource("dc://alerts/active")
        async def alerts_resource() -> str:
            """Currently active anomaly alerts."""
            if self._alert_manager is None:
                return json.dumps({"error": "not initialized"})
            active = {aid: {"name": a.anomaly_name, "severity": a.severity}
                      for aid, a in self._alert_manager.active_alerts.items()}
            return json.dumps(active, default=str)

        @self.mcp.resource("dc://status")
        async def status_resource() -> str:
            """System status overview."""
            return json.dumps({
                "buffer_fill": self._buffer.fill_level if self._buffer else 0,
                "active_alerts": len(self._alert_manager.active_alerts) if self._alert_manager else 0,
            }, default=str)

        # ── Parameterized Resource Templates ──

        @self.mcp.resource("dc://sensors/{sensor_name}")
        async def sensor_detail(sensor_name: str) -> str:
            """Get detailed information about a specific sensor."""
            if self._buffer is None:
                return json.dumps({"error": "not initialized"})

            value = self._buffer.get_latest(sensor_name)
            history = self._buffer.get_last_n(sensor_name, n=30)  # Last 5 minutes

            return json.dumps({
                "sensor_name": sensor_name,
                "current_value": value,
                "recent_history": history,
                "history_length": len(history),
            }, default=str)

        @self.mcp.resource("dc://alerts/{event_id}")
        async def alert_detail(event_id: str) -> str:
            """Get full details of a specific anomaly event."""
            if self._event_store is None:
                return json.dumps({"error": "not initialized"})

            event = await self._event_store.get_event_by_id(event_id)
            if event is None:
                return json.dumps({"error": f"Event '{event_id}' not found"})

            return json.dumps(event, default=str)

        @self.mcp.resource("dc://history/{subsystem}")
        async def subsystem_history(subsystem: str) -> str:
            """Get recent event history for a specific subsystem."""
            if self._event_store is None:
                return json.dumps({"error": "not initialized"})

            events = await self._event_store.get_events_by_subsystem(subsystem, limit=20)
            return json.dumps({
                "subsystem": subsystem,
                "events": events,
                "count": len(events),
            }, default=str)

    # ═══════════════════════════════════════════
    # PROMPT REGISTRATION
    # ═══════════════════════════════════════════

    def _register_prompts(self):
        """Register reusable MCP prompt templates."""

        @self.mcp.prompt()
        def diagnose_anomaly(anomaly_id: str) -> str:
            """Generate a diagnostic prompt for a specific anomaly type."""
            anomaly_name = ANOMALY_NAMES.get(anomaly_id, "Unknown Anomaly")
            subsystem = ANOMALY_SUBSYSTEM.get(anomaly_id, "UNKNOWN")

            return (
                f"Diagnose the following datacenter anomaly:\n\n"
                f"Anomaly ID: {anomaly_id}\n"
                f"Name: {anomaly_name}\n"
                f"Subsystem: {subsystem}\n\n"
                f"Please analyze:\n"
                f"1. Root cause analysis — what could trigger this anomaly?\n"
                f"2. Impact assessment — what systems/services are at risk?\n"
                f"3. Diagnostic steps — how to confirm the root cause\n"
                f"4. Remediation actions — ordered by priority\n"
                f"5. Prevention — how to avoid recurrence\n\n"
                f"Use the available tools to get current sensor readings and "
                f"historical events for context."
            )

        @self.mcp.prompt()
        def explain_sensor(sensor_name: str) -> str:
            """Generate an explainer prompt for a sensor's behavior."""
            return (
                f"Explain the datacenter sensor '{sensor_name}':\n\n"
                f"1. What does this sensor measure?\n"
                f"2. What is its normal operating range?\n"
                f"3. What anomalies can it indicate when out of range?\n"
                f"4. What other sensors is it correlated with?\n"
                f"5. What actions should be taken if it goes out of range?\n\n"
                f"Use the search_knowledge tool to find relevant documentation, "
                f"and get_current_sensors to see its current reading."
            )

        @self.mcp.prompt()
        def datacenter_summary() -> str:
            """Generate a full status summary prompt."""
            return (
                "Generate a comprehensive datacenter status report:\n\n"
                "1. **System Health**: Get current sensor readings and identify "
                "any values outside normal ranges.\n"
                "2. **Active Alerts**: List all currently active anomaly alerts "
                "with severity and duration.\n"
                "3. **Recent Events**: Summarize anomaly events from the last hour.\n"
                "4. **Risk Assessment**: Identify any developing trends or "
                "correlated anomalies.\n"
                "5. **Recommendations**: Suggest prioritized actions.\n\n"
                "Use get_current_sensors, get_active_alerts, get_anomaly_stats, "
                "and search_knowledge tools to gather the data."
            )


# ═══════════════════════════════════════════════
# Module-level compatibility + Standalone entry point
# ═══════════════════════════════════════════════

# Module-level mcp instance for standalone use
_server_instance: Optional[DatacenterMCPServer] = None
mcp: Optional[FastMCP] = None


def init(buffer, event_store, alert_manager, knowledge_store, retriever, chatbot):
    """Initialize MCP server with references to agent components."""
    global _server_instance, mcp
    _server_instance = DatacenterMCPServer(
        buffer=buffer,
        event_store=event_store,
        alert_manager=alert_manager,
        knowledge_store=knowledge_store,
        retriever=retriever,
        chatbot=chatbot,
    )
    mcp = _server_instance.mcp


if __name__ == "__main__":
    # Standalone mode — create a minimal FastMCP for stdio transport
    standalone_mcp = FastMCP(MCP_SERVER_NAME)
    standalone_mcp.run(transport="stdio")
