"""
Datacenter Anomaly Detection Agent — Main Entry Point

Starts:
1. Agent core (streaming → detection → alerts → Gemini explainer)
2. RAG pipeline (ChromaDB indexing + retrieval)
3. FastAPI server (REST + WebSocket for frontend)
4. MCP server (optional, for external tool access)

Architecture:
  - Single asyncio event loop (no threading)
  - AgentOrchestrator runs as an asyncio.Task alongside FastAPI
  - All I/O is async (aiosqlite, Gemini API, RAG retrieval)
  - AppContext manages component lifecycle and dependency wiring

Usage:
    python main.py                  # Start agent + API server
    python main.py --fast           # Run without real-time delay
    python main.py --mcp            # Also start MCP server (stdio)
    python main.py --speed 10       # 10× speed
"""

import sys
import asyncio
import signal
import argparse
from pathlib import Path
from typing import Dict, Any, Optional

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config.settings import (
    API_HOST, API_PORT, STREAM_SPEED_MULTIPLIER,
    STEP_SECONDS,
)
from config.logging_config import setup_logging, get_logger
from app_context import AppContext

logger = get_logger("main")


def parse_args():
    parser = argparse.ArgumentParser(description="Datacenter Anomaly Detection Agent")
    parser.add_argument("--fast", action="store_true", help="Run at maximum speed (no delay)")
    parser.add_argument("--speed", type=float, default=None, help="Speed multiplier (e.g., 10 = 10× speed)")
    parser.add_argument("--max-rows", type=int, default=None, help="Limit number of rows to stream")
    parser.add_argument("--mcp", action="store_true", help="Also start MCP server (stdio)")
    parser.add_argument("--port", type=int, default=API_PORT, help="API server port")
    return parser.parse_args()


class AgentOrchestrator:
    """
    Manages the agent detection loop as an asyncio.Task.

    Replaces the old threading.Thread approach — runs on the same
    event loop as FastAPI, eliminating cross-loop communication issues.

    State machine per tick:
      1. Stream snapshot from Parquet
      2. Push to rolling buffer
      3. Run anomaly detection
      4. Process through alert manager
      5. Handle alert events (explain, store, index, broadcast)
      6. Broadcast sensor updates via WebSocket
    """

    def __init__(self, ctx: AppContext, ws_broadcast_fn):
        """
        Args:
            ctx: AppContext with all initialized components.
            ws_broadcast_fn: Async function to broadcast WebSocket messages.
        """
        self._ctx = ctx
        self._broadcast = ws_broadcast_fn
        self._task: Optional[asyncio.Task] = None
        self._running = False

        # Agent state (exposed to API status endpoint)
        self.state = {
            "running": False,
            "ticks": 0,
            "anomalies_detected": 0,
            "buffer_fill": 0,
            "cold_start": True,
            "models_loaded": ctx.detector.is_ready if ctx.detector else False,
            "stream_progress": 0.0,
            "gemini_available": ctx.explainer.is_available if ctx.explainer else False,
        }

    async def start(self) -> None:
        """Start the agent loop as a background asyncio task."""
        self._running = True
        self._task = asyncio.create_task(self._run_loop())
        logger.info("Detection loop started as async task")

    async def stop(self) -> None:
        """Stop the agent loop gracefully."""
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self.state["running"] = False
        logger.info("Detection loop stopped")

    async def _run_loop(self) -> None:
        """Main async agent loop — iterates over streamed snapshots."""
        self.state["running"] = True
        snapshot_sample_interval = 60  # Store sensor snapshot every 60 ticks (~10 min)

        try:
            tick = 0
            async for snapshot in self._ctx.streamer.stream_async():
                if not self._running:
                    break

                await self.tick(tick, snapshot)
                tick += 1

        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Error in detection loop: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.state["running"] = False
            logger.info(f"Stream complete. {self.state['ticks']:,} ticks processed, "
                        f"{self.state['anomalies_detected']} anomalies detected.")

    async def tick(self, tick_num: int, snapshot: Dict[str, Any]) -> None:
        """Process a single tick (one 10-second snapshot)."""
        ctx = self._ctx
        self.state["ticks"] = tick_num
        self.state["stream_progress"] = ctx.streamer.progress
        timestamp = snapshot.get("timestamp_utc", f"tick_{tick_num}")

        # 1. Push to buffer
        ctx.buffer.push(snapshot)
        self.state["buffer_fill"] = ctx.buffer.fill_level
        self.state["cold_start"] = ctx.buffer.is_cold_start

        # 2. Run detection
        detection = ctx.detector.detect(snapshot, ctx.buffer)

        # 3. Process through alert manager
        alert_result = ctx.alert_manager.process_detection(detection, timestamp)

        # 4. Handle alert events
        if alert_result is not None:
            events = alert_result if isinstance(alert_result, list) else [alert_result]
            for alert_event in events:
                await self._handle_alert(alert_event, timestamp)

        # 5. Store sensor snapshot (sampled)
        if tick_num % 60 == 0:
            await ctx.event_store.store_snapshot(
                timestamp, ctx.buffer.get_all_current_sensors()
            )

        # 6. WebSocket: push sensor update
        zone_states = ctx.alert_manager.get_active_subsystems()
        sensors = ctx.buffer.get_all_current_sensors()
        active_count = len(ctx.alert_manager.active_alerts)

        await self._safe_broadcast({
            "type": "sensor_update",
            "tick": tick_num,
            "sensors": sensors,
            "zone_states": zone_states,
            "active_alert_count": active_count,
            "is_anomaly": detection.get("is_anomaly", False),
            "predictive_warning": detection.get("predictive_warning", False),
            "predicted_anomaly_type": detection.get("predicted_anomaly_type", "—"),
            "timestamp_utc": timestamp,
        })

        # Progress logging
        if tick_num > 0 and tick_num % 100 == 0:
            logger.info(f"Tick {tick_num:,} | "
                        f"Progress: {ctx.streamer.progress:.1%} | "
                        f"Anomalies: {self.state['anomalies_detected']} | "
                        f"Active alerts: {active_count}")

    async def _handle_alert(self, alert_event: Dict[str, Any], timestamp: str) -> None:
        """Handle a single alert event (onset, escalation, or resolved)."""
        ctx = self._ctx
        event_type = alert_event.get("event_type", "unknown")

        if event_type == "onset":
            self.state["anomalies_detected"] += 1

            # Get Gemini explanation (async)
            explanation = await ctx.explainer.explain(
                anomaly_id=alert_event["anomaly_id"],
                severity=alert_event["severity"],
                confidence=alert_event["confidence"],
                contributing_sensors=alert_event["contributing_sensors"],
                sensor_values=ctx.buffer.get_all_current_sensors(),
            )
            alert_event["explanation"] = explanation
            ctx.alert_manager.set_explanation(alert_event["anomaly_id"], explanation)

            # Store in event DB (async)
            event_id = await ctx.event_store.store_event(alert_event)
            await ctx.event_store.update_explanation(alert_event["anomaly_id"], explanation)
            
            alert_event["id"] = event_id
            
            # Sync UUID to in-memory active alert
            active_alert = ctx.alert_manager.active_alerts.get(alert_event["anomaly_id"])
            if active_alert:
                active_alert.id = event_id

            # Index in RAG
            ctx.knowledge_store.add_event(
                event_id=event_id,
                anomaly_id=alert_event["anomaly_id"],
                anomaly_name=alert_event.get("anomaly_name", ""),
                subsystem=alert_event.get("subsystem", ""),
                severity=alert_event["severity"],
                confidence=alert_event["confidence"],
                timestamp=timestamp,
                explanation=explanation,
                contributing_sensors=alert_event.get("contributing_sensors", []),
            )

            logger.warning(f"ALERT ONSET: {alert_event['anomaly_id']} — {alert_event.get('anomaly_name', '')} "
                          f"(severity {alert_event['severity']}, confidence {alert_event['confidence']:.0%})")
            logger.info(f"Explanation: {explanation[:120]}...")

            await self._safe_broadcast({"type": "alert", **alert_event})

        elif event_type == "escalation":
            event_id = await ctx.event_store.store_event(alert_event)
            alert_event["id"] = event_id
            await self._safe_broadcast({"type": "alert", **alert_event})
            logger.warning(f"ALERT ESCALATED: {alert_event['anomaly_id']} → severity {alert_event['severity']}")

        elif event_type == "resolved":
            event_id = await ctx.event_store.store_event(alert_event)
            alert_event["id"] = event_id
            await self._safe_broadcast({"type": "alert_resolved", **alert_event})
            logger.info(f"ALERT RESOLVED: {alert_event['anomaly_id']} "
                        f"(duration {alert_event.get('duration_seconds', 0):.0f}s)")

    async def _safe_broadcast(self, msg: Dict[str, Any]) -> None:
        """Broadcast a message via WebSocket, swallowing errors."""
        try:
            await self._broadcast(msg)
        except Exception:
            pass  # No connected clients


async def async_main():
    """Async entry point — initializes everything and starts the server."""
    args = parse_args()

    # Initialize logging first
    setup_logging(level="INFO")

    logger.info("=" * 50)
    logger.info("DATACENTER ANOMALY DETECTION AGENT")
    logger.info("=" * 50)

    # ── Speed config ──
    speed = 0.0 if args.fast else (args.speed or STREAM_SPEED_MULTIPLIER)
    if speed == 0:
        logger.info("Speed: FAST (no delay)")
    else:
        logger.info(f"Speed: {speed}× ({STEP_SECONDS / speed:.1f}s per tick)")

    # ── Initialize AppContext ──
    ctx = AppContext()
    await ctx.initialize(speed_multiplier=speed, max_rows=args.max_rows)

    # ── Import API modules ──
    from api.server import create_app
    from api.routes import alerts as alerts_route
    from api.routes import sensors as sensors_route
    from api.routes import chat as chat_route
    from api.routes import status as status_route
    from api.routes import injection as injection_route
    from api.routes import feedback as feedback_route
    from api import websocket as ws_module

    # ── Create orchestrator ──
    orchestrator = AgentOrchestrator(ctx, ws_module.broadcast)

    # ── Initialize API routes ──
    alerts_route.init(ctx.event_store, ctx.alert_manager)
    sensors_route.init(ctx.buffer, ctx.event_store)
    chat_route.init(ctx.chatbot)
    status_route.init(orchestrator.state)
    injection_route.init(ctx.streamer)
    feedback_route.init(ctx.event_store)

    # ── Create FastAPI app ──
    app = create_app()

    # ── MCP Server (optional) ──
    if args.mcp:
        try:
            from mcp_server.server import init as mcp_init
            mcp_init(
                ctx.buffer, ctx.event_store, ctx.alert_manager,
                ctx.knowledge_store, ctx.retriever, ctx.chatbot,
            )
            logger.info("MCP Server initialized — run separately with: python -m mcp_server.server")
        except ImportError as e:
            logger.warning(f"MCP could not initialize: {e}")

    # ── Start agent as async task ──
    await orchestrator.start()

    # ── Graceful shutdown handler ──
    async def shutdown():
        logger.info("Received stop signal...")
        await orchestrator.stop()
        await ctx.shutdown()

    # ── Start API server (blocks until interrupted) ──
    import uvicorn

    config = uvicorn.Config(
        app,
        host=API_HOST,
        port=args.port,
        log_level="warning",
    )
    server = uvicorn.Server(config)

    logger.info(f"Starting server at http://localhost:{args.port}")
    logger.info(f"Dashboard: http://localhost:{args.port}/")
    logger.info(f"API Docs:  http://localhost:{args.port}/docs")
    logger.info("=" * 50)

    try:
        await server.serve()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        await shutdown()


def main():
    """Synchronous entry point — runs the async main on the event loop."""
    try:
        asyncio.run(async_main())
    except KeyboardInterrupt:
        logger.info("Interrupted by user")


if __name__ == "__main__":
    main()
