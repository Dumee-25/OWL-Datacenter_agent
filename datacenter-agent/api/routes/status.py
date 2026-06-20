"""
Status API route — system health, agent state, and AI performance metrics.
"""

from fastapi import APIRouter
from metrics import metrics

router = APIRouter()

_agent_state = None


def init(agent_state):
    global _agent_state
    _agent_state = agent_state


@router.get("/")
async def system_status():
    """
    Get current system status including AI cost and performance metrics.

    Returns agent state, WebSocket client count, and a full breakdown of:
      - Gemini API call counts, token usage, and estimated USD cost per caller
      - ML inference latency (Isolation Forest + LSTM Autoencoder)
      - Total estimated API cost since startup
    """
    if _agent_state is None:
        return {"status": "not_initialized"}

    from api.websocket import get_client_count

    return {
        "status": "running" if _agent_state.get("running", False) else "stopped",
        "agent": {
            "ticks_processed": _agent_state.get("ticks", 0),
            "anomalies_detected": _agent_state.get("anomalies_detected", 0),
            "buffer_fill": _agent_state.get("buffer_fill", 0),
            "cold_start": _agent_state.get("cold_start", True),
            "models_loaded": _agent_state.get("models_loaded", False),
            "stream_progress": _agent_state.get("stream_progress", 0.0),
        },
        "websocket_clients": get_client_count(),
        "gemini_available": _agent_state.get("gemini_available", False),
        "metrics": metrics.snapshot(),
    }
