import json
import asyncio
from typing import Set, Dict, Any, Optional
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from config.logging_config import get_logger

logger = get_logger("websocket")

router = APIRouter()

# Connected clients
_clients: Set[WebSocket] = set()


async def broadcast(message: Dict[str, Any]) -> None:
    """Broadcast a JSON message to all connected WebSocket clients."""
    if not _clients:
        return

    payload = json.dumps(message, default=str)
    disconnected = set()

    for ws in _clients:
        try:
            await ws.send_text(payload)
        except Exception:
            disconnected.add(ws)

    _clients.difference_update(disconnected)


@router.websocket("/ws/live")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for real-time data push.
    """
    await websocket.accept()

    _clients.add(websocket)
    logger.info(f"Client connected ({len(_clients)} total)")

    try:
        while True:
            # Keep connection alive; client can also send messages
            data = await websocket.receive_text()
            # Handle client messages if needed (e.g., ACK alerts)
            try:
                msg = json.loads(data)
                if msg.get("type") == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
            except json.JSONDecodeError:
                pass
    except WebSocketDisconnect:
        _clients.discard(websocket)
        logger.info(f"Client disconnected ({len(_clients)} total)")
    except Exception:
        _clients.discard(websocket)


def get_client_count() -> int:
    """Get the number of connected WebSocket clients."""
    return len(_clients)
