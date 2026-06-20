"""
Sensor API routes — current readings and historical data.
"""

from fastapi import APIRouter, Query
from typing import Optional

router = APIRouter()

_buffer = None
_event_store = None


def init(buffer, event_store):
    global _buffer, _event_store
    _buffer = buffer
    _event_store = event_store


@router.get("/current")
async def current_sensors():
    """Get the latest sensor readings from the rolling buffer."""
    if _buffer is None:
        return {"error": "Buffer not initialized"}

    sensors = _buffer.get_all_current_sensors()
    snapshot = _buffer.get_current_snapshot()

    return {
        "sensors": sensors,
        "timestamp_utc": snapshot.get("timestamp_utc", "") if snapshot else "",
        "buffer_fill": _buffer.fill_level,
        "cold_start": _buffer.is_cold_start,
    }


@router.get("/history")
async def sensor_history(
    start: str = Query(..., description="Start time (ISO format)"),
    end: str = Query(..., description="End time (ISO format)"),
    limit: int = Query(500, ge=1, le=5000),
):
    """Get historical sensor snapshots from the database."""
    if _event_store is None:
        return {"error": "Event store not initialized"}

    snapshots = await _event_store.get_sensor_history(start, end, limit)
    return {"snapshots": snapshots, "count": len(snapshots)}
