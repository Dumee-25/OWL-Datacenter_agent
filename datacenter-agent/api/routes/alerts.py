"""
Alert API routes — list, detail, and stats for anomaly events.
"""

from fastapi import APIRouter, Query
from fastapi.responses import StreamingResponse
from typing import Optional
import io

router = APIRouter()

# These will be set by main.py at startup
_event_store = None
_alert_manager = None


def init(event_store, alert_manager):
    global _event_store, _alert_manager
    _event_store = event_store
    _alert_manager = alert_manager


@router.get("/")
async def list_alerts(
    limit: int = Query(20, ge=1, le=100),
    subsystem: Optional[str] = Query(None),
):
    """List recent anomaly events."""
    if _event_store is None:
        return {"error": "Event store not initialized"}

    if subsystem:
        events = await _event_store.get_events_by_subsystem(subsystem, limit)
    else:
        events = await _event_store.get_recent_events(limit)

    return {"events": events, "count": len(events)}


@router.get("/active")
async def active_alerts():
    """Get currently active (unresolved) alerts."""
    if _alert_manager is None:
        return {"error": "Alert manager not initialized"}

    active = {}
    for aid, alert in _alert_manager.active_alerts.items():
        active[aid] = {
            "id": getattr(alert, "id", None),  # Pass down UUID if present
            "anomaly_id": alert.anomaly_id,
            "anomaly_name": alert.anomaly_name,
            "subsystem": alert.subsystem,
            "severity": alert.severity,
            "confidence": alert.confidence,
            "contributing_sensors": alert.contributing_sensors,
            "onset_timestamp": alert.onset_timestamp,
            "tick_count": alert.tick_count,
            "explanation": alert.explanation,
            "acknowledged": getattr(alert, "acknowledged", 0),
            "ack_notes": getattr(alert, "ack_notes", ""),
            "ack_timestamp": getattr(alert, "ack_timestamp", ""),
        }

    return {"active_alerts": active, "count": len(active)}


@router.get("/stats")
async def alert_stats():
    """Get aggregated anomaly statistics."""
    if _event_store is None:
        return {"error": "Event store not initialized"}

    return await _event_store.get_anomaly_stats()


@router.get("/history")
async def alert_history(
    start: str = Query(..., description="Start time (ISO format)"),
    end: str = Query(..., description="End time (ISO format)"),
    subsystem: Optional[str] = Query(None),
):
    """Get anomaly events within a time range."""
    if _event_store is None:
        return {"error": "Event store not initialized"}

    events = await _event_store.get_events_by_time_range(start, end, subsystem)
    return {"events": events, "count": len(events)}


@router.get("/reports/summary")
async def download_summary_report(subsystem: Optional[str] = None):
    """Generate and download an operational summary and trends PDF report."""
    if _event_store is None:
        return {"error": "Event store not initialized"}

    try:
        from api.reports import PDFReportGenerator
        from datetime import datetime
        pdf_data = await PDFReportGenerator.generate_summary_report(_event_store, subsystem)
        
        sub_label = f"_{subsystem.upper()}" if subsystem else ""
        filename = f"Operations_Report{sub_label}_{datetime.utcnow().strftime('%Y-%m-%d')}.pdf"
        
        return StreamingResponse(
            io.BytesIO(pdf_data),
            media_type="application/pdf",
            headers={"Content-Disposition": f"attachment; filename={filename}"}
        )
    except Exception as e:
        return {"error": f"Failed to generate report: {str(e)}"}


@router.get("/{event_id}")
async def get_alert(event_id: str):
    """Get a specific event by UUID."""
    if _event_store is None:
        return {"error": "Event store not initialized"}

    event = await _event_store.get_event_by_id(event_id)
    if event is None:
        return {"error": "Event not found"}

    return event


@router.get("/{event_id}/report")
async def download_alert_report(event_id: str):
    """Generate and download a PDF report for a specific anomaly event."""
    if _event_store is None:
        return {"error": "Event store not initialized"}

    event = await _event_store.get_event_by_id(event_id)
    if event is None:
        return {"error": "Event not found"}

    # Generate the PDF in memory
    try:
        from api.reports import PDFReportGenerator
        pdf_data = PDFReportGenerator.generate_rca_report(event)
        
        # Safe filename conversion
        safe_time = event['timestamp_utc'].replace(':', '-').replace(' ', '_')
        filename = f"RCA_Report_{event['anomaly_id']}_{safe_time}.pdf"
        
        return StreamingResponse(
            io.BytesIO(pdf_data),
            media_type="application/pdf",
            headers={"Content-Disposition": f"attachment; filename={filename}"}
        )
    except Exception as e:
        return {"error": f"Failed to generate report: {str(e)}"}


from pydantic import BaseModel

class AckRequest(BaseModel):
    notes: str = ""

@router.post("/{event_id}/ack")
async def acknowledge_alert(event_id: str, request: AckRequest):
    """Acknowledge an anomaly event by ID."""
    if _event_store is None:
        return {"error": "Event store not initialized"}

    success = await _event_store.acknowledge_event(event_id, request.notes)

    # Sync with in-memory AlertManager if active
    if success and _alert_manager is not None:
        event = await _event_store.get_event_by_id(event_id)
        if event:
            from datetime import datetime, timezone
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            _alert_manager.acknowledge_alert(event["anomaly_id"], request.notes, ts)

    return {"success": success}
