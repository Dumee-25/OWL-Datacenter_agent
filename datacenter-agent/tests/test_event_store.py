import pytest
import json
from unittest.mock import MagicMock
from agent.event_store import AsyncEventStore

@pytest.mark.asyncio
async def test_store_and_retrieve_event(event_store):
    """Test storing and retrieving an event from the store."""
    event = {
        "event_type": "onset",
        "anomaly_id": "PWR-001",
        "anomaly_name": "Utility Grid Failure",
        "subsystem": "POWER",
        "severity": 2,
        "confidence": 0.85,
        "contributing_sensors": ["pwr_utility_voltage_v"],
        "timestamp_utc": "2026-06-10T12:00:00Z",
        "duration_seconds": None,
        "tick_count": None,
        "peak_severity": 2,
        "peak_confidence": 0.85,
        "explanation": "Simulated outage explanation"
    }
    
    # Store event
    event_id = await event_store.store_event(event)
    assert event_id is not None
    
    # Retrieve event by ID
    retrieved = await event_store.get_event_by_id(event_id)
    assert retrieved is not None
    assert retrieved["id"] == event_id
    assert retrieved["anomaly_id"] == "PWR-001"
    assert retrieved["subsystem"] == "POWER"
    assert retrieved["acknowledged"] == 0
    assert json.loads(retrieved["contributing_sensors"]) == ["pwr_utility_voltage_v"]

@pytest.mark.asyncio
async def test_update_explanation(event_store):
    """Test updating the explanation for the most recent event."""
    event = {
        "event_type": "onset",
        "anomaly_id": "THERM-001",
        "anomaly_name": "HVAC Fan Failure",
        "subsystem": "THERMAL",
        "severity": 1,
        "confidence": 0.75,
        "timestamp_utc": "2026-06-10T12:05:00Z",
        "explanation": "Original explanation"
    }
    
    event_id = await event_store.store_event(event)
    
    # Update explanation
    new_explanation = "Updated explanation via Gemini analysis"
    await event_store.update_explanation("THERM-001", new_explanation)
    
    # Verify
    retrieved = await event_store.get_event_by_id(event_id)
    assert retrieved["explanation"] == new_explanation

@pytest.mark.asyncio
async def test_acknowledge_event(event_store):
    """Test alert acknowledgment and status changes."""
    event = {
        "event_type": "onset",
        "anomaly_id": "IT-001",
        "anomaly_name": "DDoS Network Spike",
        "subsystem": "IT",
        "severity": 2,
        "confidence": 0.90,
        "timestamp_utc": "2026-06-10T12:10:00Z"
    }
    
    event_id = await event_store.store_event(event)
    
    # Acknowledge event
    ack_notes = "Investigating connection logs"
    success = await event_store.acknowledge_event(event_id, notes=ack_notes)
    assert success
    
    # Retrieve and check
    retrieved = await event_store.get_event_by_id(event_id)
    assert retrieved["acknowledged"] == 1
    assert retrieved["ack_notes"] == ack_notes
    assert retrieved["ack_timestamp"] is not None
    
    # Check unacknowledged list (should be empty now)
    unack = await event_store.get_unacknowledged_events()
    assert len(unack) == 0

@pytest.mark.asyncio
async def test_store_and_retrieve_sensor_snapshots(event_store, sample_snapshot):
    """Test storing and querying sensor snapshots."""
    # Store snapshot
    await event_store.store_snapshot("2026-06-10T12:00:00Z", sample_snapshot)
    await event_store.store_snapshot("2026-06-10T12:01:00Z", sample_snapshot)
    
    # Retrieve recent
    snapshots = await event_store.get_recent_sensor_snapshots(limit=5)
    assert len(snapshots) == 2
    assert snapshots[0]["timestamp_utc"] == "2026-06-10T12:00:00Z"
    assert snapshots[0]["pwr_ups_load_pct"] == 42.5
    
    # Retrieve history
    history = await event_store.get_sensor_history("2026-06-10T11:59:00Z", "2026-06-10T12:00:30Z")
    assert len(history) == 1
    assert history[0]["timestamp_utc"] == "2026-06-10T12:00:00Z"
