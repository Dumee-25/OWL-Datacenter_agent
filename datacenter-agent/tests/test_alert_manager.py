import pytest
import time
from agent.alert_manager import AlertManager, ActiveAlert
from config.settings import ALERT_RESOLUTION_WINDOW

def test_alert_manager_onset():
    """Test that alert manager correctly registers new anomaly onset."""
    manager = AlertManager()
    
    detection = {
        "is_anomaly": True,
        "anomaly_id": "PWR-001",
        "anomaly_name": "Utility Grid Failure",
        "subsystem": "POWER",
        "severity": 1,
        "confidence": 0.80,
        "contributing_sensors": ["pwr_utility_voltage_v"]
    }
    
    event = manager.process_detection(detection, "2026-06-10T12:00:00Z")
    
    assert event is not None
    assert event["event_type"] == "onset"
    assert event["anomaly_id"] == "PWR-001"
    assert event["severity"] == 1
    assert "PWR-001" in manager.active_alerts

def test_alert_manager_escalation():
    """Test severity escalation on active alert."""
    manager = AlertManager()
    
    detection_1 = {
        "is_anomaly": True,
        "anomaly_id": "THERM-002",
        "anomaly_name": "Chilled Water Leak",
        "subsystem": "THERMAL",
        "severity": 1,
        "confidence": 0.70
    }
    
    manager.process_detection(detection_1, "2026-06-10T12:00:00Z")
    
    # Send another detection with HIGHER severity
    detection_2 = {
        "is_anomaly": True,
        "anomaly_id": "THERM-002",
        "anomaly_name": "Chilled Water Leak",
        "subsystem": "THERMAL",
        "severity": 2,
        "confidence": 0.95
    }
    
    event = manager.process_detection(detection_2, "2026-06-10T12:00:10Z")
    
    assert event is not None
    assert event["event_type"] == "escalation"
    assert event["severity"] == 2
    assert manager.active_alerts["THERM-002"].severity == 2

def test_alert_manager_resolution():
    """Test that alert gets resolved after consecutive normal ticks."""
    manager = AlertManager()
    
    detection = {
        "is_anomaly": True,
        "anomaly_id": "IT-001",
        "anomaly_name": "DDoS Network Spike",
        "subsystem": "IT",
        "severity": 2,
        "confidence": 0.90
    }
    
    manager.process_detection(detection, "2026-06-10T12:00:00Z")
    assert "IT-001" in manager.active_alerts
    
    # Process normal ticks up to ALERT_RESOLUTION_WINDOW - 1
    for i in range(ALERT_RESOLUTION_WINDOW - 1):
        normal_detection = {"is_anomaly": False, "anomaly_id": "NORMAL"}
        events = manager.process_detection(normal_detection, f"tick_{i}")
        assert not events or len(events) == 0
        assert "IT-001" in manager.active_alerts
        
    # The final tick should trigger resolution
    normal_detection = {"is_anomaly": False, "anomaly_id": "NORMAL"}
    events = manager.process_detection(normal_detection, "resolution_tick")
    
    assert events is not None
    assert len(events) == 1
    assert events[0]["event_type"] == "resolved"
    assert events[0]["anomaly_id"] == "IT-001"
    assert "IT-001" not in manager.active_alerts
    assert len(manager.resolved_history) == 1
