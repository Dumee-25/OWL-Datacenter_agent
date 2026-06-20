import pytest
import numpy as np
from unittest.mock import MagicMock
from agent.detector import AnomalyDetector
from agent.buffer import RollingBuffer

def test_anomaly_detector_initialization():
    """Test detector initialization state."""
    detector = AnomalyDetector()
    assert not detector._loaded
    assert not detector.is_ready

def test_anomaly_detector_mocked_normal(sample_snapshot):
    """Test detection on normal telemetry with mocked models."""
    detector = AnomalyDetector()
    detector._loaded = True
    
    # Mock Isolation Forest model
    mock_if = MagicMock()
    # decision_function returning high score (meaning normal, e.g. positive)
    mock_if.decision_function.return_value = np.array([0.5])
    detector._if_model = mock_if
    
    # Mock scaler
    mock_scaler = MagicMock()
    mock_scaler.transform.return_value = np.zeros((1, 45))
    detector._scaler = mock_scaler
    
    # Rolling buffer setup
    buffer = RollingBuffer()
    buffer.push(sample_snapshot)
    
    # Run detection
    result = detector.detect(sample_snapshot, buffer)
    
    assert not result["is_anomaly"]
    assert result["confidence"] < 0.5
    assert result["anomaly_id"] == "NORMAL"
    assert result["severity"] == 0

def test_anomaly_detector_mocked_anomaly(sample_snapshot):
    """Test detection when isolation forest scores indicate anomaly."""
    detector = AnomalyDetector()
    detector._loaded = True
    
    # Mock Isolation Forest model (returns highly negative score for anomaly)
    mock_if = MagicMock()
    mock_if.decision_function.return_value = np.array([-1.5])
    detector._if_model = mock_if
    
    # Mock scaler
    mock_scaler = MagicMock()
    mock_scaler.transform.return_value = np.zeros((1, 45))
    detector._scaler = mock_scaler
    
    # Rolling buffer setup
    buffer = RollingBuffer()
    buffer.push(sample_snapshot)
    
    # Inject an anomalous telemetry reading to trigger PWR-001 (Utility Outage)
    anomalous_snapshot = sample_snapshot.copy()
    anomalous_snapshot["pwr_utility_voltage_v"] = 350.0  # Below 385 threshold
    
    # Run detection
    result = detector.detect(anomalous_snapshot, buffer)
    
    assert result["is_anomaly"]
    assert result["confidence"] > 0.5
    assert result["anomaly_id"] == "PWR-001"
    assert result["subsystem"] == "POWER"
