"""
Alert Manager — state machine for deduplicating and managing alert lifecycle.
Prevents alert spam by tracking: NORMAL → ACTIVE → RESOLVED states.
"""

import time
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field

from config.settings import ALERT_COOLDOWN_SECONDS, ALERT_RESOLUTION_WINDOW


@dataclass
class ActiveAlert:
    """Tracks the state of a currently active anomaly."""
    anomaly_id: str
    anomaly_name: str
    subsystem: str
    severity: int
    confidence: float
    contributing_sensors: List[str]
    onset_timestamp: str
    onset_time: float          # time.time() at onset
    last_seen_time: float      # time.time() of last anomalous tick
    normal_ticks: int = 0      # consecutive normal ticks since last anomaly
    peak_confidence: float = 0.0
    peak_severity: int = 0
    explanation: str = ""      # Gemini explanation (filled async)
    tick_count: int = 0        # how many anomalous ticks in this event
    acknowledged: int = 0
    ack_notes: str = ""
    ack_timestamp: str = ""
    id: Optional[str] = None


class AlertManager:
    """
    Manages the lifecycle of anomaly alerts.

    State machine per anomaly type:
        NORMAL → ACTIVE (on first detection)
        ACTIVE → ACTIVE (subsequent detections update severity/confidence)
        ACTIVE → RESOLVED (after ALERT_RESOLUTION_WINDOW consecutive normal ticks)

    Prevents alert spam: only fires new alert on ONSET and ESCALATION.
    """

    def __init__(self):
        self._active_alerts: Dict[str, ActiveAlert] = {}
        self._resolved_history: List[Dict[str, Any]] = []
        self._last_alert_time: Dict[str, float] = {}

    @property
    def active_alerts(self) -> Dict[str, ActiveAlert]:
        return self._active_alerts

    @property
    def resolved_history(self) -> List[Dict[str, Any]]:
        return self._resolved_history

    def process_detection(
        self,
        detection: Dict[str, Any],
        timestamp_utc: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Process a detection result from the detector.
        Returns an alert event dict if a new alert/escalation should fire,
        or None if suppressed (already active, cooldown, or normal).

        Alert event types:
            - "onset": New anomaly detected
            - "escalation": Severity increased on existing anomaly
            - "resolved": Anomaly ended (consecutive normal ticks exceeded threshold)
        """
        anomaly_id = detection.get("anomaly_id", "NORMAL")
        is_anomaly = detection.get("is_anomaly", False)
        now = time.time()

        # ── Handle normal ticks ──
        if not is_anomaly:
            return self._tick_normal(now)  # Returns list of resolved events or None

        # ── Handle anomalous tick ──
        severity = detection.get("severity", 1)
        confidence = detection.get("confidence", 0.0)
        subsystem = detection.get("subsystem", "—")
        anomaly_name = detection.get("anomaly_name", "Unknown")
        contributing = detection.get("contributing_sensors", [])

        if anomaly_id in self._active_alerts:
            # Already tracking this anomaly — update and check for escalation
            alert = self._active_alerts[anomaly_id]
            alert.last_seen_time = now
            alert.normal_ticks = 0
            alert.tick_count += 1

            # Track peak values
            alert.peak_confidence = max(alert.peak_confidence, confidence)

            # Check for severity escalation
            if severity > alert.peak_severity:
                alert.peak_severity = severity
                alert.severity = severity
                alert.confidence = confidence
                alert.contributing_sensors = contributing

                # Fire escalation alert (respect cooldown)
                if now - self._last_alert_time.get(anomaly_id, 0) > ALERT_COOLDOWN_SECONDS:
                    self._last_alert_time[anomaly_id] = now
                    return {
                        "event_type": "escalation",
                        "anomaly_id": anomaly_id,
                        "anomaly_name": anomaly_name,
                        "subsystem": subsystem,
                        "severity": severity,
                        "confidence": confidence,
                        "contributing_sensors": contributing,
                        "timestamp_utc": timestamp_utc,
                        "duration_seconds": now - alert.onset_time,
                    }
            else:
                alert.confidence = confidence
            return None

        else:
            # New anomaly — create alert
            alert = ActiveAlert(
                anomaly_id=anomaly_id,
                anomaly_name=anomaly_name,
                subsystem=subsystem,
                severity=severity,
                confidence=confidence,
                contributing_sensors=contributing,
                onset_timestamp=timestamp_utc,
                onset_time=now,
                last_seen_time=now,
                peak_confidence=confidence,
                peak_severity=severity,
                tick_count=1,
            )
            self._active_alerts[anomaly_id] = alert
            self._last_alert_time[anomaly_id] = now

            return {
                "event_type": "onset",
                "anomaly_id": anomaly_id,
                "anomaly_name": anomaly_name,
                "subsystem": subsystem,
                "severity": severity,
                "confidence": confidence,
                "contributing_sensors": contributing,
                "timestamp_utc": timestamp_utc,
            }

    def _tick_normal(self, now: float) -> Optional[list]:
        """
        Process a normal (non-anomalous) tick.
        Increments normal_ticks on all active alerts.
        Resolves any that exceed ALERT_RESOLUTION_WINDOW.
        Returns a list of resolved event dicts, or None if nothing resolved.
        """
        resolved_events = []

        for anomaly_id in list(self._active_alerts.keys()):
            alert = self._active_alerts[anomaly_id]
            alert.normal_ticks += 1

            if alert.normal_ticks >= ALERT_RESOLUTION_WINDOW:
                # Resolve this alert
                duration = now - alert.onset_time
                resolved = {
                    "event_type": "resolved",
                    "anomaly_id": anomaly_id,
                    "anomaly_name": alert.anomaly_name,
                    "subsystem": alert.subsystem,
                    "peak_severity": alert.peak_severity,
                    "peak_confidence": alert.peak_confidence,
                    "onset_timestamp": alert.onset_timestamp,
                    "duration_seconds": duration,
                    "tick_count": alert.tick_count,
                    "explanation": alert.explanation,
                }
                self._resolved_history.append(resolved)
                del self._active_alerts[anomaly_id]
                resolved_events.append(resolved)

        # Return full list so caller can process all resolutions
        return resolved_events if resolved_events else None

    def get_active_subsystems(self) -> Dict[str, int]:
        """
        Get currently active subsystems and their max severity.
        Used to drive the frontend map zone colors.
        """
        subsystems = {}
        for alert in self._active_alerts.values():
            current = subsystems.get(alert.subsystem, 0)
            subsystems[alert.subsystem] = max(current, alert.severity)
        return subsystems

    def set_explanation(self, anomaly_id: str, explanation: str) -> None:
        """Set the Gemini explanation for an active alert."""
        if anomaly_id in self._active_alerts:
            self._active_alerts[anomaly_id].explanation = explanation

    def acknowledge_alert(self, anomaly_id: str, notes: str = "", timestamp: str = "") -> None:
        """Acknowledge an active alert."""
        if anomaly_id in self._active_alerts:
            self._active_alerts[anomaly_id].acknowledged = 1
            self._active_alerts[anomaly_id].ack_notes = notes
            self._active_alerts[anomaly_id].ack_timestamp = timestamp
