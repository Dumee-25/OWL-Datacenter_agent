"""
Live Inference Engine — 10-second streaming simulation
NSBM-DC-SIM-001 v1.0 — Section 11

Maintains a 180-sample rolling buffer and produces inference output
per the spec's Section 11.4 schema.
"""

import time
import math
import random
import numpy as np
from collections import deque
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any

# Buffer size = last 180 samples = 30 minutes at 10-second intervals
BUFFER_SIZE = 180
ANOMALY_THRESHOLD = 0.55
SEVERITY_THRESHOLD = 1

DIURNAL_CPU_EXPECTED = {
    0: 21.5, 1: 21.5, 2: 21.5, 3: 21.5, 4: 21.5, 5: 21.5,
    6: 42.5, 7: 42.5, 8: 42.5,
    9: 65.0, 10: 65.0, 11: 65.0, 12: 65.0, 13: 65.0,
    14: 65.0, 15: 65.0, 16: 65.0,
    17: 52.5, 18: 52.5, 19: 52.5,
    20: 37.5, 21: 37.5, 22: 37.5, 23: 37.5,
}

ALERT_MESSAGES = {
    "PWR-001": "Utility grid undervoltage detected — UPS buffering active",
    "PWR-002": "UPS battery degradation trend — discharge rate exceeds baseline",
    "PWR-003": "PDU phase current imbalance — possible branch failure",
    "PWR-004": "Generator failed to stabilize — battery-only operation",
    "PWR-005": "Utility brownout condition — voltage below nominal",
    "THERM-001": "CRAC fan underperformance — cooling capacity reduced",
    "THERM-002": "Chilled water flow declining — potential slow leak",
    "THERM-003": "Cold aisle temperature elevated — check containment",
    "THERM-004": "High humidity excursion — condensation risk",
    "THERM-005": "Chilled water supply temperature above setpoint",
    "IT-001":   "Network ingress flood detected — possible DDoS",
    "IT-002":   "CPU utilization above diurnal expectation — possible runaway",
    "IT-003":   "Network ingress drop — possible fiber/BGP event",
    "ENV-001":  "VESDA smoke pre-alarm — investigate immediately",
    "ENV-002":  "After-hours physical access to white space",
    "ENV-003":  "CATASTROPHIC: Dual leak sensors triggered — water in white space",
    "CASC-001": "Heat cascade: CRAC degradation + high IT load — thermal emergency",
    "CASC-002": "Power-cooling cascade: generator failure under peak load",
    "NORMAL":   "",
}


class RollingBuffer:
    """Maintains per-sensor rolling buffer of last BUFFER_SIZE readings."""

    def __init__(self):
        self.buffers: Dict[str, deque] = {}
        self.cold_start = True

    def push(self, snapshot: Dict[str, Any]):
        for k, v in snapshot.items():
            if k not in self.buffers:
                self.buffers[k] = deque(maxlen=BUFFER_SIZE)
            self.buffers[k].append(v)
        if all(len(b) >= BUFFER_SIZE for b in self.buffers.values()):
            self.cold_start = False

    def get(self, key: str) -> List[float]:
        return list(self.buffers.get(key, []))

    def last(self, key: str, n: int = 1) -> List[float]:
        buf = self.get(key)
        return buf[-n:] if len(buf) >= n else buf

    def slope(self, key: str, n: int = 10) -> float:
        vals = self.last(key, n)
        if len(vals) < 2:
            return 0.0
        x = list(range(len(vals)))
        try:
            return float(np.polyfit(x, vals, 1)[0])
        except Exception:
            return 0.0


def _compute_features(snapshot: Dict[str, Any], buf: RollingBuffer) -> Dict[str, float]:
    """Compute rolling features from buffer state."""
    hour = int(snapshot.get("hour_of_day", 12))
    expected_cpu = DIURNAL_CPU_EXPECTED.get(hour, 50.0)

    feat_cpu_delta = float(snapshot.get("it_cpu_utilization_pct", 50)) - expected_cpu
    feat_ups_discharge = buf.slope("pwr_ups_battery_soc", 10)
    feat_chw_delta_t = (
        float(snapshot.get("mech_chw_return_temp_c", 15.5)) -
        float(snapshot.get("mech_chw_supply_temp_c", 8.5))
    )
    feat_dew_margin = (
        float(snapshot.get("env_cold_aisle_temp_c", 20)) -
        float(snapshot.get("env_dew_point_c", 12))
    )
    pa = float(snapshot.get("pwr_pdu_phase_a_current_a", 33))
    pb = float(snapshot.get("pwr_pdu_phase_b_current_a", 33))
    pc = float(snapshot.get("pwr_pdu_phase_c_current_a", 33))
    mean_phase = (pa + pb + pc) / 3
    feat_phase_imbalance = ((max(pa, pb, pc) - min(pa, pb, pc)) / mean_phase * 100) if mean_phase > 0 else 0
    ingress = float(snapshot.get("it_network_ingress_mbps", 400))
    egress = float(snapshot.get("it_network_egress_mbps", 300))
    feat_net_asymmetry = egress / ingress if ingress > 0 else 1.0
    cpu = float(snapshot.get("it_cpu_utilization_pct", 50))
    rack = float(snapshot.get("pwr_rack_draw_kw", 5.9))
    feat_rack_per_cpu = rack / cpu if cpu > 0 else 0
    feat_cold_trend = buf.slope("env_cold_aisle_temp_c", 30)

    return {
        "feat_cpu_vs_diurnal_delta": feat_cpu_delta,
        "feat_ups_discharge_rate": feat_ups_discharge,
        "feat_chw_delta_t": feat_chw_delta_t,
        "feat_dew_point_margin": feat_dew_margin,
        "feat_phase_imbalance_pct": feat_phase_imbalance,
        "feat_network_asymmetry": feat_net_asymmetry,
        "feat_rack_draw_per_cpu": feat_rack_per_cpu,
        "feat_cold_aisle_trend_5m": feat_cold_trend,
    }


def _rule_based_classifier(snapshot: Dict[str, Any], features: Dict[str, float]) -> Dict[str, Any]:
    """
    Deterministic rule-based anomaly classifier that mimics a trained model.
    Returns predicted_anomaly_id, confidence, severity, contributing_sensors.
    This is the inference-time approximation layer per spec Section 11.2.
    """
    scores: Dict[str, float] = {}
    sensor_contrib: Dict[str, List[str]] = {}

    utility_v = float(snapshot.get("pwr_utility_voltage_v", 400))
    ats_mode = int(snapshot.get("pwr_ats_state_mode", 0))
    battery_soc = float(snapshot.get("pwr_ups_battery_soc", 99.8))
    phase_a = float(snapshot.get("pwr_pdu_phase_a_current_a", 33))
    cold_temp = float(snapshot.get("env_cold_aisle_temp_c", 20))
    hot_temp = float(snapshot.get("env_hot_aisle_temp_c", 33))
    humidity = float(snapshot.get("env_ambient_humidity_pct", 47))
    fan_rpm = float(snapshot.get("mech_crac_fan_speed_rpm", 1100))
    chw_flow = float(snapshot.get("mech_chilled_water_flow_gpm", 100))
    chw_supply = float(snapshot.get("mech_chw_supply_temp_c", 8.5))
    leak_a = int(snapshot.get("env_leak_detection_zone_a", 0))
    leak_b = int(snapshot.get("env_leak_detection_zone_b", 0))
    smoke = float(snapshot.get("env_vesda_smoke_ppm", 0.01))
    door_ws = int(snapshot.get("env_door_contact_whitespace", 0))
    is_biz = bool(snapshot.get("is_business_hours", True))
    ingress = float(snapshot.get("it_network_ingress_mbps", 400))
    packet_loss = float(snapshot.get("it_network_packet_loss_pct", 0.01))
    cpu = float(snapshot.get("it_cpu_utilization_pct", 60))

    # PWR-001: voltage drop + ATS change
    if utility_v < 385 or ats_mode > 0:
        conf = min(1.0, (385 - utility_v) / 30 + ats_mode * 0.4)
        if ats_mode == 2 and utility_v < 350:
            conf = min(1.0, conf + 0.3)
        scores["PWR-001"] = conf
        sensor_contrib["PWR-001"] = ["pwr_utility_voltage_v", "pwr_ats_state_mode", "pwr_ups_battery_soc"]

    # PWR-002: battery discharge rate below threshold (only on grid — off-grid discharge is normal)
    disc = features["feat_ups_discharge_rate"]
    ats_m = int(snapshot.get("pwr_ats_state_mode", 0))
    if disc < -0.008 and ats_m == 0:  # meaningful degradation rate while on grid
        scores["PWR-002"] = min(1.0, (abs(disc) - 0.008) * 150)
        sensor_contrib["PWR-002"] = ["pwr_ups_battery_soc", "pwr_ups_runtime_remaining_min", "pwr_ups_load_pct"]

    # PWR-003: phase imbalance
    pi = features["feat_phase_imbalance_pct"]
    if pi > 15:
        scores["PWR-003"] = min(1.0, (pi - 15) / 30)
        sensor_contrib["PWR-003"] = ["pwr_pdu_phase_a_current_a", "pwr_pdu_phase_b_current_a", "pwr_pdu_phase_c_current_a"]

    # PWR-004: gen failure — unstable V + ats=2 + battery draining fast
    if ats_mode == 2 and 270 < utility_v < 350 and disc < -0.01:
        scores["PWR-004"] = 0.95
        sensor_contrib["PWR-004"] = ["pwr_utility_voltage_v", "pwr_ups_battery_soc", "pwr_ats_state_mode"]

    # PWR-005: brownout (370–385V, no ATS)
    if 365 <= utility_v < 388 and ats_mode == 0:
        scores["PWR-005"] = min(1.0, (388 - utility_v) / 23)
        sensor_contrib["PWR-005"] = ["pwr_utility_voltage_v", "pwr_ups_load_pct", "pwr_ats_state_mode"]

    # THERM-001: fan underperformance at high load
    expected_fan = 800 + (hot_temp - 30) / 10 * 600
    fan_ratio = fan_rpm / max(expected_fan, 1)
    if fan_ratio < 0.75 and cold_temp > 22:
        scores["THERM-001"] = min(1.0, (1.0 - fan_ratio) * 2)
        sensor_contrib["THERM-001"] = ["mech_crac_fan_speed_rpm", "env_cold_aisle_temp_c", "env_hot_aisle_temp_c"]

    # THERM-002: slow CHW flow drop + delta-T rise
    chw_delta = features["feat_chw_delta_t"]
    if chw_delta > 8.5 or (chw_flow < 80 and cold_temp > 22):
        conf = min(1.0, max((chw_delta - 8.5) / 4, (80 - chw_flow) / 30))
        if leak_a:
            conf = 0.95
        scores["THERM-002"] = conf
        sensor_contrib["THERM-002"] = ["mech_chilled_water_flow_gpm", "mech_chw_delta_t_c", "env_cold_aisle_temp_c"]

    # THERM-003: cold aisle warm + fan high
    if cold_temp > 23 and fan_rpm > 1350:
        scores["THERM-003"] = min(1.0, (cold_temp - 23) / 4)
        sensor_contrib["THERM-003"] = ["env_cold_aisle_temp_c", "mech_crac_fan_speed_rpm", "mech_chilled_water_flow_gpm"]

    # THERM-004: high humidity + dew margin collapse
    dew_margin = features["feat_dew_point_margin"]
    if humidity > 65 or dew_margin < 3:
        conf = min(1.0, max((humidity - 65) / 20, (3 - dew_margin) / 3))
        scores["THERM-004"] = conf
        sensor_contrib["THERM-004"] = ["env_ambient_humidity_pct", "env_dew_point_c", "env_cold_aisle_temp_c"]

    # THERM-005: supply temp too high
    if chw_supply > 12:
        scores["THERM-005"] = min(1.0, (chw_supply - 12) / 6)
        sensor_contrib["THERM-005"] = ["mech_chw_supply_temp_c", "mech_chw_delta_t_c", "mech_chilled_water_flow_gpm"]

    # IT-001: DDoS — massive ingress, asymmetric, high loss
    na = features["feat_network_asymmetry"]
    if ingress > 900 and na < 0.4:
        conf = min(1.0, (ingress - 900) / 2000 + packet_loss / 25)
        scores["IT-001"] = conf
        sensor_contrib["IT-001"] = ["it_network_ingress_mbps", "it_network_packet_loss_pct", "it_network_egress_mbps"]

    # IT-002: CPU runaway
    cpu_delta = features["feat_cpu_vs_diurnal_delta"]
    if cpu_delta > 20:
        scores["IT-002"] = min(1.0, (cpu_delta - 20) / 20)
        sensor_contrib["IT-002"] = ["it_cpu_utilization_pct", "it_network_ingress_mbps", "pwr_rack_draw_kw"]

    # IT-003: network brownout — sudden ingress drop
    if features["feat_cpu_vs_diurnal_delta"] < -10 and ingress < 200 and packet_loss > 1:
        scores["IT-003"] = min(1.0, packet_loss / 5)
        sensor_contrib["IT-003"] = ["it_network_ingress_mbps", "it_network_packet_loss_pct", "it_cpu_utilization_pct"]

    # ENV-001: smoke
    if smoke > 0.05:
        scores["ENV-001"] = min(1.0, (smoke - 0.05) / 0.15)
        sensor_contrib["ENV-001"] = ["env_vesda_smoke_ppm", "pwr_rack_draw_kw", "env_hot_aisle_temp_c"]

    # ENV-002: after-hours door
    if door_ws and not is_biz:
        scores["ENV-002"] = 0.80
        sensor_contrib["ENV-002"] = ["env_door_contact_whitespace", "is_business_hours", "it_cpu_utilization_pct"]

    # ENV-003: both leak sensors
    if leak_a and leak_b:
        scores["ENV-003"] = 0.99
        sensor_contrib["ENV-003"] = ["env_leak_detection_zone_a", "env_leak_detection_zone_b", "mech_chilled_water_flow_gpm"]

    if not scores:
        return {"predicted_anomaly_id": "NORMAL", "confidence_score": 0.05,
                "severity_predicted": 0, "top_contributing_sensors": []}

    top_id = max(scores, key=scores.get)
    confidence = scores[top_id]

    sev_map = {
        "PWR-004": 3, "ENV-003": 3, "CASC-002": 3, "CASC-001": 3,
        "ENV-001": 2, "THERM-002": 2, "IT-001": 2, "PWR-001": 2,
    }
    severity = sev_map.get(top_id, 1) if confidence > 0.5 else 0

    return {
        "predicted_anomaly_id": top_id if confidence > ANOMALY_THRESHOLD else "NORMAL",
        "confidence_score": round(confidence, 4),
        "severity_predicted": severity,
        "top_contributing_sensors": sensor_contrib.get(top_id, [])[:3],
    }


class LiveInferenceEngine:
    """
    Simulates the real-time 10-second inference loop.
    Maintains rolling buffer, computes features, runs classifier, emits output schema.
    """

    def __init__(self):
        self.buffer = RollingBuffer()

    def seed_buffer(self, historical_snapshots: List[Dict[str, Any]]):
        """Pre-seed buffer from last 30 minutes of historical data."""
        for snap in historical_snapshots[-BUFFER_SIZE:]:
            self.buffer.push(snap)
        print(f"[InferenceEngine] Buffer seeded with {len(historical_snapshots)} samples. "
              f"Cold start: {self.buffer.cold_start}")

    def infer(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process a single 10-second snapshot.
        Returns inference output per spec Section 11.4.
        """
        t0 = time.perf_counter()

        self.buffer.push(snapshot)
        features = _compute_features(snapshot, self.buffer)
        result = _rule_based_classifier(snapshot, features)

        is_anomaly = result["predicted_anomaly_id"] != "NORMAL"
        severity = result["severity_predicted"]
        alert = is_anomaly and result["confidence_score"] >= ANOMALY_THRESHOLD and severity >= SEVERITY_THRESHOLD

        aid = result["predicted_anomaly_id"]
        alert_msg = ALERT_MESSAGES.get(aid, "") if alert else ""

        latency_ms = round((time.perf_counter() - t0) * 1000, 3)

        return {
            "timestamp_utc":            snapshot.get("timestamp_utc", ""),
            "predicted_is_anomaly":     bool(is_anomaly),
            "predicted_anomaly_id":     aid,
            "confidence_score":         result["confidence_score"],
            "top_contributing_sensors": result["top_contributing_sensors"],
            "severity_predicted":       severity,
            "alert_triggered":          bool(alert),
            "alert_message":            alert_msg,
            "inference_latency_ms":     latency_ms,
            "cold_start_flag":          bool(self.buffer.cold_start),
        }
