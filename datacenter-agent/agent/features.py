"""
Real-time Feature Engine — computes 45 features (37 raw + 8 derived)
from the rolling buffer for each 10-second snapshot.
"""

import math
import numpy as np
from typing import Dict, Any

from agent.buffer import RollingBuffer
from config.settings import DIURNAL_CPU_EXPECTED, SENSOR_COLUMNS, ALL_FEATURES


def compute_realtime_features(snapshot: Dict[str, Any], buffer: RollingBuffer) -> Dict[str, float]:
    """
    Compute all 45 features for a single snapshot given the rolling buffer context.

    Returns a dict with keys matching ALL_FEATURES (37 raw sensors + 8 derived).
    """
    features = {}

    # ── 37 raw sensor values ──
    for col in SENSOR_COLUMNS:
        try:
            features[col] = float(snapshot.get(col, 0.0))
        except (ValueError, TypeError):
            features[col] = 0.0

    # ── 8 derived features ──

    # 1. feat_cpu_vs_diurnal_delta — CPU deviation from expected diurnal profile
    hour = int(snapshot.get("hour_of_day", 12))
    expected_cpu = DIURNAL_CPU_EXPECTED.get(hour, 50.0)
    features["feat_cpu_vs_diurnal_delta"] = features.get("it_cpu_utilization_pct", 50.0) - expected_cpu

    # 2. feat_ups_discharge_rate — rolling 10-sample slope of battery SoC
    features["feat_ups_discharge_rate"] = buffer.slope("pwr_ups_battery_soc", 10)

    # 3. feat_chw_delta_t — CHW return minus supply temperature
    chw_return = features.get("mech_chw_return_temp_c", 15.5)
    chw_supply = features.get("mech_chw_supply_temp_c", 8.5)
    features["feat_chw_delta_t"] = chw_return - chw_supply

    # 4. feat_dew_point_margin — cold aisle temp minus dew point (condensation safety)
    cold_aisle = features.get("env_cold_aisle_temp_c", 20.0)
    dew_point = features.get("env_dew_point_c", 12.0)
    features["feat_dew_point_margin"] = cold_aisle - dew_point

    # 5. feat_phase_imbalance_pct — PDU phase current imbalance
    pa = features.get("pwr_pdu_phase_a_current_a", 33.0)
    pb = features.get("pwr_pdu_phase_b_current_a", 33.0)
    pc = features.get("pwr_pdu_phase_c_current_a", 33.0)
    mean_phase = (pa + pb + pc) / 3.0
    if mean_phase > 0:
        features["feat_phase_imbalance_pct"] = ((max(pa, pb, pc) - min(pa, pb, pc)) / mean_phase) * 100.0
    else:
        features["feat_phase_imbalance_pct"] = 0.0

    # 6. feat_network_asymmetry — egress/ingress ratio
    ingress = features.get("it_network_ingress_mbps", 400.0)
    egress = features.get("it_network_egress_mbps", 300.0)
    features["feat_network_asymmetry"] = egress / ingress if ingress > 0 else 1.0

    # 7. feat_rack_draw_per_cpu — power per CPU% (decoupled power detection)
    cpu = features.get("it_cpu_utilization_pct", 50.0)
    rack = features.get("pwr_rack_draw_kw", 5.9)
    features["feat_rack_draw_per_cpu"] = rack / cpu if cpu > 0 else 0.0

    # 8. feat_cold_aisle_trend_5m — 30-sample rolling slope of cold aisle temp
    features["feat_cold_aisle_trend_5m"] = buffer.slope("env_cold_aisle_temp_c", 30)

    # Pass through metadata needed by the classifier (not in SENSOR_COLUMNS)
    features["is_business_hours"] = bool(snapshot.get("is_business_hours", True))

    return features


def features_to_vector(features: Dict[str, float]) -> np.ndarray:
    """
    Convert a features dict to a numpy array in the canonical order (ALL_FEATURES).
    Used as input to Isolation Forest.
    """
    return np.array([features.get(f, 0.0) for f in ALL_FEATURES], dtype=np.float32)
