"""
Detector — Ensemble anomaly detection using Isolation Forest + LSTM Autoencoder.
Loads trained models and produces a detection result per 10-second snapshot.
"""

import numpy as np
import joblib
from typing import Dict, Any, Optional, List
from pathlib import Path

from config.settings import (
    IF_MODEL_PATH, LSTM_MODEL_PATH, SCALER_PATH, SENSOR_SCALER_PATH,
    PREDICTOR_MODEL_PATH,
    ENSEMBLE_WEIGHT_IF, ENSEMBLE_WEIGHT_LSTM,
    IF_SIGMOID_K, LSTM_SIGMOID_K, LSTM_MSE_THRESHOLD,
    ANOMALY_CONFIDENCE_THRESHOLD, SEVERITY_ALERT_THRESHOLD,
    LSTM_WINDOW_SIZE, NUM_FEATURES, ALL_FEATURES,
    ANOMALY_SUBSYSTEM, ANOMALY_NAMES, SENSOR_COLUMNS,
)
from agent.buffer import RollingBuffer
from agent.features import compute_realtime_features, features_to_vector
from config.logging_config import get_logger
from metrics import metrics as _metrics

logger = get_logger("agent.detector")


def _sigmoid(x: float) -> float:
    """Numerically stable sigmoid."""
    if x >= 0:
        return 1.0 / (1.0 + np.exp(-x))
    else:
        ex = np.exp(x)
        return ex / (1.0 + ex)


class AnomalyDetector:
    """
    Ensemble detector that combines Isolation Forest (point anomaly)
    with LSTM Autoencoder (sequence anomaly) to produce a final
    anomaly confidence and classification.
    """

    def __init__(self):
        self._if_model = None
        self._lstm_model = None
        self._scaler = None
        self._sensor_scaler = None  # Separate scaler for LSTM (37 sensor cols)
        self._predictor_model = None  # Warning predictor model
        self._device = None
        self._loaded = False

    def load_models(self) -> None:
        """Load trained model artifacts from disk."""
        # Isolation Forest
        if IF_MODEL_PATH.exists():
            self._if_model = joblib.load(IF_MODEL_PATH)
            logger.info(f"Isolation Forest loaded from {IF_MODEL_PATH.name}")
        else:
            logger.warning(f"IF model not found at {IF_MODEL_PATH}")

        # Scaler
        if SCALER_PATH.exists():
            self._scaler = joblib.load(SCALER_PATH)
            logger.info(f"Scaler loaded from {SCALER_PATH.name}")
        else:
            logger.warning(f"Scaler not found at {SCALER_PATH}")

        # Sensor scaler (for LSTM — trained on 37 sensor columns only)
        if SENSOR_SCALER_PATH.exists():
            self._sensor_scaler = joblib.load(SENSOR_SCALER_PATH)
            logger.info(f"Sensor scaler loaded from {SENSOR_SCALER_PATH.name}")
        else:
            logger.warning(f"Sensor scaler not found at {SENSOR_SCALER_PATH}")

        # Warning Predictor
        if PREDICTOR_MODEL_PATH.exists():
            self._predictor_model = joblib.load(PREDICTOR_MODEL_PATH)
            logger.info(f"Warning Predictor loaded from {PREDICTOR_MODEL_PATH.name}")
        else:
            logger.warning(f"Predictor model not found at {PREDICTOR_MODEL_PATH}")

        # LSTM Autoencoder (PyTorch)
        if LSTM_MODEL_PATH.exists():
            try:
                import torch
                from training.train_lstm_autoencoder import LSTMAutoencoder

                self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                checkpoint = torch.load(LSTM_MODEL_PATH, map_location=self._device, weights_only=True)
                self._lstm_model = LSTMAutoencoder(
                    n_features=checkpoint["n_features"],
                    encoding_dim=checkpoint["encoding_dim"],
                ).to(self._device)
                self._lstm_model.load_state_dict(checkpoint["model_state_dict"])
                self._lstm_model.eval()
                logger.info(f"LSTM Autoencoder loaded from {LSTM_MODEL_PATH.name} (PyTorch, {self._device})")
            except ImportError:
                logger.warning("PyTorch not available, LSTM disabled")
            except Exception as e:
                logger.error(f"Failed to load LSTM model: {e}")
        else:
            logger.warning(f"LSTM model not found at {LSTM_MODEL_PATH}")

        self._loaded = True

    @property
    def is_ready(self) -> bool:
        """True if at least one model is loaded."""
        return self._loaded and (self._if_model is not None or self._lstm_model is not None or self._predictor_model is not None)

    def detect(
        self,
        snapshot: Dict[str, Any],
        buffer: RollingBuffer,
    ) -> Dict[str, Any]:
        """
        Run ensemble detection on a single 10-second snapshot.

        Returns:
            Dict with keys: is_anomaly, confidence, severity,
            anomaly_id, anomaly_name, subsystem, contributing_sensors
        """
        if not self._loaded:
            self.load_models()

        # Compute features
        features = compute_realtime_features(snapshot, buffer)
        feature_vector = features_to_vector(features)

        # Scale features
        if self._scaler is not None:
            feature_vector_scaled = self._scaler.transform(feature_vector.reshape(1, -1))[0]
        else:
            feature_vector_scaled = feature_vector

        # ── Isolation Forest score ──
        if_anomaly_score = 0.0
        if self._if_model is not None:
            with _metrics.track_inference("isolation_forest"):
                # decision_function returns negative for anomalies
                raw_score = self._if_model.decision_function(feature_vector_scaled.reshape(1, -1))[0]
                if_anomaly_score = _sigmoid(-raw_score * IF_SIGMOID_K)

        # ── LSTM Autoencoder score ──
        lstm_anomaly_score = 0.0
        if self._lstm_model is not None:
            window = buffer.get_window(LSTM_WINDOW_SIZE)
            if window is not None:
                # Scale using sensor_scaler (matches training data — 37 cols)
                if self._sensor_scaler is not None:
                    window_flat = window.reshape(-1, window.shape[-1])
                    window_scaled = self._sensor_scaler.transform(window_flat)
                    window_scaled = window_scaled.reshape(1, LSTM_WINDOW_SIZE, -1)
                else:
                    window_scaled = window.reshape(1, LSTM_WINDOW_SIZE, -1)

                # Reconstruct and compute MSE (PyTorch)
                try:
                    import torch
                    with _metrics.track_inference("lstm_autoencoder"):
                        with torch.no_grad():
                            input_tensor = torch.FloatTensor(window_scaled).to(self._device)
                            reconstructed = self._lstm_model(input_tensor)
                            mse = float(torch.mean((input_tensor - reconstructed) ** 2).item())
                    lstm_anomaly_score = _sigmoid((mse - LSTM_MSE_THRESHOLD) * LSTM_SIGMOID_K)
                except Exception:
                    lstm_anomaly_score = 0.0

        # ── Ensemble combination ──
        window_full = buffer.fill_level >= LSTM_WINDOW_SIZE
        if self._if_model is not None and self._lstm_model is not None and window_full:
            confidence = (
                ENSEMBLE_WEIGHT_IF * if_anomaly_score +
                ENSEMBLE_WEIGHT_LSTM * lstm_anomaly_score
            )
        elif self._if_model is not None:
            confidence = if_anomaly_score
        elif self._lstm_model is not None and window_full:
            confidence = lstm_anomaly_score
        else:
            confidence = 0.0

        confidence = float(np.clip(confidence, 0.0, 1.0))

        # ── Classify anomaly type ──
        anomaly_id, anomaly_name, subsystem = self._classify_anomaly(features, confidence)

        # ── Determine severity ──
        severity = self._compute_severity(anomaly_id, confidence)

        # ── Top contributing sensors ──
        contributing = self._top_contributing_sensors(features, feature_vector_scaled, anomaly_id)

        # ── Final decision ──
        is_anomaly = confidence > ANOMALY_CONFIDENCE_THRESHOLD

        # ── Predictive Warning ──
        predictive_warning = False
        predicted_anomaly_type = "—"

        if self._predictor_model is not None and not is_anomaly:
            try:
                # predict_proba returns class probabilities [[prob_0, prob_1]]
                warning_prob = float(self._predictor_model.predict_proba(feature_vector_scaled.reshape(1, -1))[0][1])
                if warning_prob > 0.70:
                    predictive_warning = True
                    # Classify what kind of anomaly is building up (force classification by sending confidence=1.0)
                    _, predicted_name, _ = self._classify_anomaly(features, 1.0)
                    predicted_anomaly_type = predicted_name
            except Exception as e:
                logger.warning(f"Error evaluating warning predictor: {e}")

        return {
            "is_anomaly": is_anomaly,
            "confidence": round(confidence, 4),
            "anomaly_id": anomaly_id if is_anomaly else "NORMAL",
            "anomaly_name": anomaly_name if is_anomaly else "Normal Operation",
            "subsystem": subsystem if is_anomaly else "—",
            "severity": severity if is_anomaly else 0,
            "contributing_sensors": contributing,
            "if_score": round(if_anomaly_score, 4),
            "lstm_score": round(lstm_anomaly_score, 4),
            "predictive_warning": predictive_warning,
            "predicted_anomaly_type": predicted_anomaly_type,
        }

    def _classify_anomaly(
        self, features: Dict[str, float], confidence: float
    ) -> tuple:
        """
        Rule-based anomaly classification based on which sensors are most deviant.
        Returns (anomaly_id, anomaly_name, subsystem).
        """
        if confidence < ANOMALY_CONFIDENCE_THRESHOLD:
            return "NORMAL", "Normal Operation", "—"

        scores = {}

        # Power anomalies
        voltage = features.get("pwr_utility_voltage_v", 400)
        ats = features.get("pwr_ats_state_mode", 0)
        phase_imb = features.get("feat_phase_imbalance_pct", 0)
        discharge = features.get("feat_ups_discharge_rate", 0)

        if voltage < 385 or ats > 0:
            scores["PWR-001"] = min(1.0, (385 - voltage) / 30 + ats * 0.4)
        if discharge < -0.008 and ats == 0:
            scores["PWR-002"] = min(1.0, (abs(discharge) - 0.008) * 150)
        if phase_imb > 15:
            scores["PWR-003"] = min(1.0, (phase_imb - 15) / 30)
        if ats == 2 and 270 < voltage < 350 and discharge < -0.01:
            scores["PWR-004"] = 0.95
        if 365 <= voltage < 388 and ats == 0:
            scores["PWR-005"] = min(1.0, (388 - voltage) / 23)

        # Thermal anomalies
        cold_temp = features.get("env_cold_aisle_temp_c", 20)
        hot_temp = features.get("env_hot_aisle_temp_c", 33)
        humidity = features.get("env_ambient_humidity_pct", 47)
        fan_rpm = features.get("mech_crac_fan_speed_rpm", 1100)
        chw_flow = features.get("mech_chilled_water_flow_gpm", 100)
        chw_supply = features.get("mech_chw_supply_temp_c", 8.5)
        chw_delta = features.get("feat_chw_delta_t", 7)
        dew_margin = features.get("feat_dew_point_margin", 8)
        leak_a = features.get("env_leak_detection_zone_a", 0)
        leak_b = features.get("env_leak_detection_zone_b", 0)

        expected_fan = 800 + (hot_temp - 30) / 10 * 600
        fan_ratio = fan_rpm / max(expected_fan, 1)
        if fan_ratio < 0.75 and cold_temp > 22:
            scores["THERM-001"] = min(1.0, (1.0 - fan_ratio) * 2)
        if chw_delta > 8.5 or (chw_flow < 80 and cold_temp > 22):
            scores["THERM-002"] = min(1.0, max((chw_delta - 8.5) / 4, (80 - chw_flow) / 30))
            if leak_a:
                scores["THERM-002"] = 0.95
        if cold_temp > 23 and fan_rpm > 1350:
            scores["THERM-003"] = min(1.0, (cold_temp - 23) / 4)
        if humidity > 65 or dew_margin < 3:
            scores["THERM-004"] = min(1.0, max((humidity - 65) / 20, (3 - dew_margin) / 3))
        if chw_supply > 12:
            scores["THERM-005"] = min(1.0, (chw_supply - 12) / 6)

        # IT anomalies
        ingress = features.get("it_network_ingress_mbps", 400)
        packet_loss = features.get("it_network_packet_loss_pct", 0.01)
        net_asym = features.get("feat_network_asymmetry", 0.75)
        cpu_delta = features.get("feat_cpu_vs_diurnal_delta", 0)

        if ingress > 900 and net_asym < 0.4:
            scores["IT-001"] = min(1.0, (ingress - 900) / 2000 + packet_loss / 25)
        if cpu_delta > 20:
            scores["IT-002"] = min(1.0, (cpu_delta - 20) / 20)
        if cpu_delta < -10 and ingress < 200 and packet_loss > 1:
            scores["IT-003"] = min(1.0, packet_loss / 5)

        # Environmental
        smoke = features.get("env_vesda_smoke_ppm", 0.01)
        door_ws = features.get("env_door_contact_whitespace", 0)
        is_biz = bool(features.get("is_business_hours", True))

        if smoke > 0.05:
            scores["ENV-001"] = min(1.0, (smoke - 0.05) / 0.15)
        if door_ws and not is_biz:
            scores["ENV-002"] = 0.80
        if leak_a and leak_b:
            scores["ENV-003"] = 0.99

        if not scores:
            return "UNKNOWN-001", "Unclassified Anomaly", "COMPOSITE"

        top_id = max(scores, key=scores.get)
        return (
            top_id,
            ANOMALY_NAMES.get(top_id, "Unknown"),
            ANOMALY_SUBSYSTEM.get(top_id, "UNKNOWN"),
        )

    def _compute_severity(self, anomaly_id: str, confidence: float) -> int:
        """Map anomaly type + confidence to severity 0–3."""
        if confidence < ANOMALY_CONFIDENCE_THRESHOLD:
            return 0

        severity_map = {
            "PWR-004": 3, "ENV-003": 3, "CASC-002": 3, "CASC-001": 3,
            "ENV-001": 2, "THERM-002": 2, "IT-001": 2, "PWR-001": 2,
        }
        base = severity_map.get(anomaly_id, 1)

        # Escalate if very high confidence
        if confidence > 0.85:
            base = min(3, base + 1)

        return base

    def _top_contributing_sensors(
        self,
        features: Dict[str, float],
        scaled_vector: np.ndarray,
        anomaly_id: str,
    ) -> List[str]:
        """
        Identify top 3 sensors contributing to the anomaly.
        Uses absolute deviation from the scaled mean (0) as a proxy.
        """
        # Known sensor associations per anomaly type
        known_contrib = {
            "PWR-001": ["pwr_utility_voltage_v", "pwr_ats_state_mode", "pwr_ups_battery_soc"],
            "PWR-002": ["pwr_ups_battery_soc", "pwr_ups_runtime_remaining_min", "pwr_ups_load_pct"],
            "PWR-003": ["pwr_pdu_phase_a_current_a", "pwr_pdu_phase_b_current_a", "pwr_pdu_phase_c_current_a"],
            "PWR-004": ["pwr_utility_voltage_v", "pwr_ups_battery_soc", "pwr_ats_state_mode"],
            "PWR-005": ["pwr_utility_voltage_v", "pwr_ups_load_pct", "pwr_ats_state_mode"],
            "THERM-001": ["mech_crac_fan_speed_rpm", "env_cold_aisle_temp_c", "env_hot_aisle_temp_c"],
            "THERM-002": ["mech_chilled_water_flow_gpm", "mech_chw_delta_t_c", "env_cold_aisle_temp_c"],
            "THERM-003": ["env_cold_aisle_temp_c", "mech_crac_fan_speed_rpm", "mech_chilled_water_flow_gpm"],
            "THERM-004": ["env_ambient_humidity_pct", "env_dew_point_c", "env_cold_aisle_temp_c"],
            "THERM-005": ["mech_chw_supply_temp_c", "mech_chw_delta_t_c", "mech_chilled_water_flow_gpm"],
            "IT-001": ["it_network_ingress_mbps", "it_network_packet_loss_pct", "it_network_egress_mbps"],
            "IT-002": ["it_cpu_utilization_pct", "it_network_ingress_mbps", "pwr_rack_draw_kw"],
            "IT-003": ["it_network_ingress_mbps", "it_network_packet_loss_pct", "it_cpu_utilization_pct"],
            "ENV-001": ["env_vesda_smoke_ppm", "pwr_rack_draw_kw", "env_hot_aisle_temp_c"],
            "ENV-002": ["env_door_contact_whitespace", "env_door_contact_mez"],
            "ENV-003": ["env_leak_detection_zone_a", "env_leak_detection_zone_b", "mech_chilled_water_flow_gpm"],
            "CASC-001": ["mech_crac_fan_speed_rpm", "env_cold_aisle_temp_c", "it_cpu_utilization_pct"],
            "CASC-002": ["pwr_utility_voltage_v", "pwr_ups_battery_soc", "env_cold_aisle_temp_c"],
        }

        if anomaly_id in known_contrib:
            return known_contrib[anomaly_id][:3]

        # Fallback: top 3 by absolute scaled deviation
        deviations = [(ALL_FEATURES[i], abs(scaled_vector[i])) for i in range(len(ALL_FEATURES))
                      if i < len(SENSOR_COLUMNS)]  # only raw sensors
        deviations.sort(key=lambda x: x[1], reverse=True)
        return [d[0] for d in deviations[:3]]
