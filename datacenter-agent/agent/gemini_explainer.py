"""
Gemini Explainer — calls Gemini API to generate natural language
explanations for detected anomalies.

Uses GeminiClient via composition for async, non-blocking API calls.
"""

from typing import Dict, Any, List

from config.settings import (
    GEMINI_EXPLAINER_SYSTEM_PROMPT,
    ANOMALY_NAMES, ANOMALY_SUBSYSTEM,
)
from config.logging_config import get_logger

logger = get_logger("agent.explainer")


class GeminiExplainer:
    """
    Generates natural language explanations for anomaly alerts using Gemini API.
    Called only on anomaly onset (not every 10-second tick).

    Uses a shared GeminiClient injected via constructor — no independent
    API key configuration.
    """

    def __init__(self, gemini_client=None):
        """
        Args:
            gemini_client: A GeminiClient instance. If None, falls back
                           to template-based explanations.
        """
        self._client = gemini_client

    @property
    def is_available(self) -> bool:
        return self._client is not None and self._client.is_available

    async def explain(
        self,
        anomaly_id: str,
        severity: int,
        confidence: float,
        contributing_sensors: List[str],
        sensor_values: Dict[str, float],
    ) -> str:
        """
        Generate a natural language explanation for an anomaly (async).

        Args:
            anomaly_id: e.g., "PWR-001"
            severity: 0–3
            confidence: 0.0–1.0
            contributing_sensors: list of top sensor names
            sensor_values: current sensor readings

        Returns:
            Human-readable explanation string, or fallback message if Gemini unavailable.
        """
        if not self.is_available:
            return self._fallback_explanation(anomaly_id, severity, contributing_sensors, sensor_values)

        # Build context prompt
        anomaly_name = ANOMALY_NAMES.get(anomaly_id, "Unknown Anomaly")
        subsystem = ANOMALY_SUBSYSTEM.get(anomaly_id, "UNKNOWN")
        severity_labels = {0: "Info", 1: "Warning", 2: "Critical", 3: "Emergency"}

        # Format sensor readings for the contributing sensors
        sensor_context = []
        for sensor in contributing_sensors:
            val = sensor_values.get(sensor)
            if val is not None:
                sensor_context.append(f"    - {sensor}: {val}")

        # Build additional context from key sensors
        key_readings = []
        context_sensors = [
            ("pwr_utility_voltage_v", "V", "~400V"),
            ("pwr_ups_battery_soc", "%", "~100%"),
            ("pwr_ups_runtime_remaining_min", "min", "~15min"),
            ("env_cold_aisle_temp_c", "°C", "~20°C"),
            ("env_hot_aisle_temp_c", "°C", "~33°C"),
            ("env_ambient_humidity_pct", "%", "~47%"),
            ("mech_crac_fan_speed_rpm", "RPM", "~1100"),
            ("mech_chilled_water_flow_gpm", "GPM", "~100"),
            ("it_cpu_utilization_pct", "%", "varies"),
            ("it_network_ingress_mbps", "Mbps", "varies"),
        ]
        for name, unit, normal in context_sensors:
            val = sensor_values.get(name)
            if val is not None:
                key_readings.append(f"    - {name}: {val}{unit} (normal: {normal})")

        prompt = f"""Anomaly detected:
  Type: {anomaly_id} — {anomaly_name}
  Subsystem: {subsystem}
  Severity: {severity} ({severity_labels.get(severity, 'Unknown')})
  Confidence: {confidence:.0%}
  Contributing sensors:
{chr(10).join(sensor_context)}
  Current conditions:
{chr(10).join(key_readings[:5])}

Explain this anomaly in plain language. Include:
1. What is happening (one sentence)
2. Why it matters (risk to operations)
3. Recommended immediate actions (2-3 bullet points)"""

        try:
            return await self._client.generate(
                prompt=prompt,
                system_instruction=GEMINI_EXPLAINER_SYSTEM_PROMPT,
                _caller="explainer",
            )
        except Exception as e:
            logger.error(f"API call failed: {e}")
            return self._fallback_explanation(anomaly_id, severity, contributing_sensors, sensor_values)

    def _fallback_explanation(
        self,
        anomaly_id: str,
        severity: int,
        contributing_sensors: List[str],
        sensor_values: Dict[str, float],
    ) -> str:
        """
        Generate a basic explanation when Gemini is unavailable.
        Uses pre-written templates per anomaly type.
        """
        templates = {
            "PWR-001": "Grid voltage has dropped below nominal. ATS may have transferred to backup power. Monitor UPS runtime and prepare for load shedding.",
            "PWR-002": "UPS battery state of charge is declining while on grid power, indicating battery string degradation. Schedule battery replacement.",
            "PWR-003": "PDU phase current imbalance detected — one phase may have failed silently. Check PDU branch circuits and redistribute load.",
            "PWR-004": "Generator has failed to start or stabilize. Operating on UPS battery only. Immediate intervention required.",
            "PWR-005": "Utility voltage is below nominal (brownout condition). Systems are operating normally but voltage may continue to drop.",
            "THERM-001": "CRAC fan performance is below expected levels. Cooling capacity is reduced. Monitor cold aisle temperature for thermal creep.",
            "THERM-002": "Chilled water flow is declining, suggesting a slow leak in the CHW loop. Check for water under raised floor.",
            "THERM-003": "Cold aisle temperature is elevated, likely due to containment breach. Hot aisle air is mixing into cold aisle.",
            "THERM-004": "Humidity levels are above acceptable range. Dew point margin may be insufficient — condensation risk on cold surfaces.",
            "THERM-005": "Chilled water supply temperature is above setpoint. Chiller plant may be underperforming or overloaded.",
            "IT-001": "Network ingress traffic is abnormally high with asymmetric egress — consistent with a DDoS flood. Activate DDoS mitigation.",
            "IT-002": "CPU utilization is significantly above expected diurnal levels. Possible runaway process or workload anomaly.",
            "IT-003": "Network ingress has dropped significantly with rising packet loss — possible upstream connectivity issue.",
            "ENV-001": "VESDA smoke detection system has triggered a pre-alarm. Investigate the source immediately. Do not silence without visual verification.",
            "ENV-002": "After-hours physical access detected to white space. Verify authorization of personnel on-site.",
            "ENV-003": "Both water leak sensors have triggered — catastrophic water ingress detected. Initiate emergency shutdown of affected racks.",
            "CASC-001": "Heat cascade: CRAC degradation combined with high IT load is causing thermal emergency. Shed load immediately.",
            "CASC-002": "Power-cooling cascade: Generator failure under peak load. UPS is the only power source and cooling is degraded.",
        }

        explanation = templates.get(anomaly_id, f"Anomaly {anomaly_id} detected. Check contributing sensors: {', '.join(contributing_sensors)}.")

        severity_prefix = {0: "ℹ️", 1: "⚠️", 2: "🔶", 3: "🔴"}
        return f"{severity_prefix.get(severity, '⚠️')} {explanation}"
