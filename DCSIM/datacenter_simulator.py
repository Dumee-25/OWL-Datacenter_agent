"""
Tier III Datacenter Simulation Engine
NSBM-DC-SIM-001 v1.0
Generates labeled multivariate time-series for anomaly detection training.
"""

import numpy as np
import pandas as pd
import uuid
import math
from datetime import datetime, timedelta, timezone
from typing import List, Dict, Tuple, Optional


# ──────────────────────────────────────────────
# RANDOM SEED & CONSTANTS
# ──────────────────────────────────────────────
RNG = np.random.default_rng(42)
SIM_START = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
TOTAL_DAYS = 547
STEP_SECONDS = 10
STEPS_PER_DAY = 86400 // STEP_SECONDS          # 8 640
TOTAL_STEPS = TOTAL_DAYS * STEPS_PER_DAY       # 4 725 280

# Noise amplitudes
ELEC_NOISE = 0.005    # ±0.5%
TEMP_NOISE = 0.3      # ±0.3°C abs
FLOW_NOISE = 0.015    # ±1.5%


# ──────────────────────────────────────────────
# DIURNAL & SEASONAL PROFILE HELPERS
# ──────────────────────────────────────────────

def _diurnal_cpu(hour: int, is_weekend: bool) -> Tuple[float, float]:
    """Return (low, high) CPU% bounds for given hour."""
    if 0 <= hour < 6:
        lo, hi = 18, 25
    elif hour < 9:
        lo, hi = 25, 60
    elif hour < 17:
        lo, hi = 55, 75
    elif hour < 20:
        lo, hi = 45, 60
    else:
        lo, hi = 30, 45
    if is_weekend:
        lo, hi = lo * 0.6, hi * 0.6
    return lo, hi


def _diurnal_net_ingress(hour: int, is_weekend: bool) -> Tuple[float, float]:
    """Return (low, high) network ingress Mbps bounds."""
    if 0 <= hour < 6:
        lo, hi = 40, 80
    elif hour < 9:
        lo, hi = 80, 300
    elif hour < 17:
        lo, hi = 300, 650
    elif hour < 20:
        lo, hi = 200, 400
    else:
        lo, hi = 100, 200
    if is_weekend:
        lo, hi = lo * 0.6, hi * 0.6
    return lo, hi


def _seasonal_temp_offset(quarter: int) -> float:
    """Sri Lanka quarterly ±3°C ambient variation."""
    offsets = {1: +1.5, 2: +3.0, 3: +2.0, 4: -1.0}
    return offsets.get(quarter, 0.0)


# ──────────────────────────────────────────────
# ANOMALY EVENT SCHEDULER
# ──────────────────────────────────────────────

class AnomalyEvent:
    def __init__(self, anomaly_id: str, start_step: int, end_step: int,
                 pre_steps: int = 30, recovery_steps: int = 90):
        self.anomaly_id = anomaly_id
        self.instance_id = str(uuid.uuid4())
        self.start_step = start_step
        self.end_step = end_step
        self.pre_start = max(0, start_step - pre_steps)
        self.recovery_end = min(TOTAL_STEPS - 1, end_step + recovery_steps)

    def phase_at(self, step: int) -> Optional[str]:
        if step < self.pre_start or step > self.recovery_end:
            return None
        if step < self.start_step:
            return "PRE_ANOMALY"
        if step <= self.end_step:
            # Progress through anomaly
            duration = max(1, self.end_step - self.start_step)
            frac = (step - self.start_step) / duration
            if frac < 0.25:
                return "ONSET"
            elif frac < 0.75:
                return "PEAK"
            else:
                return "ONSET"   # tail end still onset before recovery
        return "RECOVERY"

    def in_warning_window(self, step: int) -> bool:
        return self.pre_start <= step < self.start_step

    def progress(self, step: int) -> float:
        """0.0 → 1.0 from start to end (clamped outside)."""
        if step < self.start_step:
            return 0.0
        if step > self.end_step:
            return 1.0
        return (step - self.start_step) / max(1, self.end_step - self.start_step)

    def recovery_progress(self, step: int) -> float:
        """0.0 → 1.0 through recovery phase."""
        if step <= self.end_step:
            return 0.0
        if step > self.recovery_end:
            return 1.0
        return (step - self.end_step) / max(1, self.recovery_end - self.end_step)


def _steps_from_minutes(minutes: float) -> int:
    return int(minutes * 60 / STEP_SECONDS)


def _steps_from_hours(hours: float) -> int:
    return int(hours * 3600 / STEP_SECONDS)


def _steps_from_days(days: float) -> int:
    return int(days * 86400 / STEP_SECONDS)


def _day_to_step(day: int, hour: int = 10, minute: int = 0) -> int:
    return (day - 1) * STEPS_PER_DAY + (hour * 3600 + minute * 60) // STEP_SECONDS


def build_anomaly_schedule() -> List[AnomalyEvent]:
    """
    Schedule all anomaly events per spec Section 7.2.
    Returns list of AnomalyEvent objects.
    """
    events = []

    # ── PWR-001: Utility Grid Undervoltage — 14 events ──
    pwr001_days = [15, 44, 72, 105, 138, 167, 199, 231, 260, 292, 325, 358, 390, 422]
    for d in pwr001_days:
        dur = RNG.integers(30, 270)  # 5–45 min in steps
        s = _day_to_step(d, hour=RNG.integers(8, 20))
        events.append(AnomalyEvent("PWR-001", s, s + dur, pre_steps=30, recovery_steps=_steps_from_hours(3)))

    # ── PWR-002: Battery Degradation — 3 events (chronic, 30–90 day span) ──
    for start_day in [30, 200, 380]:
        span = RNG.integers(_steps_from_days(30), _steps_from_days(90))
        s = _day_to_step(start_day)
        events.append(AnomalyEvent("PWR-002", s, s + span, pre_steps=_steps_from_days(3), recovery_steps=_steps_from_hours(24)))

    # ── PWR-003: PDU Branch Silent Failure — 6 events ──
    for d in [25, 80, 140, 210, 300, 430]:
        dur = _steps_from_minutes(RNG.integers(30, 241))
        s = _day_to_step(d, hour=RNG.integers(9, 17))
        events.append(AnomalyEvent("PWR-003", s, s + dur))

    # ── PWR-004: Generator Failure — 2 events (co-injected with PWR-001) ──
    for base_event in [events[3], events[9]]:   # use some PWR-001 events
        s = base_event.start_step + 20   # gen fails 3 min after ATS transfer
        dur = _steps_from_minutes(RNG.integers(8, 16))
        events.append(AnomalyEvent("PWR-004", s, s + dur, pre_steps=5))

    # ── PWR-005: Utility Brownout — 20 events ──
    brownout_days = [8, 22, 38, 55, 70, 92, 110, 128, 150, 175,
                     195, 218, 240, 265, 285, 310, 340, 370, 400, 435]
    for d in brownout_days:
        dur = _steps_from_minutes(RNG.integers(15, 121))
        s = _day_to_step(d, hour=RNG.integers(6, 22))
        events.append(AnomalyEvent("PWR-005", s, s + dur))

    # ── THERM-001: CRAC Bearing Wear — 4 events (chronic) ──
    for start_day in [50, 160, 280, 420]:
        span = _steps_from_days(RNG.integers(7, 22))
        s = _day_to_step(start_day)
        events.append(AnomalyEvent("THERM-001", s, s + span, pre_steps=_steps_from_days(1),
                                   recovery_steps=_steps_from_hours(48)))

    # ── THERM-002: Slow CHW Leak — 3 events ──
    for d in [100, 250, 410]:
        dur = _steps_from_hours(RNG.integers(2, 9))
        s = _day_to_step(d, hour=RNG.integers(9, 16))
        events.append(AnomalyEvent("THERM-002", s, s + dur))

    # ── THERM-003: Cold Aisle Containment Breach — 8 events ──
    for d in [18, 60, 95, 145, 185, 250, 320, 465]:
        dur = _steps_from_minutes(RNG.integers(15, 241))
        s = _day_to_step(d, hour=RNG.integers(9, 16))
        events.append(AnomalyEvent("THERM-003", s, s + dur))

    # ── THERM-004: Humidity Excursion — 5 events (Q2/Q3 seasonal) ──
    # Q2: days 91–181, Q3: days 182–273
    humid_days = [110, 145, 185, 220, 260]
    for d in humid_days:
        dur = _steps_from_hours(RNG.integers(1, 7))
        s = _day_to_step(d, hour=RNG.integers(8, 20))
        events.append(AnomalyEvent("THERM-004", s, s + dur))

    # ── THERM-005: CHW Supply Temp Rise — 4 events (Q1/Q4) ──
    for d in [20, 75, 360, 510]:
        dur = _steps_from_minutes(RNG.integers(30, 241))
        s = _day_to_step(d, hour=RNG.integers(8, 20))
        events.append(AnomalyEvent("THERM-005", s, s + dur))

    # ── IT-001: DDoS Flood — 6 events ──
    for d in [35, 88, 155, 230, 318, 445]:
        dur = _steps_from_minutes(RNG.integers(15, 241))
        s = _day_to_step(d, hour=RNG.integers(9, 17))
        events.append(AnomalyEvent("IT-001", s, s + dur))

    # ── IT-002: CPU Runaway — 8 events ──
    for d in [42, 98, 170, 240, 305, 365, 430, 490]:
        dur = _steps_from_minutes(RNG.integers(20, 481))
        s = _day_to_step(d, hour=RNG.integers(8, 20))
        events.append(AnomalyEvent("IT-002", s, s + dur))

    # ── IT-003: Network Brownout — 10 events ──
    for d in [12, 48, 90, 130, 175, 220, 275, 340, 395, 460]:
        dur = _steps_from_minutes(RNG.integers(5, 361))
        s = _day_to_step(d, hour=RNG.integers(7, 23))
        events.append(AnomalyEvent("IT-003", s, s + dur))

    # ── ENV-001: VESDA Fire Pre-Alarm — 3 events ──
    for d in [120, 280, 415]:
        dur = _steps_from_minutes(RNG.integers(5, 31))
        s = _day_to_step(d, hour=RNG.integers(9, 17))
        events.append(AnomalyEvent("ENV-001", s, s + dur))

    # ── ENV-002: Unauthorized Access — 5 events ──
    for d in [55, 150, 245, 355, 478]:
        dur = _steps_from_minutes(RNG.integers(15, 46))
        s = _day_to_step(d, hour=RNG.integers(21, 24) if RNG.random() > 0.5 else 2)
        events.append(AnomalyEvent("ENV-002", s, s + dur, pre_steps=5, recovery_steps=10))

    # ── ENV-003: Catastrophic Water Leak — 1 event (Year 2) ──
    s = _day_to_step(320, hour=14)
    dur = _steps_from_minutes(RNG.integers(5, 21))
    events.append(AnomalyEvent("ENV-003", s, s + dur, pre_steps=5, recovery_steps=_steps_from_hours(6)))

    # ── CASC-001: Heat Cascade — 2 events ──
    # Inject THERM-001 + IT-002 overlap (use existing events, just tag CASC-001 as overlay)
    for d in [165, 425]:
        s = _day_to_step(d, hour=13)
        dur = _steps_from_hours(4)
        events.append(AnomalyEvent("CASC-001", s, s + dur))

    # ── CASC-002: Power-Cooling Cascade — 1 event ──
    s = _day_to_step(350, hour=14)
    dur = _steps_from_hours(2)
    events.append(AnomalyEvent("CASC-002", s, s + dur, pre_steps=10, recovery_steps=_steps_from_hours(8)))

    return events


# ──────────────────────────────────────────────
# ANOMALY METADATA
# ──────────────────────────────────────────────

ANOMALY_META = {
    "PWR-001": ("Utility Grid Undervoltage",       "POWER"),
    "PWR-002": ("UPS Battery String Degradation",  "POWER"),
    "PWR-003": ("PDU Branch Silent Failure",        "POWER"),
    "PWR-004": ("Generator Failure to Start",       "POWER"),
    "PWR-005": ("Utility Brownout",                 "POWER"),
    "THERM-001": ("CRAC Fan Bearing Wear",          "THERMAL"),
    "THERM-002": ("Chilled Water Slow Leak",        "THERMAL"),
    "THERM-003": ("Cold Aisle Containment Breach",  "THERMAL"),
    "THERM-004": ("High Humidity Excursion",        "THERMAL"),
    "THERM-005": ("Chilled Water Supply Temp Rise", "THERMAL"),
    "IT-001":   ("DDoS Network Flood",              "IT"),
    "IT-002":   ("CPU Runaway",                     "IT"),
    "IT-003":   ("Network Brownout",                "IT"),
    "ENV-001":  ("VESDA Fire Pre-Alarm",            "ENVIRONMENTAL"),
    "ENV-002":  ("Unauthorized Physical Access",    "SECURITY"),
    "ENV-003":  ("Catastrophic Water Leak",         "ENVIRONMENTAL"),
    "CASC-001": ("Heat Cascade Event",              "COMPOSITE"),
    "CASC-002": ("Power-Cooling Cascade",           "COMPOSITE"),
}


def _severity_for(anomaly_id: str, phase: str, progress: float) -> int:
    """Compute severity 0-3 given anomaly type, phase, and progress within event."""
    if phase == "PRE_ANOMALY":
        return 0
    if phase == "RECOVERY":
        return 1
    # ONSET / PEAK severity escalation per spec
    escalation = {
        "PWR-001": [1, 2, 3],   # warning → critical → emergency (at SoC < 20%)
        "PWR-002": [1, 1, 1],
        "PWR-003": [1, 1, 2],
        "PWR-004": [3, 3, 3],
        "PWR-005": [1, 1, 1],
        "THERM-001": [1, 1, 2],
        "THERM-002": [1, 2, 3],
        "THERM-003": [1, 1, 1],
        "THERM-004": [1, 1, 2],
        "THERM-005": [1, 1, 2],
        "IT-001":   [1, 2, 2],
        "IT-002":   [1, 1, 2],
        "IT-003":   [1, 1, 1],
        "ENV-001":  [1, 2, 3],
        "ENV-002":  [1, 1, 1],
        "ENV-003":  [3, 3, 3],
        "CASC-001": [1, 2, 3],
        "CASC-002": [3, 3, 3],
    }
    levels = escalation.get(anomaly_id, [1, 1, 2])
    if progress < 0.33:
        return levels[0]
    if progress < 0.67:
        return levels[1]
    return levels[2]


# ──────────────────────────────────────────────
# SMOOTH NOISE HELPERS
# ──────────────────────────────────────────────

def _noise(val: float, pct: float = ELEC_NOISE) -> float:
    return val * (1.0 + RNG.uniform(-pct, pct))


def _temp_noise(val: float) -> float:
    return val + RNG.uniform(-TEMP_NOISE, TEMP_NOISE)


def _flow_noise(val: float) -> float:
    return val * (1.0 + RNG.uniform(-FLOW_NOISE, FLOW_NOISE))


def _smoothstep(t: float) -> float:
    """Smooth 0→1 transition."""
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * _smoothstep(t)


# ──────────────────────────────────────────────
# STATE MACHINE FOR SMOOTH DIURNAL CPU
# ──────────────────────────────────────────────

class SmoothDiurnal:
    """Generates a smooth CPU utilisation signal that follows the diurnal profile."""

    def __init__(self):
        self._cpu = 40.0
        self._net = 200.0

    def step(self, hour: int, is_weekend: bool, noise_scale: float = 1.0) -> Tuple[float, float]:
        cpu_lo, cpu_hi = _diurnal_cpu(hour, is_weekend)
        net_lo, net_hi = _diurnal_net_ingress(hour, is_weekend)
        target_cpu = RNG.uniform(cpu_lo, cpu_hi)
        target_net = RNG.uniform(net_lo, net_hi)
        # Low-pass filter (smooth momentum)
        self._cpu = self._cpu * 0.98 + target_cpu * 0.02
        self._net = self._net * 0.98 + target_net * 0.02
        cpu = float(np.clip(self._cpu + RNG.normal(0, 0.5), cpu_lo * 0.95, min(100, cpu_hi * 1.05)))
        net = float(np.clip(self._net + RNG.normal(0, 5), net_lo * 0.9, net_hi * 1.1))
        return cpu * noise_scale, net * noise_scale


# ──────────────────────────────────────────────
# THERMAL STATE MACHINE
# ──────────────────────────────────────────────

class ThermalState:
    """Maintains lagged thermal sensor state."""

    def __init__(self):
        self.hot_aisle = 33.5
        self.cold_aisle = 20.0
        self.fan_rpm = 1100.0
        self.chw_flow = 100.0
        self.chw_supply = 8.5
        self.chw_return = 15.5
        self.humidity = 47.0
        self.dew_point = 11.5

    def update(self, rack_draw_kw: float, seasonal_offset: float,
               fan_demand_factor: float = 1.0, chw_supply_override: Optional[float] = None):
        # Rule N-1: +0.4°C per kW above baseline (5.5 kW) with lag
        heat_contrib = (rack_draw_kw - 5.5) * 0.4
        target_hot = 33.5 + heat_contrib + seasonal_offset * 0.5
        self.hot_aisle = self.hot_aisle * 0.995 + target_hot * 0.005
        self.hot_aisle = float(np.clip(self.hot_aisle, 28, 55))

        # Cold aisle tracks supply temp, somewhat decoupled from hot aisle
        target_cold = 20.0 + (self.hot_aisle - 33.5) * 0.15 + seasonal_offset * 0.3
        self.cold_aisle = self.cold_aisle * 0.997 + target_cold * 0.003
        self.cold_aisle = float(np.clip(self.cold_aisle, 15, 35))

        # CRAC PID: fan speed tracks hot aisle with 60-second lag
        target_fan = 800 + (self.hot_aisle - 30) / 10 * 600
        target_fan = float(np.clip(target_fan * fan_demand_factor, 600, 1800))
        self.fan_rpm = self.fan_rpm * 0.99 + target_fan * 0.01

        # CHW flow proportional to cooling demand
        cooling_demand = max(0, self.hot_aisle - 28) / 20
        target_flow = 85 + cooling_demand * 35
        self.chw_flow = self.chw_flow * 0.98 + target_flow * 0.02

        if chw_supply_override is not None:
            self.chw_supply = chw_supply_override
        else:
            target_supply = 8.5 + cooling_demand * 1.5
            self.chw_supply = self.chw_supply * 0.995 + target_supply * 0.005
            self.chw_supply = float(np.clip(self.chw_supply, 6, 15))

        # Return temp: delta-T 6–8°C above supply under normal conditions
        target_delta = 7.0 + cooling_demand * 1.0
        self.chw_return = self.chw_supply + target_delta

        # Humidity slow variation
        self.humidity += RNG.uniform(-0.05, 0.05)
        self.humidity = float(np.clip(self.humidity, 38, 57))
        # Dew point from Magnus formula approximation
        T = self.cold_aisle
        RH = self.humidity / 100
        alpha = (17.27 * T) / (237.3 + T) + math.log(max(1e-6, RH))
        self.dew_point = (237.3 * alpha) / (17.27 - alpha)

    @property
    def chw_delta_t(self) -> float:
        return self.chw_return - self.chw_supply


# ──────────────────────────────────────────────
# UPS / POWER STATE
# ──────────────────────────────────────────────

class PowerState:
    def __init__(self):
        self.utility_v = 400.0
        self.ats_mode = 0
        self.ups_load = 50.0
        self.battery_soc = 99.8
        self.runtime_min = 16.0
        self.rack_draw = 5.9
        self.phase_a = 33.5
        self.phase_b = 33.5
        self.phase_c = 34.0
        self._ups_lag_buf = [50.0] * 12   # 2-minute lag buffer

    def update(self, cpu_pct: float, ats_mode: int, utility_v: float):
        self.utility_v = utility_v
        self.ats_mode = ats_mode

        # Rule N-2: rack_draw = 2.5 + 0.08 * cpu
        target_rack = 2.5 + 0.08 * cpu_pct
        self.rack_draw = self.rack_draw * 0.97 + target_rack * 0.03
        self.rack_draw = float(np.clip(self.rack_draw, 2.0, 14.0))

        # UPS load tracks rack draw with 2-minute lag
        self._ups_lag_buf.append(self.rack_draw * 40 / 250 * 100)  # 40 racks, ~250 kW cap
        self._ups_lag_buf.pop(0)
        self.ups_load = float(np.clip(self._ups_lag_buf[0] + RNG.normal(0, 0.3), 20, 95))

        # Phases balanced ±5%
        phase_mean = self.rack_draw * 40 / (3 * 0.4)  # approx A per phase
        phase_mean = float(np.clip(phase_mean, 15, 55))
        self.phase_a = _noise(phase_mean, 0.04)
        self.phase_b = _noise(phase_mean, 0.04)
        self.phase_c = _noise(phase_mean, 0.04)

        # Battery SoC stays 99–100% on grid
        if ats_mode == 0 and self.battery_soc < 100:
            self.battery_soc = min(100.0, self.battery_soc + 0.002)
        self.battery_soc = float(np.clip(self.battery_soc, 0, 100))

        # Runtime based on SoC and load (Rule N-5: ~15 min @ 50% load)
        if self.ups_load > 0:
            self.runtime_min = (self.battery_soc / 100) * 15 * (50 / max(1, self.ups_load))
        else:
            self.runtime_min = 30.0
        self.runtime_min = float(np.clip(self.runtime_min, 0, 60))

    @property
    def total_facility_kw(self) -> float:
        return self.rack_draw * 40 * 1.1   # PUE overhead


# ──────────────────────────────────────────────
# CORE SIMULATION LOOP
# ──────────────────────────────────────────────

def simulate(chunk_size: int = 100_000):
    """
    Simulate TOTAL_STEPS rows, yielding DataFrames in chunks.
    """
    events = build_anomaly_schedule()

    # Build step → [AnomalyEvent] lookup for speed
    # (We'll check events list directly; it's manageable at ~70 events)

    diurnal = SmoothDiurnal()
    thermal = ThermalState()
    power = PowerState()

    # PWR-002 baseline SoC drift tracking
    pwr002_events = [e for e in events if e.anomaly_id == "PWR-002"]

    # Door contact state
    door_mez_close_at = 0
    door_ws_close_at = 0

    buffer = []

    for step in range(TOTAL_STEPS):
        ts_utc = SIM_START + timedelta(seconds=step * STEP_SECONDS)
        ts_unix = int(ts_utc.timestamp())
        sim_day = step // STEPS_PER_DAY + 1
        hour_of_day = (step % STEPS_PER_DAY) * STEP_SECONDS // 3600
        dow = ts_utc.weekday()         # 0=Mon
        is_weekend = dow >= 5
        is_biz = (not is_weekend) and (8 <= hour_of_day < 18)
        month = ts_utc.month
        quarter = (month - 1) // 3 + 1

        seasonal_offset = _seasonal_temp_offset(quarter)

        # ── Find active anomaly for this step ──
        active_event: Optional[AnomalyEvent] = None
        for ev in events:
            phase = ev.phase_at(step)
            if phase is not None and phase != "NORMAL":
                active_event = ev
                break   # take first (highest priority); cascades overlay later

        anomaly_id = active_event.anomaly_id if active_event else "NORMAL"
        phase_str = active_event.phase_at(step) if active_event else "NORMAL"
        in_warning = active_event.in_warning_window(step) if active_event else False
        instance_id = active_event.instance_id if active_event else ""
        prog = active_event.progress(step) if active_event else 0.0
        rec_prog = active_event.recovery_progress(step) if active_event else 0.0

        # ── Normal diurnal signals ──
        cpu_pct, net_ingress = diurnal.step(hour_of_day, is_weekend)
        net_egress = net_ingress * RNG.uniform(0.70, 0.80)
        net_loss = float(np.clip(RNG.exponential(0.01), 0, 0.05))
        storage_io = float(np.clip(200 + cpu_pct * 7.5 + RNG.normal(0, 20), 150, 900))

        # ── Normal power ──
        utility_v = _noise(400.0, 0.005) + RNG.normal(0, 1.0)
        utility_v = float(np.clip(utility_v, 390, 410))
        ats_mode = 0

        # ── Anomaly signal injection ──
        pdu_failed_phase = None   # track for PWR-003

        if active_event and phase_str in ("ONSET", "PEAK", "RECOVERY"):
            aid = anomaly_id
            sp = _smoothstep(prog) if phase_str != "RECOVERY" else 1.0 - _smoothstep(rec_prog)

            if aid == "PWR-001":
                # Voltage drop 400 → 340V during event
                target_v = _lerp(400, 340, sp)
                utility_v = float(np.clip(_noise(target_v, 0.01), 280, 415))
                if utility_v < 380:
                    ats_mode = 1 if utility_v > 365 else 2
                # Battery discharge
                discharge_rate = power.ups_load / 50 * (1 / 90)  # steps to empty
                if ats_mode in (1, 2):
                    power.battery_soc = max(0, power.battery_soc - discharge_rate)

            elif aid == "PWR-002":
                # Chronic resting SoC drift downward
                target_soc = _lerp(99.8, 94.0, sp)
                power.battery_soc = min(power.battery_soc, target_soc + RNG.uniform(-0.1, 0.1))

            elif aid == "PWR-003":
                # One phase drops to near-zero
                pdu_failed_phase = "A"  # fix to phase A for consistency per event
                power.phase_a = RNG.uniform(0.1, 0.3)
                power.rack_draw *= 0.67
                power.phase_b = _noise(power.phase_b * 1.0, 0.03)
                power.phase_c = _noise(power.phase_c * 1.0, 0.03)
                if sp > 0.5:  # Critical after 30 min
                    cpu_pct *= 0.95

            elif aid == "PWR-004":
                utility_v = float(np.clip(RNG.uniform(280, 340) + RNG.normal(0, 15), 250, 355))
                ats_mode = 2
                discharge_rate = power.ups_load / 50 * (1 / 90) * 1.4
                power.battery_soc = max(0, power.battery_soc - discharge_rate)

            elif aid == "PWR-005":
                target_v = _lerp(400, _lerp(385, 370, sp), sp)
                utility_v = float(np.clip(_noise(target_v, 0.008), 360, 415))

            elif aid == "THERM-001":
                # Fan bearing wear: fan underperforms
                fan_factor = _lerp(1.0, 0.62, sp)
                thermal.fan_rpm = thermal.fan_rpm * fan_factor
                # At high load, cold aisle creeps up
                if cpu_pct > 65:
                    thermal.cold_aisle += sp * 0.003

            elif aid == "THERM-002":
                # CHW flow drops monotonically; delta-T rises
                flow_drop = _lerp(1.0, 0.3, sp)
                thermal.chw_flow *= flow_drop
                if sp > 0.6:
                    thermal.chw_flow = max(5, thermal.chw_flow)
                    # Eventually leak sensor triggers
                if sp > 0.75:
                    pass  # handled in env section

            elif aid == "THERM-003":
                # Cold aisle warms from air mixing
                thermal.cold_aisle += sp * 3.5
                thermal.hot_aisle -= sp * 1.5
                thermal.fan_rpm *= (1 + sp * 0.25)

            elif aid == "THERM-004":
                # Humidity excursion
                thermal.humidity = _lerp(thermal.humidity, 80.0, sp)
                # Dew point recalculated in thermal.update()

            elif aid == "THERM-005":
                # CHW supply temp rises
                thermal.chw_supply = _lerp(8.5, 16.0, sp)

            elif aid == "IT-001":
                # DDoS flood: ingress spikes 3–5×
                net_ingress = _lerp(net_ingress, net_ingress * RNG.uniform(3, 5), sp)
                net_loss = float(np.clip(_lerp(0.01, RNG.uniform(5, 25), sp), 0, 30))
                cpu_pct = min(100, cpu_pct + sp * 12)
                # Egress does NOT match

            elif aid == "IT-002":
                # CPU runaway: spike above diurnal
                cpu_spike = _lerp(0, RNG.uniform(20, 40), sp)
                cpu_pct = float(np.clip(cpu_pct + cpu_spike, 0, 100))
                # Network stays flat (decoupled)

            elif aid == "IT-003":
                # Network brownout: ingress drops 40–60%
                net_ingress = net_ingress * _lerp(1.0, RNG.uniform(0.4, 0.6), sp)
                net_loss = float(np.clip(_lerp(0.01, RNG.uniform(1, 5), sp), 0, 10))
                cpu_pct = max(15, cpu_pct - sp * 5)

            elif aid == "ENV-001":
                pass   # handled in smoke section

            elif aid == "ENV-002":
                door_ws_close_at = step + _steps_from_minutes(RNG.integers(5, 30))

            elif aid == "ENV-003":
                # Catastrophic leak: both sensors trigger, flow collapses
                thermal.chw_flow = max(0, thermal.chw_flow - sp * thermal.chw_flow)
                thermal.cold_aisle += sp * 2.5
                thermal.hot_aisle += sp * 3.0

            elif aid == "CASC-001":
                # Overlay: fan degraded + high load → thermal throttle
                thermal.fan_rpm *= _lerp(1.0, 0.65, sp)
                if thermal.cold_aisle > 25:
                    cpu_pct *= _lerp(1.0, 0.82, sp)  # thermal throttle

            elif aid == "CASC-002":
                # Generator failure during peak: worst-case UPS drain
                utility_v = float(np.clip(RNG.uniform(280, 340) + RNG.normal(0, 20), 250, 355))
                ats_mode = 2
                discharge_rate = power.ups_load / 50 * (1 / 90) * 1.6
                power.battery_soc = max(0, power.battery_soc - discharge_rate)

        # ── Pre-anomaly subtle drift ──
        if active_event and phase_str == "PRE_ANOMALY":
            drift_frac = (step - active_event.pre_start) / max(1, active_event.start_step - active_event.pre_start)
            # Embed subtle precursor noise increase
            cpu_pct += RNG.normal(0, drift_frac * 1.2)
            utility_v += RNG.normal(0, drift_frac * 0.5)

        # ── Update state machines ──
        power.update(cpu_pct, ats_mode, utility_v)
        thermal.update(power.rack_draw, seasonal_offset)

        # ── Clamp/derive remaining signals ──
        # Network egress: Rule N-7, 70–80% of ingress
        net_egress = float(np.clip(net_ingress * RNG.uniform(0.70, 0.80), 0, 1500))
        if anomaly_id == "IT-001":
            net_egress = float(np.clip(net_egress * 0.3, 0, 1500))   # asymmetric flood

        storage_io = float(np.clip(200 + cpu_pct * 7.5 + RNG.normal(0, 20), 0, 1200))

        # Smoke sensor
        smoke_ppm = abs(RNG.normal(0.01, 0.005))
        if anomaly_id == "ENV-001" and phase_str in ("ONSET", "PEAK"):
            smoke_ppm = _lerp(0.02, 0.25, prog)

        # Leak sensors
        leak_a = 0
        leak_b = 0
        if anomaly_id == "THERM-002" and prog > 0.75:
            leak_a = 1
        if anomaly_id == "ENV-003":
            leak_a = 1
            leak_b = 1

        # Door contacts
        door_mez = 0
        door_ws = 0
        if is_biz and RNG.random() < 0.002:   # normal business hours access
            door_mez_close_at = step + RNG.integers(3, 20)
        if step < door_mez_close_at:
            door_mez = 1
        if step < door_ws_close_at:
            door_ws = 1

        # ── Label computation ──
        is_anomaly = anomaly_id != "NORMAL" and phase_str in ("ONSET", "PEAK", "RECOVERY")
        severity = _severity_for(anomaly_id, phase_str, prog) if is_anomaly else 0
        if phase_str == "PRE_ANOMALY":
            # Pre-anomaly is not anomaly for binary label, but flag warning window
            is_anomaly = False
            severity = 0

        a_name, a_sub = ANOMALY_META.get(anomaly_id, ("Normal Operation", "—")) if anomaly_id != "NORMAL" else ("Normal Operation", "—")

        # ── Derived: PDU phase currents ──
        pa = float(np.clip(_noise(power.phase_a, 0.01), 0, 80))
        pb = float(np.clip(_noise(power.phase_b, 0.01), 0, 80))
        pc = float(np.clip(_noise(power.phase_c, 0.01), 0, 80))

        row = {
            # Temporal
            "timestamp_utc":       ts_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "timestamp_unix":      ts_unix,
            "sim_day":             sim_day,
            "hour_of_day":         hour_of_day,
            "day_of_week":         dow,
            "is_business_hours":   is_biz,
            "is_weekend":          is_weekend,
            "quarter":             quarter,
            # Power
            "pwr_utility_voltage_v":        round(_noise(utility_v, ELEC_NOISE), 2),
            "pwr_ats_state_mode":           ats_mode,
            "pwr_ups_load_pct":             round(float(np.clip(power.ups_load + RNG.normal(0, 0.3), 15, 98)), 2),
            "pwr_ups_battery_soc":          round(float(np.clip(power.battery_soc + RNG.normal(0, 0.05), 0, 100)), 2),
            "pwr_ups_runtime_remaining_min": round(float(np.clip(power.runtime_min + RNG.normal(0, 0.1), 0, 60)), 2),
            "pwr_rack_draw_kw":             round(float(np.clip(_noise(power.rack_draw, ELEC_NOISE), 1.5, 14)), 3),
            "pwr_total_facility_kw":        round(float(np.clip(_noise(power.total_facility_kw, ELEC_NOISE), 50, 700)), 2),
            "pwr_pdu_phase_a_current_a":    round(pa, 2),
            "pwr_pdu_phase_b_current_a":    round(pb, 2),
            "pwr_pdu_phase_c_current_a":    round(pc, 2),
            # Thermal
            "env_cold_aisle_temp_c":        round(_temp_noise(thermal.cold_aisle), 2),
            "env_hot_aisle_temp_c":         round(_temp_noise(thermal.hot_aisle), 2),
            "env_ambient_humidity_pct":     round(float(np.clip(thermal.humidity + RNG.normal(0, 0.2), 20, 95)), 2),
            "env_dew_point_c":              round(_temp_noise(thermal.dew_point), 2),
            "mech_crac_fan_speed_rpm":      round(float(np.clip(_noise(thermal.fan_rpm, 0.01), 400, 2000)), 1),
            "mech_chilled_water_flow_gpm":  round(float(np.clip(_flow_noise(thermal.chw_flow), 0, 200)), 2),
            "mech_chw_supply_temp_c":       round(_temp_noise(thermal.chw_supply), 2),
            "mech_chw_return_temp_c":       round(_temp_noise(thermal.chw_return), 2),
            "mech_chw_delta_t_c":           round(float(np.clip(thermal.chw_delta_t + RNG.normal(0, 0.1), 0, 20)), 2),
            # Environmental safety
            "env_leak_detection_zone_a":    int(leak_a),
            "env_leak_detection_zone_b":    int(leak_b),
            "env_vesda_smoke_ppm":          round(float(np.clip(smoke_ppm, 0, 2.0)), 4),
            "env_door_contact_mez":         int(door_mez),
            "env_door_contact_whitespace":  int(door_ws),
            # IT
            "it_cpu_utilization_pct":       round(float(np.clip(cpu_pct + RNG.normal(0, 0.3), 5, 100)), 2),
            "it_network_ingress_mbps":      round(float(np.clip(net_ingress + RNG.normal(0, 3), 0, 5000)), 2),
            "it_network_egress_mbps":       round(float(np.clip(net_egress + RNG.normal(0, 2), 0, 4000)), 2),
            "it_network_packet_loss_pct":   round(float(np.clip(net_loss + abs(RNG.normal(0, 0.005)), 0, 100)), 4),
            "it_storage_io_mbps":           round(float(np.clip(storage_io, 0, 1500)), 2),
            # Labels
            "label_is_anomaly":             bool(is_anomaly),
            "label_anomaly_id":             anomaly_id if is_anomaly else "NORMAL",
            "label_anomaly_name":           a_name if is_anomaly else "Normal Operation",
            "label_subsystem":              a_sub if is_anomaly else "—",
            "label_severity":               int(severity),
            "label_onset_phase":            phase_str if phase_str else "NORMAL",
            "label_in_warning_window":      bool(in_warning),
            "label_anomaly_instance_id":    instance_id if is_anomaly else "",
        }

        buffer.append(row)

        if len(buffer) >= chunk_size:
            yield pd.DataFrame(buffer)
            buffer.clear()

    if buffer:
        yield pd.DataFrame(buffer)


def apply_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Cast columns to spec-defined dtypes."""
    df["timestamp_utc"] = df["timestamp_utc"].astype("string")
    df["timestamp_unix"] = df["timestamp_unix"].astype("int64")
    df["sim_day"] = df["sim_day"].astype("int16")
    df["hour_of_day"] = df["hour_of_day"].astype("int8")
    df["day_of_week"] = df["day_of_week"].astype("int8")
    df["quarter"] = df["quarter"].astype("int8")
    df["pwr_ats_state_mode"] = df["pwr_ats_state_mode"].astype("int8")
    df["env_leak_detection_zone_a"] = df["env_leak_detection_zone_a"].astype("int8")
    df["env_leak_detection_zone_b"] = df["env_leak_detection_zone_b"].astype("int8")
    df["env_door_contact_mez"] = df["env_door_contact_mez"].astype("int8")
    df["env_door_contact_whitespace"] = df["env_door_contact_whitespace"].astype("int8")
    df["label_severity"] = df["label_severity"].astype("int8")

    float32_cols = [
        "pwr_utility_voltage_v", "pwr_ups_load_pct", "pwr_ups_battery_soc",
        "pwr_ups_runtime_remaining_min", "pwr_rack_draw_kw", "pwr_total_facility_kw",
        "pwr_pdu_phase_a_current_a", "pwr_pdu_phase_b_current_a", "pwr_pdu_phase_c_current_a",
        "env_cold_aisle_temp_c", "env_hot_aisle_temp_c", "env_ambient_humidity_pct",
        "env_dew_point_c", "mech_crac_fan_speed_rpm", "mech_chilled_water_flow_gpm",
        "mech_chw_supply_temp_c", "mech_chw_return_temp_c", "mech_chw_delta_t_c",
        "env_vesda_smoke_ppm", "it_cpu_utilization_pct", "it_network_ingress_mbps",
        "it_network_egress_mbps", "it_network_packet_loss_pct", "it_storage_io_mbps",
    ]
    for col in float32_cols:
        df[col] = df[col].astype("float32")

    return df
