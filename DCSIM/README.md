# NSBM-DC-SIM-001 — Tier III Datacenter Simulation Engine
### Dataset Generation for Anomaly Detection Training

**Version:** 1.0  
**Prepared for:** NSBM Artificial Intelligence Association — Anomaly Detection Research Track

---

## Overview

This package generates a large, realistic, labeled multivariate time-series dataset representing 10-second telemetry snapshots from a Tier III datacenter. It is designed to train supervised and semi-supervised anomaly detection models, including multivariate classifiers, LSTM-based sequence models, and AI agent decision systems.

---

## Files

| File | Purpose |
|---|---|
| `datacenter_simulator.py` | Core simulation engine — sensor state machines, anomaly injector, diurnal profiles |
| `generate_dataset.py` | Main runner — generates all Parquet/CSV output files |
| `feature_engineering.py` | Derived feature computation (rolling slopes, deltas, derived ratios) |
| `live_inference.py` | Live 10-second inference engine with rolling buffer and rule-based classifier |
| `output/` | Generated dataset files (see below) |

---

## Quick Start

### Install dependencies
```bash
pip install pandas numpy pyarrow
```

### Generate full 18-month dataset (~4.7M rows)
```bash
python generate_dataset.py --fraction 1.0
```
Estimated runtime: ~20–25 minutes. Output: ~550 MB Parquet.

### Generate a test fraction (fast)
```bash
python generate_dataset.py --fraction 0.05
# 0.01 = ~47K rows (fast validation)
# 0.1  = ~472K rows (covers first 55 days, 7+ anomaly types)
# 1.0  = ~4.7M rows (full 18-month simulation, all 18 anomaly types)
```

---

## Output Files

| File | Format | Contents |
|---|---|---|
| `dc_sim_full_dataset.parquet` | Parquet, snappy | Full dataset, all 44+ columns |
| `dc_sim_train.parquet` | Parquet | Training partition (70% of non-test data) |
| `dc_sim_val.parquet` | Parquet | Validation partition (15%) |
| `dc_sim_test.parquet` | Parquet | **Temporal holdout** (last 3 months) — no overlap with train/val |
| `dc_sim_anomaly_index.csv` | CSV | One row per injected anomaly event with timestamps, UUID |

---

## Dataset Schema (44 columns per row)

### Temporal (8 cols)
`timestamp_utc`, `timestamp_unix`, `sim_day`, `hour_of_day`, `day_of_week`, `is_business_hours`, `is_weekend`, `quarter`

### Power Sensors (10 cols)
`pwr_utility_voltage_v`, `pwr_ats_state_mode`, `pwr_ups_load_pct`, `pwr_ups_battery_soc`, `pwr_ups_runtime_remaining_min`, `pwr_rack_draw_kw`, `pwr_total_facility_kw`, `pwr_pdu_phase_a_current_a`, `pwr_pdu_phase_b_current_a`, `pwr_pdu_phase_c_current_a`

### Thermal Sensors (9 cols)
`env_cold_aisle_temp_c`, `env_hot_aisle_temp_c`, `env_ambient_humidity_pct`, `env_dew_point_c`, `mech_crac_fan_speed_rpm`, `mech_chilled_water_flow_gpm`, `mech_chw_supply_temp_c`, `mech_chw_return_temp_c`, `mech_chw_delta_t_c`

### Environmental Safety (5 cols)
`env_leak_detection_zone_a`, `env_leak_detection_zone_b`, `env_vesda_smoke_ppm`, `env_door_contact_mez`, `env_door_contact_whitespace`

### IT Infrastructure (5 cols)
`it_cpu_utilization_pct`, `it_network_ingress_mbps`, `it_network_egress_mbps`, `it_network_packet_loss_pct`, `it_storage_io_mbps`

### Labels (8 cols)
`label_is_anomaly`, `label_anomaly_id`, `label_anomaly_name`, `label_subsystem`, `label_severity`, `label_onset_phase`, `label_in_warning_window`, `label_anomaly_instance_id`

---

## Anomaly Catalog (18 anomaly types)

| ID | Name | Subsystem | Events |
|---|---|---|---|
| PWR-001 | Utility Grid Undervoltage | POWER | 14 |
| PWR-002 | UPS Battery String Degradation | POWER | 3 (chronic) |
| PWR-003 | PDU Branch Silent Failure | POWER | 6 |
| PWR-004 | Generator Failure to Start | POWER | 2 |
| PWR-005 | Utility Brownout | POWER | 20 |
| THERM-001 | CRAC Fan Bearing Wear | THERMAL | 4 (chronic) |
| THERM-002 | Chilled Water Slow Leak | THERMAL | 3 |
| THERM-003 | Cold Aisle Containment Breach | THERMAL | 8 |
| THERM-004 | High Humidity Excursion | THERMAL | 5 (seasonal Q2/Q3) |
| THERM-005 | Chilled Water Supply Temp Rise | THERMAL | 4 |
| IT-001 | DDoS Network Flood | IT | 6 |
| IT-002 | CPU Runaway | IT | 8 |
| IT-003 | Network Brownout | IT | 10 |
| ENV-001 | VESDA Fire Pre-Alarm | ENVIRONMENTAL | 3 |
| ENV-002 | Unauthorized Physical Access | SECURITY | 5 |
| ENV-003 | Catastrophic Water Leak | ENVIRONMENTAL | 1 |
| CASC-001 | Heat Cascade Event | COMPOSITE | 2 |
| CASC-002 | Power-Cooling Cascade | COMPOSITE | 1 |

---

## Physical Correlation Rules (Enforced)

- **N-1:** Every +1 kW rack draw → +0.4°C hot aisle temp (20–40s lag)
- **N-2:** Rack draw = 2.5 + 0.08 × CPU% (linear); deviations signal faults
- **N-3:** CHW delta-T must be 6–8°C; collapse or spike indicates leaks/bypass failure
- **N-4:** Dew point must stay ≥5°C below cold aisle temp (condensation safety margin)
- **N-5:** Battery discharge rate proportional to UPS load; faster rate = degradation
- **N-6:** PDU phase currents balanced within 10% of each other
- **N-7:** Network egress = 60–90% of ingress; asymmetry indicates DDoS or exfiltration

---

## Feature Engineering

Compute derived features using `feature_engineering.py`:

```python
from feature_engineering import compute_features
df = compute_features(df)
```

Derived columns added:
- `feat_cpu_vs_diurnal_delta` — CPU deviation from expected diurnal profile
- `feat_ups_discharge_rate` — rolling 10-sample slope of battery SoC
- `feat_chw_delta_t` — return minus supply temperature
- `feat_dew_point_margin` — cold aisle temp minus dew point
- `feat_phase_imbalance_pct` — PDU phase current imbalance
- `feat_network_asymmetry` — egress/ingress ratio
- `feat_rack_draw_per_cpu` — decoupled power detection
- `feat_cold_aisle_trend_5m` — 5-minute rolling slope of cold aisle temp

---

## Live Inference Engine

```python
from live_inference import LiveInferenceEngine

engine = LiveInferenceEngine()

# Seed with 180 historical snapshots (30 minutes of history)
engine.seed_buffer(historical_snapshots)

# Process each 10-second snapshot
result = engine.infer(snapshot_dict)
# Returns: predicted_is_anomaly, predicted_anomaly_id, confidence_score,
#          top_contributing_sensors, severity_predicted, alert_triggered,
#          alert_message, inference_latency_ms
```

---

## Design Notes

- **Temporal holdout test set**: last 3 months of the simulation (not random sample) — prevents data leakage
- **Class imbalance**: raw data is ~85% normal; use SMOTE or time-aware augmentation for training
- **Noise model**: electrical ±0.5%, temperature ±0.3°C, flow ±1.5%
- **Seasonal variation**: ±3°C ambient offset per Sri Lanka quarterly climate; THERM-004 clustered in Q2/Q3 (southwest monsoon)
- **Pre-anomaly windows**: 30 samples (5 minutes) before each event carry `label_in_warning_window=True` with subtle precursor drift embedded in sensor values

---

*NSBM-DC-SIM-001 v1.0 — NSBM Green University, Department of Data Science*
