"""
Dataset Preparation — loads training parquet, filters to normal data,
computes features, normalizes, and creates sliding windows for LSTM.
"""

import sys
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler

# Add parent dir for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import (
    TRAIN_PARQUET, VAL_PARQUET, SCALER_PATH, MODELS_DIR,
    SENSOR_COLUMNS, DERIVED_FEATURES, ALL_FEATURES,
    DIURNAL_CPU_EXPECTED, LSTM_WINDOW_SIZE,
)


def compute_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the 8 derived features on a full DataFrame."""
    df = df.copy()

    # 1. CPU vs diurnal delta
    expected = df["hour_of_day"].map(DIURNAL_CPU_EXPECTED).astype("float32")
    df["feat_cpu_vs_diurnal_delta"] = (df["it_cpu_utilization_pct"] - expected).astype("float32")

    # 2. UPS discharge rate (rolling 10-sample slope)
    soc = df["pwr_ups_battery_soc"].astype("float64").values
    slopes = np.zeros(len(soc), dtype="float32")
    for i in range(9, len(soc)):
        window = soc[i-9:i+1]
        slopes[i] = float(np.polyfit(range(10), window, 1)[0])
    df["feat_ups_discharge_rate"] = slopes

    # 3. CHW delta-T
    df["feat_chw_delta_t"] = (
        df["mech_chw_return_temp_c"] - df["mech_chw_supply_temp_c"]
    ).astype("float32")

    # 4. Dew point margin
    df["feat_dew_point_margin"] = (
        df["env_cold_aisle_temp_c"] - df["env_dew_point_c"]
    ).astype("float32")

    # 5. Phase imbalance
    phases = df[["pwr_pdu_phase_a_current_a", "pwr_pdu_phase_b_current_a", "pwr_pdu_phase_c_current_a"]].astype("float32")
    phase_max = phases.max(axis=1)
    phase_min = phases.min(axis=1)
    phase_mean = phases.mean(axis=1)
    df["feat_phase_imbalance_pct"] = (
        ((phase_max - phase_min) / phase_mean.replace(0, np.nan)).fillna(0) * 100
    ).astype("float32")

    # 6. Network asymmetry
    df["feat_network_asymmetry"] = (
        df["it_network_egress_mbps"] / df["it_network_ingress_mbps"].replace(0, np.nan)
    ).fillna(0).astype("float32")

    # 7. Rack draw per CPU
    df["feat_rack_draw_per_cpu"] = (
        df["pwr_rack_draw_kw"] / df["it_cpu_utilization_pct"].replace(0, np.nan)
    ).fillna(0).astype("float32")

    # 8. Cold aisle 5-min trend (30-sample slope)
    cold = df["env_cold_aisle_temp_c"].astype("float64").values
    trends = np.zeros(len(cold), dtype="float32")
    for i in range(29, len(cold)):
        window = cold[i-29:i+1]
        trends[i] = float(np.polyfit(range(30), window, 1)[0])
    df["feat_cold_aisle_trend_5m"] = trends

    return df


def prepare_training_data():
    """
    Main preparation pipeline:
    1. Load train parquet
    2. Filter to normal-only rows
    3. Compute derived features
    4. Fit and save StandardScaler
    5. Create and save feature matrix for IF
    6. Create and save sliding windows for LSTM
    """
    print("=" * 60)
    print("DATASET PREPARATION")
    print("=" * 60)

    # ── 1. Load data ──
    print(f"\n[1/6] Loading training data from {TRAIN_PARQUET.name} ...")
    df = pd.read_parquet(TRAIN_PARQUET)
    print(f"  Total rows: {len(df):,}")

    # ── 2. Filter to normal-only ──
    print("\n[2/6] Filtering to normal-only rows ...")
    normal_df = df[df["label_is_anomaly"] == False].reset_index(drop=True)
    print(f"  Normal rows: {len(normal_df):,} ({100*len(normal_df)/len(df):.1f}%)")

    # ── 3. Compute derived features ──
    print("\n[3/6] Computing derived features ...")
    normal_df = compute_derived_features(normal_df)

    # Extract feature matrix
    feature_matrix = normal_df[ALL_FEATURES].values.astype(np.float32)
    print(f"  Feature matrix shape: {feature_matrix.shape}")

    # Handle NaN/Inf
    feature_matrix = np.nan_to_num(feature_matrix, nan=0.0, posinf=0.0, neginf=0.0)

    # ── 4. Fit scaler ──
    print("\n[4/6] Fitting StandardScaler ...")
    scaler = StandardScaler()
    feature_matrix_scaled = scaler.fit_transform(feature_matrix)
    joblib.dump(scaler, SCALER_PATH)
    print(f"  Scaler saved to {SCALER_PATH.name}")

    # ── 5. Save IF training data ──
    if_path = MODELS_DIR / "if_training_data.npy"
    np.save(if_path, feature_matrix_scaled)
    print(f"\n[5/6] IF training data saved: {if_path.name} shape={feature_matrix_scaled.shape}")

    # ── 6. Create LSTM sliding windows ──
    print(f"\n[6/6] Creating LSTM sliding windows (window={LSTM_WINDOW_SIZE}) ...")

    # Only use sensor columns for LSTM (not derived features — those are real-time computed)
    sensor_matrix = normal_df[SENSOR_COLUMNS].values.astype(np.float32)
    sensor_matrix = np.nan_to_num(sensor_matrix, nan=0.0, posinf=0.0, neginf=0.0)

    # Scale sensor columns using a subset of the scaler
    sensor_scaler = StandardScaler()
    sensor_matrix_scaled = sensor_scaler.fit_transform(sensor_matrix)
    joblib.dump(sensor_scaler, MODELS_DIR / "sensor_scaler.joblib")

    windows = []
    for i in range(len(sensor_matrix_scaled) - LSTM_WINDOW_SIZE + 1):
        windows.append(sensor_matrix_scaled[i:i + LSTM_WINDOW_SIZE])

    windows = np.array(windows, dtype=np.float32)
    lstm_path = MODELS_DIR / "lstm_training_windows.npy"
    np.save(lstm_path, windows)
    print(f"  LSTM windows saved: {lstm_path.name} shape={windows.shape}")

    print("\n" + "=" * 60)
    print("PREPARATION COMPLETE")
    print(f"  IF data:     {if_path} ({feature_matrix_scaled.shape})")
    print(f"  LSTM windows: {lstm_path} ({windows.shape})")
    print(f"  Scaler:      {SCALER_PATH}")
    print("=" * 60)

    return feature_matrix_scaled, windows


if __name__ == "__main__":
    prepare_training_data()
