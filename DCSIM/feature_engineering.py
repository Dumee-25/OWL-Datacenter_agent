"""
Feature engineering for the datacenter simulation dataset.
Implements all derived features from spec Section 9.3.
"""

import numpy as np
import pandas as pd


# Expected CPU by hour of day (mean of diurnal profile bounds, non-weekend)
DIURNAL_CPU_EXPECTED = {
    0: 21.5, 1: 21.5, 2: 21.5, 3: 21.5, 4: 21.5, 5: 21.5,
    6: 42.5, 7: 42.5, 8: 42.5,
    9: 65.0, 10: 65.0, 11: 65.0, 12: 65.0, 13: 65.0,
    14: 65.0, 15: 65.0, 16: 65.0,
    17: 52.5, 18: 52.5, 19: 52.5,
    20: 37.5, 21: 37.5, 22: 37.5, 23: 37.5,
}


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add all derived feature columns to the dataframe.
    Requires the full dataset in-memory or at least rolling window context.
    For rolling features, operates on the DataFrame as-is (assumes sorted by time).
    """
    df = df.copy()

    # feat_cpu_vs_diurnal_delta
    expected = df["hour_of_day"].map(DIURNAL_CPU_EXPECTED).astype("float32")
    df["feat_cpu_vs_diurnal_delta"] = (df["it_cpu_utilization_pct"] - expected).astype("float32")

    # feat_ups_discharge_rate — rolling 10-sample slope of battery_soc
    soc = df["pwr_ups_battery_soc"].astype("float64")
    slopes = []
    vals = soc.values
    for i in range(len(vals)):
        if i < 9:
            slopes.append(0.0)
        else:
            window = vals[i-9:i+1]
            slope = float(np.polyfit(range(10), window, 1)[0])
            slopes.append(slope)
    df["feat_ups_discharge_rate"] = np.array(slopes, dtype="float32")

    # feat_chw_delta_t
    df["feat_chw_delta_t"] = (
        df["mech_chw_return_temp_c"] - df["mech_chw_supply_temp_c"]
    ).astype("float32")

    # feat_dew_point_margin
    df["feat_dew_point_margin"] = (
        df["env_cold_aisle_temp_c"] - df["env_dew_point_c"]
    ).astype("float32")

    # feat_phase_imbalance_pct
    phases = df[["pwr_pdu_phase_a_current_a",
                 "pwr_pdu_phase_b_current_a",
                 "pwr_pdu_phase_c_current_a"]].astype("float32")
    phase_max = phases.max(axis=1)
    phase_min = phases.min(axis=1)
    phase_mean = phases.mean(axis=1)
    df["feat_phase_imbalance_pct"] = (
        ((phase_max - phase_min) / phase_mean.replace(0, np.nan)).fillna(0) * 100
    ).astype("float32")

    # feat_network_asymmetry
    df["feat_network_asymmetry"] = (
        df["it_network_egress_mbps"] /
        df["it_network_ingress_mbps"].replace(0, np.nan)
    ).fillna(0).astype("float32")

    # feat_rack_draw_per_cpu
    df["feat_rack_draw_per_cpu"] = (
        df["pwr_rack_draw_kw"] /
        df["it_cpu_utilization_pct"].replace(0, np.nan)
    ).fillna(0).astype("float32")

    # feat_cold_aisle_trend_5m — rolling 30-sample slope
    cold = df["env_cold_aisle_temp_c"].astype("float64")
    trends = []
    vals = cold.values
    for i in range(len(vals)):
        if i < 29:
            trends.append(0.0)
        else:
            window = vals[i-29:i+1]
            slope = float(np.polyfit(range(30), window, 1)[0])
            trends.append(slope)
    df["feat_cold_aisle_trend_5m"] = np.array(trends, dtype="float32")

    return df
