"""
Dataset Generator — run this script to produce the full simulation output.
NSBM-DC-SIM-001 v1.0

Outputs (per spec Section 11.1):
  dc_sim_full_dataset.parquet
  dc_sim_train.parquet
  dc_sim_val.parquet
  dc_sim_test.parquet
  dc_sim_anomaly_index.csv
"""

import os
import sys
import time
import math
import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# Ensure local module is importable
sys.path.insert(0, os.path.dirname(__file__))

from datacenter_simulator import (
    simulate, apply_dtypes, build_anomaly_schedule,
    ANOMALY_META, TOTAL_STEPS, STEPS_PER_DAY, SIM_START
)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CHUNK_SIZE = 50_000          # rows per processing chunk


def path(name: str) -> str:
    return os.path.join(OUTPUT_DIR, name)


def collect_anomaly_index(events) -> pd.DataFrame:
    """Build the anomaly_index CSV from scheduled events."""
    from datetime import timedelta
    rows = []
    for ev in events:
        start_ts = SIM_START + timedelta(seconds=int(ev.start_step) * 10)
        end_ts = SIM_START + timedelta(seconds=int(ev.end_step) * 10)
        name, subsystem = ANOMALY_META.get(ev.anomaly_id, ("Unknown", "UNKNOWN"))
        rows.append({
            "anomaly_id":           ev.anomaly_id,
            "anomaly_name":         name,
            "subsystem":            subsystem,
            "instance_uuid":        ev.instance_id,
            "start_step":           ev.start_step,
            "end_step":             ev.end_step,
            "start_time_utc":       start_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end_time_utc":         end_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "duration_steps":       ev.end_step - ev.start_step,
            "duration_minutes":     round((ev.end_step - ev.start_step) * 10 / 60, 2),
        })
    return pd.DataFrame(rows)


def generate_dataset(sample_fraction: float = 1.0):
    """
    Generate the full dataset (or a fraction for testing).
    
    Args:
        sample_fraction: 1.0 = full 18-month simulation (~4.7M rows)
                         0.01 = ~47K rows for rapid testing
    """
    total_target = int(TOTAL_STEPS * sample_fraction)
    print(f"[Generator] Target rows: {total_target:,}  (fraction={sample_fraction})")
    print(f"[Generator] Output directory: {OUTPUT_DIR}")

    # ── 1. Write full dataset in chunks via PyArrow ──
    full_path = path("dc_sim_full_dataset.parquet")
    writer = None
    schema = None
    row_count = 0
    t_start = time.time()

    for chunk_df in simulate(chunk_size=CHUNK_SIZE):
        if row_count >= total_target:
            break
        remaining = total_target - row_count
        if len(chunk_df) > remaining:
            chunk_df = chunk_df.iloc[:remaining]

        chunk_df = apply_dtypes(chunk_df)

        table = pa.Table.from_pandas(chunk_df, preserve_index=False)

        if writer is None:
            schema = table.schema
            writer = pq.ParquetWriter(full_path, schema, compression="snappy")

        writer.write_table(table)
        row_count += len(chunk_df)

        elapsed = time.time() - t_start
        rate = row_count / elapsed if elapsed > 0 else 0
        eta = (total_target - row_count) / rate if rate > 0 else 0
        print(f"  [{row_count:>9,} / {total_target:>9,}]  "
              f"{rate:>8,.0f} rows/s  ETA {eta:>6.1f}s", end="\r", flush=True)

    if writer:
        writer.close()
    print(f"\n[Generator] Full dataset written: {row_count:,} rows → {full_path}")

    # ── 2. Load full dataset and partition ──
    print("[Generator] Partitioning into train/val/test splits ...")
    full_df = pd.read_parquet(full_path)

    # Temporal holdout: last 3 months (90 days) = test
    # Per spec Section 9.1
    test_day_start = TOTAL_STEPS - (90 * STEPS_PER_DAY)
    if sample_fraction < 1.0:
        test_day_start = int(total_target * 0.85)

    test_mask = full_df.index >= test_day_start
    non_test_df = full_df[~test_mask].reset_index(drop=True)
    test_df = full_df[test_mask].reset_index(drop=True)

    # 70/15 split of non-test (≈ 70/15/15 overall)
    n_non_test = len(non_test_df)
    train_end = int(n_non_test * (70 / 85))   # 70 out of 85%

    train_df = non_test_df.iloc[:train_end].reset_index(drop=True)
    val_df = non_test_df.iloc[train_end:].reset_index(drop=True)

    train_df.to_parquet(path("dc_sim_train.parquet"), index=False, compression="snappy")
    val_df.to_parquet(path("dc_sim_val.parquet"), index=False, compression="snappy")
    test_df.to_parquet(path("dc_sim_test.parquet"), index=False, compression="snappy")

    print(f"[Generator] Train: {len(train_df):,}  Val: {len(val_df):,}  Test: {len(test_df):,}")

    # ── 3. Anomaly index CSV ──
    print("[Generator] Building anomaly index ...")
    events = build_anomaly_schedule()
    anomaly_index = collect_anomaly_index(events)
    anomaly_index.to_csv(path("dc_sim_anomaly_index.csv"), index=False)
    print(f"[Generator] Anomaly index: {len(anomaly_index)} events → {path('dc_sim_anomaly_index.csv')}")

    # ── 4. Summary statistics ──
    print("\n── Dataset Summary ──────────────────────────────────")
    print(f"  Total rows:         {len(full_df):>12,}")
    n_anom = full_df["label_is_anomaly"].sum()
    print(f"  Anomaly rows:       {n_anom:>12,}  ({100*n_anom/len(full_df):.1f}%)")
    print(f"  Normal rows:        {len(full_df)-n_anom:>12,}  ({100*(len(full_df)-n_anom)/len(full_df):.1f}%)")
    print(f"  Unique anomaly IDs: {full_df['label_anomaly_id'].nunique()-1}")
    print(f"  Columns:            {len(full_df.columns)}")
    print("\n  Anomaly distribution:")
    vc = full_df[full_df.label_is_anomaly]["label_anomaly_id"].value_counts()
    for aid, cnt in vc.items():
        print(f"    {aid:<12}  {cnt:>8,} rows")
    print("─────────────────────────────────────────────────────")

    total_time = time.time() - t_start
    print(f"\n[Generator] Complete in {total_time:.1f}s")
    return full_df


def demo_live_inference(df: pd.DataFrame, n_samples: int = 20):
    """Run the live inference engine on a sample of the dataset."""
    from live_inference import LiveInferenceEngine

    print("\n── Live Inference Demo ──────────────────────────────")
    engine = LiveInferenceEngine()

    # Seed from first 180 rows as "historical"
    seed_rows = df.head(180).to_dict(orient="records")
    engine.seed_buffer(seed_rows)

    # Run inference on a mix of normal and anomaly rows
    anom_rows = df[df.label_is_anomaly].head(n_samples // 2)
    norm_rows = df[~df.label_is_anomaly].head(n_samples // 2)
    sample_df = pd.concat([norm_rows, anom_rows]).sample(frac=1, random_state=42).reset_index(drop=True)

    hits = 0
    for _, row in sample_df.iterrows():
        snap = row.to_dict()
        result = engine.infer(snap)
        true_id = str(row["label_anomaly_id"])
        pred_id = str(result["predicted_anomaly_id"])
        correct = (true_id == pred_id) or (true_id == "NORMAL" and pred_id == "NORMAL")
        if correct:
            hits += 1
        status = "✓" if correct else "✗"
        print(f"  {status} True: {true_id:<12}  Pred: {pred_id:<12}  "
              f"Conf: {result['confidence_score']:.2f}  "
              f"Sev: {result['severity_predicted']}  "
              f"Lat: {result['inference_latency_ms']:.2f}ms"
              + (f"  🚨 {result['alert_message']}" if result["alert_triggered"] else ""))

    print(f"\n  Demo accuracy: {hits}/{n_samples} ({100*hits/n_samples:.0f}%)")
    print("─────────────────────────────────────────────────────")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="NSBM-DC-SIM-001 Dataset Generator")
    parser.add_argument(
        "--fraction", type=float, default=1.0,
        help="Fraction of full 18-month simulation to generate (0.01 for quick test)"
    )
    parser.add_argument("--no-inference-demo", action="store_true",
                        help="Skip live inference demo")
    args = parser.parse_args()

    df = generate_dataset(sample_fraction=args.fraction)

    if not args.no_inference_demo:
        demo_live_inference(df)

    print("\nOutput files:")
    for fname in ["dc_sim_full_dataset.parquet", "dc_sim_train.parquet",
                  "dc_sim_val.parquet", "dc_sim_test.parquet", "dc_sim_anomaly_index.csv"]:
        fpath = path(fname)
        if os.path.exists(fpath):
            size_mb = os.path.getsize(fpath) / 1024 / 1024
            print(f"  {fname:<40} {size_mb:>8.2f} MB")
