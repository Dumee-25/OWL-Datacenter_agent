"""
Train Isolation Forest on normal datacenter sensor data.
"""

import sys
import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import IsolationForest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import (
    MODELS_DIR, IF_MODEL_PATH,
    IF_CONTAMINATION, IF_N_ESTIMATORS, IF_RANDOM_STATE,
)


def train_isolation_forest():
    """Train IF on the prepared normal-only feature matrix."""
    print("=" * 60)
    print("ISOLATION FOREST TRAINING")
    print("=" * 60)

    # Load prepared data
    data_path = MODELS_DIR / "if_training_data.npy"
    if not data_path.exists():
        print(f"ERROR: Training data not found at {data_path}")
        print("Run prepare_dataset.py first.")
        sys.exit(1)

    X = np.load(data_path)
    print(f"\n[1/3] Loaded training data: {X.shape}")

    # Train model
    print(f"\n[2/3] Training Isolation Forest ...")
    print(f"  n_estimators:  {IF_N_ESTIMATORS}")
    print(f"  contamination: {IF_CONTAMINATION}")
    print(f"  random_state:  {IF_RANDOM_STATE}")

    model = IsolationForest(
        n_estimators=IF_N_ESTIMATORS,
        contamination=IF_CONTAMINATION,
        random_state=IF_RANDOM_STATE,
        n_jobs=-1,
        verbose=1,
    )
    model.fit(X)

    # Save model
    joblib.dump(model, IF_MODEL_PATH)
    print(f"\n[3/3] Model saved to {IF_MODEL_PATH.name}")

    # Quick validation
    scores = model.decision_function(X)
    predictions = model.predict(X)
    n_anomalies = (predictions == -1).sum()
    print(f"\n  Training set validation:")
    print(f"    Samples:         {len(X):,}")
    print(f"    Flagged anomaly: {n_anomalies:,} ({100*n_anomalies/len(X):.2f}%)")
    print(f"    Score range:     [{scores.min():.4f}, {scores.max():.4f}]")
    print(f"    Score mean:      {scores.mean():.4f}")

    print("\n" + "=" * 60)
    print("ISOLATION FOREST TRAINING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    train_isolation_forest()
