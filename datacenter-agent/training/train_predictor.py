"""
Train a Random Forest classifier to predict anomalies in the warning window (5 minutes before onset).
"""

import sys
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import (
    MODELS_DIR, SCALER_PATH, TRAIN_PARQUET, VAL_PARQUET, ALL_FEATURES
)
from training.prepare_dataset import compute_derived_features


def train_predictor():
    print("=" * 60)
    print("PREDICTIVE MODEL TRAINING (PRE-ANOMALY WARNING)")
    print("=" * 60)

    # 1. Load data
    if not TRAIN_PARQUET.exists():
        print(f"ERROR: Training data not found at {TRAIN_PARQUET}")
        sys.exit(1)
        
    print(f"\n[1/4] Loading training parquet: {TRAIN_PARQUET.name}")
    df_train = pd.read_parquet(TRAIN_PARQUET)
    
    # 2. Compute features and filter
    print("\n[2/4] Engineering features and preparing targets ...")
    df_train_feats = compute_derived_features(df_train)
    
    # We want to classify between normal (0) and warning/drift window (1).
    # Ignore actual anomalies so we don't confuse the classifier.
    df_train_filtered = df_train_feats[df_train_feats["label_is_anomaly"] == False].reset_index(drop=True)
    
    X_train = df_train_filtered[ALL_FEATURES].values
    X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    y_train = df_train_filtered["label_in_warning_window"].astype(int).values
    
    print(f"  Training shape: X={X_train.shape}, y={y_train.shape}")
    print(f"  Class balance: Normal={np.sum(y_train == 0):,}, Warning={np.sum(y_train == 1):,}")

    # Load scaler and transform
    if not SCALER_PATH.exists():
        print(f"ERROR: Scaler not found at {SCALER_PATH}. Run prepare_dataset.py first.")
        sys.exit(1)
    scaler = joblib.load(SCALER_PATH)
    X_train_scaled = scaler.transform(X_train)

    # 3. Train Classifier
    print("\n[3/4] Training Random Forest warning classifier ...")
    # Using high class_weight to handle class imbalance (warnings are less frequent than normal)
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
        max_depth=12,
        n_jobs=-1,
        verbose=1
    )
    model.fit(X_train_scaled, y_train)

    # 4. Save and Validate
    predictor_path = MODELS_DIR / "predictor.joblib"
    joblib.dump(model, predictor_path)
    print(f"\n[4/4] Warning predictor saved to {predictor_path.name}")

    # Validation on Val set if it exists
    if VAL_PARQUET.exists():
        print(f"\nEvaluating on Validation Set: {VAL_PARQUET.name}")
        df_val = pd.read_parquet(VAL_PARQUET)
        df_val_feats = compute_derived_features(df_val)
        df_val_filtered = df_val_feats[df_val_feats["label_is_anomaly"] == False].reset_index(drop=True)
        
        X_val = df_val_filtered[ALL_FEATURES].values
        X_val = np.nan_to_num(X_val, nan=0.0, posinf=0.0, neginf=0.0)
        y_val = df_val_filtered["label_in_warning_window"].astype(int).values
        
        X_val_scaled = scaler.transform(X_val)
        y_pred = model.predict(X_val_scaled)
        
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_val, y_pred))
        print("\nClassification Report:")
        print(classification_report(y_val, y_pred))

    print("\n" + "=" * 60)
    print("PREDICTIVE MODEL TRAINING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    train_predictor()
