"""
Train LSTM Autoencoder on normal datacenter sensor windows (PyTorch).
The autoencoder learns to reconstruct normal patterns;
high reconstruction error at inference time = anomaly.
"""

import sys
import json
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config.settings import (
    MODELS_DIR, LSTM_MODEL_PATH,
    LSTM_WINDOW_SIZE, LSTM_ENCODING_DIM,
    LSTM_EPOCHS, LSTM_BATCH_SIZE, LSTM_LEARNING_RATE,
    LSTM_VALIDATION_SPLIT,
)


class LSTMAutoencoder(nn.Module):
    """
    LSTM Autoencoder for time-series anomaly detection.

    Architecture:
        Encoder: LSTM(64) → LSTM(encoding_dim) → take last hidden state
        Decoder: repeat → LSTM(encoding_dim) → LSTM(64) → Linear(n_features)
    """

    def __init__(self, n_features: int, encoding_dim: int = 16):
        super().__init__()
        self.n_features = n_features
        self.encoding_dim = encoding_dim

        # Encoder
        self.encoder_lstm1 = nn.LSTM(n_features, 64, batch_first=True)
        self.encoder_lstm2 = nn.LSTM(64, encoding_dim, batch_first=True)

        # Decoder
        self.decoder_lstm1 = nn.LSTM(encoding_dim, encoding_dim, batch_first=True)
        self.decoder_lstm2 = nn.LSTM(encoding_dim, 64, batch_first=True)
        self.output_layer = nn.Linear(64, n_features)

    def forward(self, x):
        # x shape: (batch, window_size, n_features)
        window_size = x.size(1)

        # Encode
        enc1, _ = self.encoder_lstm1(x)
        enc2, _ = self.encoder_lstm2(enc1)
        # Take last timestep as bottleneck
        bottleneck = enc2[:, -1, :]  # (batch, encoding_dim)

        # Decode: repeat bottleneck across timesteps
        repeated = bottleneck.unsqueeze(1).repeat(1, window_size, 1)
        dec1, _ = self.decoder_lstm1(repeated)
        dec2, _ = self.decoder_lstm2(dec1)
        output = self.output_layer(dec2)  # (batch, window_size, n_features)

        return output


def train_lstm_autoencoder():
    """Train the LSTM Autoencoder on normal sliding windows."""
    print("=" * 60)
    print("LSTM AUTOENCODER TRAINING (PyTorch)")
    print("=" * 60)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Device] Using: {device}")

    # Load prepared windows
    windows_path = MODELS_DIR / "lstm_training_windows.npy"
    if not windows_path.exists():
        print(f"ERROR: Training windows not found at {windows_path}")
        print("Run prepare_dataset.py first.")
        sys.exit(1)

    X = np.load(windows_path)
    print(f"\n[1/4] Loaded training windows: {X.shape}")
    print(f"  Window size:  {X.shape[1]} steps ({X.shape[1] * 10}s)")
    print(f"  Features:     {X.shape[2]}")
    print(f"  Total windows: {X.shape[0]:,}")

    # Train/val split
    n_val = int(len(X) * LSTM_VALIDATION_SPLIT)
    n_train = len(X) - n_val
    X_train, X_val = X[:n_train], X[n_train:]

    train_tensor = torch.FloatTensor(X_train)
    val_tensor = torch.FloatTensor(X_val)

    train_loader = DataLoader(
        TensorDataset(train_tensor, train_tensor),  # autoencoder: input = target
        batch_size=LSTM_BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(val_tensor, val_tensor),
        batch_size=LSTM_BATCH_SIZE,
        shuffle=False,
    )

    # Build model
    print(f"\n[2/4] Building LSTM Autoencoder ...")
    model = LSTMAutoencoder(
        n_features=X.shape[2],
        encoding_dim=LSTM_ENCODING_DIM,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")
    print(f"  Architecture: LSTM(64) → LSTM({LSTM_ENCODING_DIM}) → LSTM({LSTM_ENCODING_DIM}) → LSTM(64) → Linear({X.shape[2]})")

    # Training setup
    optimizer = torch.optim.Adam(model.parameters(), lr=LSTM_LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6,
    )
    criterion = nn.MSELoss()

    print(f"\n[3/4] Training ...")
    print(f"  Epochs:     {LSTM_EPOCHS}")
    print(f"  Batch size: {LSTM_BATCH_SIZE}")
    print(f"  Train:      {n_train:,} windows")
    print(f"  Validation: {n_val:,} windows")

    best_val_loss = float("inf")
    patience_counter = 0
    patience_limit = 5

    for epoch in range(LSTM_EPOCHS):
        # Train
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch_x.size(0)
        train_loss /= n_train

        # Validate
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                output = model(batch_x)
                loss = criterion(output, batch_y)
                val_loss += loss.item() * batch_x.size(0)
        val_loss /= n_val

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        print(f"  Epoch {epoch+1:3d}/{LSTM_EPOCHS} — train_loss: {train_loss:.6f} | val_loss: {val_loss:.6f} | lr: {current_lr:.2e}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best model
            torch.save({
                "model_state_dict": model.state_dict(),
                "n_features": X.shape[2],
                "encoding_dim": LSTM_ENCODING_DIM,
                "window_size": X.shape[1],
            }, LSTM_MODEL_PATH)
        else:
            patience_counter += 1
            if patience_counter >= patience_limit:
                print(f"\n  Early stopping at epoch {epoch+1} (no improvement for {patience_limit} epochs)")
                break

    # Reload best model
    checkpoint = torch.load(LSTM_MODEL_PATH, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"\n[4/4] Best model saved to {LSTM_MODEL_PATH.name} (val_loss: {best_val_loss:.6f})")

    # Compute reconstruction error statistics
    print("\n  Computing reconstruction error statistics ...")
    model.eval()
    all_tensor = torch.FloatTensor(X).to(device)
    mse_list = []

    with torch.no_grad():
        for i in range(0, len(X), LSTM_BATCH_SIZE):
            batch = all_tensor[i:i + LSTM_BATCH_SIZE]
            reconstructed = model(batch)
            mse = torch.mean((batch - reconstructed) ** 2, dim=(1, 2))
            mse_list.append(mse.cpu().numpy())

    mse_per_window = np.concatenate(mse_list)

    print(f"  MSE statistics (normal data):")
    print(f"    Mean:   {mse_per_window.mean():.6f}")
    print(f"    Std:    {mse_per_window.std():.6f}")
    print(f"    Median: {np.median(mse_per_window):.6f}")
    print(f"    P95:    {np.percentile(mse_per_window, 95):.6f}")
    print(f"    P99:    {np.percentile(mse_per_window, 99):.6f}")
    print(f"    Max:    {mse_per_window.max():.6f}")
    print(f"\n  Recommended LSTM_MSE_THRESHOLD: {np.percentile(mse_per_window, 99):.6f}")

    # Save stats
    stats = {
        "mean": float(mse_per_window.mean()),
        "std": float(mse_per_window.std()),
        "p95": float(np.percentile(mse_per_window, 95)),
        "p99": float(np.percentile(mse_per_window, 99)),
        "max": float(mse_per_window.max()),
    }
    stats_path = MODELS_DIR / "lstm_mse_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  MSE stats saved to {stats_path.name}")

    print("\n" + "=" * 60)
    print("LSTM AUTOENCODER TRAINING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    train_lstm_autoencoder()
