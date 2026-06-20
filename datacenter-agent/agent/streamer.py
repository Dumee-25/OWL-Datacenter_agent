"""
Streamer — reads simulation data and emits one snapshot per tick.
Supports both synchronous and async iteration.
"""

import asyncio
import time
import pandas as pd
import numpy as np
from typing import Iterator, AsyncIterator, Dict, Any, Optional
from pathlib import Path

from config.settings import (
    FULL_PARQUET, STEP_SECONDS, STREAM_SPEED_MULTIPLIER,
)
from config.logging_config import get_logger

logger = get_logger("agent.streamer")


class ParquetStreamer:
    """
    Reads a Parquet file row-by-row, yielding one snapshot dict per tick.
    Supports:
      - stream()       — synchronous generator (legacy, backward-compatible)
      - stream_async()  — async generator (runs on the event loop, no threading)
    """

    def __init__(
        self,
        parquet_path: Optional[Path] = None,
        speed_multiplier: float = STREAM_SPEED_MULTIPLIER,
        max_rows: Optional[int] = None,
    ):
        """
        Args:
            parquet_path: Path to the parquet file. Defaults to FULL_PARQUET.
            speed_multiplier: 1.0 = real-time (10s/tick), 0 = as fast as possible,
                              10.0 = 10× speed (1s/tick), etc.
            max_rows: Maximum number of rows to stream (None = all).
        """
        self.parquet_path = parquet_path or FULL_PARQUET
        self.speed_multiplier = speed_multiplier
        self.max_rows = max_rows
        self._df: Optional[pd.DataFrame] = None
        self._current_index = 0
        self._tick_delay = 0.0
        self._active_injections: Dict[str, Dict[str, Any]] = {}

    def _load(self) -> None:
        """Load the Parquet file into memory."""
        if not self.parquet_path.exists():
            raise FileNotFoundError(
                f"Parquet file not found: {self.parquet_path}\n"
                f"Run the DCSIM generator first: python DCSIM/generate_dataset.py"
            )
        logger.info(f"Loading {self.parquet_path.name} ...")
        self._df = pd.read_parquet(self.parquet_path)
        if self.max_rows:
            self._df = self._df.head(self.max_rows)
        logger.info(f"Loaded {len(self._df):,} rows")

        # Pre-compute tick delay
        if self.speed_multiplier > 0:
            self._tick_delay = STEP_SECONDS / self.speed_multiplier
        else:
            self._tick_delay = 0.0

    @property
    def total_rows(self) -> int:
        if self._df is None:
            self._load()
        return len(self._df)

    def inject_anomaly(self, sensor_name: str, value: float, duration_ticks: int = 10) -> None:
        """Inject a mock anomaly into the data stream."""
        self._active_injections[sensor_name] = {
            "value": value,
            "ticks_remaining": duration_ticks
        }
        logger.warning(f"Injected anomaly: {sensor_name} = {value} for {duration_ticks} ticks")

    def _snapshot_from_row(self, idx: int) -> Dict[str, Any]:
        """Convert a DataFrame row to a snapshot dict with Python-native types."""
        row = self._df.iloc[idx]
        snapshot = row.to_dict()

        # Convert numpy types to Python natives for JSON serialization
        for k, v in snapshot.items():
            if isinstance(v, (np.integer,)):
                snapshot[k] = int(v)
            elif isinstance(v, (np.floating,)):
                snapshot[k] = float(v)
            elif isinstance(v, (np.bool_,)):
                snapshot[k] = bool(v)

        # Apply active injected anomalies
        for sensor, injection in list(self._active_injections.items()):
            if injection["ticks_remaining"] > 0:
                snapshot[sensor] = injection["value"]
                injection["ticks_remaining"] -= 1
            else:
                del self._active_injections[sensor]

        return snapshot

    def stream(self) -> Iterator[Dict[str, Any]]:
        """
        Yield one snapshot dict per tick, optionally paced.
        This is the synchronous generator (legacy, backward-compatible).
        """
        if self._df is None:
            self._load()

        for idx in range(len(self._df)):
            self._current_index = idx
            yield self._snapshot_from_row(idx)

            if self._tick_delay > 0:
                time.sleep(self._tick_delay)

    async def stream_async(self) -> AsyncIterator[Dict[str, Any]]:
        """
        Async generator — yields one snapshot per tick using asyncio.sleep()
        instead of time.sleep(). Runs on the event loop, no threading needed.
        """
        if self._df is None:
            self._load()

        for idx in range(len(self._df)):
            self._current_index = idx
            yield self._snapshot_from_row(idx)

            if self._tick_delay > 0:
                await asyncio.sleep(self._tick_delay)
            else:
                await asyncio.sleep(0)  # Yield control to event loop in fast mode

    @property
    def progress(self) -> float:
        """Current streaming progress (0.0 to 1.0)."""
        if self._df is None or len(self._df) == 0:
            return 0.0
        return self._current_index / len(self._df)

    def reset(self) -> None:
        """Reset to start of file."""
        self._current_index = 0
