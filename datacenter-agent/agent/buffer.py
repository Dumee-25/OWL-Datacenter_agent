"""
Rolling Buffer — maintains per-sensor deques of the last BUFFER_SIZE readings.
Provides windowed access for LSTM and rolling feature computation.
"""

import numpy as np
from collections import deque
from typing import Dict, List, Any, Optional

from config.settings import BUFFER_SIZE, SENSOR_COLUMNS


class RollingBuffer:
    """
    Maintains a rolling buffer of the last BUFFER_SIZE sensor snapshots.
    Each sensor has its own deque for efficient append/pop.
    Also stores full snapshot dicts for LSTM window extraction.
    """

    def __init__(self, buffer_size: int = BUFFER_SIZE):
        self.buffer_size = buffer_size
        self._sensor_buffers: Dict[str, deque] = {}
        self._snapshot_buffer: deque = deque(maxlen=buffer_size)
        self._count = 0

    @property
    def is_cold_start(self) -> bool:
        """True if buffer hasn't filled yet (< buffer_size samples seen)."""
        return self._count < self.buffer_size

    @property
    def fill_level(self) -> int:
        """Number of samples currently in buffer."""
        return min(self._count, self.buffer_size)

    def push(self, snapshot: Dict[str, Any]) -> None:
        """
        Push a single 10-second snapshot into the buffer.
        Only numeric sensor values are buffered individually.
        The full snapshot dict is also stored for LSTM window extraction.
        """
        for key in SENSOR_COLUMNS:
            if key not in self._sensor_buffers:
                self._sensor_buffers[key] = deque(maxlen=self.buffer_size)
            try:
                self._sensor_buffers[key].append(float(snapshot.get(key, 0.0)))
            except (ValueError, TypeError):
                self._sensor_buffers[key].append(0.0)

        self._snapshot_buffer.append(snapshot)
        self._count += 1

    def get_sensor(self, key: str) -> List[float]:
        """Get all buffered values for a single sensor."""
        return list(self._sensor_buffers.get(key, []))

    def get_last_n(self, key: str, n: int = 1) -> List[float]:
        """Get the last N values for a sensor."""
        buf = self.get_sensor(key)
        return buf[-n:] if len(buf) >= n else buf

    def get_latest(self, key: str) -> Optional[float]:
        """Get the most recent value for a sensor."""
        buf = self._sensor_buffers.get(key)
        if buf and len(buf) > 0:
            return buf[-1]
        return None

    def slope(self, key: str, n: int = 10) -> float:
        """
        Compute linear slope over the last N samples for a sensor.
        Used for trend detection (e.g., battery discharge rate, thermal drift).
        """
        vals = self.get_last_n(key, n)
        if len(vals) < 2:
            return 0.0
        try:
            x = list(range(len(vals)))
            return float(np.polyfit(x, vals, 1)[0])
        except Exception:
            return 0.0

    def get_window(self, window_size: int) -> Optional[np.ndarray]:
        """
        Extract the last `window_size` snapshots as a 2D numpy array
        of shape (window_size, num_sensors) for LSTM input.
        Returns None if not enough data.
        """
        if len(self._snapshot_buffer) < window_size:
            return None

        recent = list(self._snapshot_buffer)[-window_size:]
        rows = []
        for snap in recent:
            row = []
            for col in SENSOR_COLUMNS:
                try:
                    row.append(float(snap.get(col, 0.0)))
                except (ValueError, TypeError):
                    row.append(0.0)
            rows.append(row)

        return np.array(rows, dtype=np.float32)

    def get_current_snapshot(self) -> Optional[Dict[str, Any]]:
        """Get the most recently pushed snapshot dict."""
        if self._snapshot_buffer:
            return self._snapshot_buffer[-1]
        return None

    def get_all_current_sensors(self) -> Dict[str, float]:
        """Get the latest value for every buffered sensor."""
        result = {}
        for key in SENSOR_COLUMNS:
            val = self.get_latest(key)
            if val is not None:
                result[key] = val
        return result

    def seed(self, snapshots: List[Dict[str, Any]]) -> None:
        """Pre-seed the buffer with historical data (e.g., for warm start)."""
        for snap in snapshots[-self.buffer_size:]:
            self.push(snap)
