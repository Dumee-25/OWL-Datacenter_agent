"""
Async Event Store — aiosqlite-backed storage for anomaly events.
Provides async query API for the chatbot and alert history endpoints.

Replaces the synchronous sqlite3 EventStore with fully async I/O
using aiosqlite, compatible with the single-event-loop architecture.
"""

import aiosqlite
import json
import uuid
from typing import Dict, Any, List, Optional
from pathlib import Path

from config.settings import DB_PATH
from config.logging_config import get_logger

logger = get_logger("event_store")


class AsyncEventStore:
    """
    aiosqlite database for persisting anomaly events.
    All methods are async — no blocking I/O on the event loop.

    Usage:
        store = AsyncEventStore()
        await store.initialize()   # Must be called before use
        ...
        await store.close()
    """

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or DB_PATH
        self._conn: Optional[aiosqlite.Connection] = None

    async def initialize(self) -> None:
        """Open the database connection and create tables."""
        self._conn = await aiosqlite.connect(str(self.db_path))
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA journal_mode=WAL")

        await self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS events (
                id TEXT PRIMARY KEY,
                event_type TEXT NOT NULL,
                anomaly_id TEXT NOT NULL,
                anomaly_name TEXT NOT NULL,
                subsystem TEXT NOT NULL,
                severity INTEGER NOT NULL DEFAULT 1,
                confidence REAL NOT NULL DEFAULT 0.0,
                contributing_sensors TEXT,
                timestamp_utc TEXT NOT NULL,
                duration_seconds REAL,
                tick_count INTEGER,
                peak_severity INTEGER,
                peak_confidence REAL,
                explanation TEXT,
                acknowledged INTEGER DEFAULT 0,
                ack_notes TEXT DEFAULT '',
                ack_timestamp TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE INDEX IF NOT EXISTS idx_events_anomaly_id ON events(anomaly_id);
            CREATE INDEX IF NOT EXISTS idx_events_subsystem ON events(subsystem);
            CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp_utc);
            CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);

            CREATE TABLE IF NOT EXISTS sensor_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                data TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE INDEX IF NOT EXISTS idx_snapshots_timestamp ON sensor_snapshots(timestamp_utc);

            CREATE TABLE IF NOT EXISTS chat_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                message_text TEXT NOT NULL,
                response_text TEXT NOT NULL,
                sources TEXT,
                rating INTEGER NOT NULL,  -- 1 = positive, -1 = negative
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
        """)
        await self._conn.commit()

        # Dynamic column migrations for existing databases
        import sqlite3
        for col, col_type in [("acknowledged", "INTEGER DEFAULT 0"), 
                              ("ack_notes", "TEXT DEFAULT ''"), 
                              ("ack_timestamp", "TEXT")]:
            try:
                await self._conn.execute(f"ALTER TABLE events ADD COLUMN {col} {col_type}")
                await self._conn.commit()
                logger.info(f"Added column {col} to events table")
            except sqlite3.OperationalError:
                # Column already exists
                pass
            except Exception as e:
                logger.warning(f"Error checking/adding column {col}: {e}")

        logger.info(f"Database initialized at {self.db_path}")

    async def store_event(self, event: Dict[str, Any]) -> str:
        """Store an alert event. Returns the event UUID."""
        event_id = str(uuid.uuid4())

        await self._conn.execute("""
            INSERT INTO events (id, event_type, anomaly_id, anomaly_name, subsystem,
                              severity, confidence, contributing_sensors, timestamp_utc,
                              duration_seconds, tick_count, peak_severity, peak_confidence,
                              explanation, acknowledged, ack_notes, ack_timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, '', NULL)
        """, (
            event_id,
            event.get("event_type", "unknown"),
            event.get("anomaly_id", "UNKNOWN"),
            event.get("anomaly_name", "Unknown"),
            event.get("subsystem", "—"),
            event.get("severity", event.get("peak_severity", 1)),
            event.get("confidence", event.get("peak_confidence", 0.0)),
            json.dumps(event.get("contributing_sensors", [])),
            event.get("timestamp_utc", ""),
            event.get("duration_seconds"),
            event.get("tick_count"),
            event.get("peak_severity"),
            event.get("peak_confidence"),
            event.get("explanation", ""),
        ))
        await self._conn.commit()
        return event_id

    async def update_explanation(self, anomaly_id: str, explanation: str) -> None:
        """Update the Gemini explanation for the most recent onset event of this anomaly."""
        await self._conn.execute("""
            UPDATE events SET explanation = ?
            WHERE id = (
                SELECT id FROM events
                WHERE anomaly_id = ? AND event_type = 'onset'
                ORDER BY created_at DESC LIMIT 1
            )
        """, (explanation, anomaly_id))
        await self._conn.commit()

    async def store_snapshot(self, timestamp_utc: str, sensor_data: Dict[str, Any]) -> None:
        """Store a sensor snapshot (sampled, not every tick)."""
        await self._conn.execute("""
            INSERT INTO sensor_snapshots (timestamp_utc, data)
            VALUES (?, ?)
        """, (timestamp_utc, json.dumps(sensor_data, default=str)))
        await self._conn.commit()

    # ── Query Methods (for chatbot + API) ──

    async def get_recent_events(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Get the most recent events."""
        async with self._conn.execute("""
            SELECT * FROM events ORDER BY created_at DESC LIMIT ?
        """, (limit,)) as cursor:
            rows = await cursor.fetchall()
            return [dict(r) for r in rows]

    async def get_event_by_id(self, event_id: str) -> Optional[Dict[str, Any]]:
        """Get a specific event by UUID."""
        async with self._conn.execute(
            "SELECT * FROM events WHERE id = ?", (event_id,)
        ) as cursor:
            row = await cursor.fetchone()
            return dict(row) if row else None

    async def get_events_by_subsystem(
        self, subsystem: str, limit: int = 50
    ) -> List[Dict[str, Any]]:
        """Get events filtered by subsystem."""
        async with self._conn.execute("""
            SELECT * FROM events WHERE subsystem = ?
            ORDER BY created_at DESC LIMIT ?
        """, (subsystem, limit)) as cursor:
            rows = await cursor.fetchall()
            return [dict(r) for r in rows]

    async def get_events_by_time_range(
        self, start: str, end: str, subsystem: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Get events within a time range, optionally filtered by subsystem."""
        if subsystem:
            async with self._conn.execute("""
                SELECT * FROM events
                WHERE timestamp_utc >= ? AND timestamp_utc <= ? AND subsystem = ?
                ORDER BY timestamp_utc ASC
            """, (start, end, subsystem)) as cursor:
                rows = await cursor.fetchall()
        else:
            async with self._conn.execute("""
                SELECT * FROM events
                WHERE timestamp_utc >= ? AND timestamp_utc <= ?
                ORDER BY timestamp_utc ASC
            """, (start, end)) as cursor:
                rows = await cursor.fetchall()
        return [dict(r) for r in rows]

    async def get_anomaly_stats(self) -> Dict[str, Any]:
        """Get aggregated anomaly statistics."""
        async with self._conn.execute(
            "SELECT COUNT(*) FROM events WHERE event_type = 'onset'"
        ) as cursor:
            total = (await cursor.fetchone())[0]

        async with self._conn.execute("""
            SELECT subsystem, COUNT(*) as count FROM events
            WHERE event_type = 'onset' GROUP BY subsystem
        """) as cursor:
            by_subsystem = await cursor.fetchall()

        async with self._conn.execute("""
            SELECT anomaly_id, anomaly_name, COUNT(*) as count FROM events
            WHERE event_type = 'onset' GROUP BY anomaly_id
            ORDER BY count DESC
        """) as cursor:
            by_type = await cursor.fetchall()

        async with self._conn.execute("""
            SELECT severity, COUNT(*) as count FROM events
            WHERE event_type = 'onset' GROUP BY severity
        """) as cursor:
            by_severity = await cursor.fetchall()

        return {
            "total_events": total,
            "by_subsystem": {r["subsystem"]: r["count"] for r in by_subsystem},
            "by_type": [
                {"anomaly_id": r["anomaly_id"], "name": r["anomaly_name"], "count": r["count"]}
                for r in by_type
            ],
            "by_severity": {r["severity"]: r["count"] for r in by_severity},
        }

    async def get_sensor_history(
        self, start: str, end: str, limit: int = 500
    ) -> List[Dict[str, Any]]:
        """Get stored sensor snapshots in a time range."""
        if not self._conn:
            return []
        async with self._conn.execute("""
            SELECT timestamp_utc, data FROM sensor_snapshots
            WHERE timestamp_utc >= ? AND timestamp_utc <= ?
            ORDER BY timestamp_utc ASC LIMIT ?
        """, (start, end, limit)) as cursor:
            rows = await cursor.fetchall()
            return [
                {"timestamp_utc": r["timestamp_utc"], **json.loads(r["data"])}
                for r in rows
            ]

    async def get_recent_sensor_snapshots(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get the most recent sensor snapshots."""
        if not self._conn:
            return []
        async with self._conn.execute("""
            SELECT timestamp_utc, data FROM sensor_snapshots
            ORDER BY timestamp_utc DESC LIMIT ?
        """, (limit,)) as cursor:
            rows = await cursor.fetchall()
            return [
                {"timestamp_utc": r["timestamp_utc"], **json.loads(r["data"])}
                for r in reversed(rows)
            ]

    async def acknowledge_event(self, event_id: str, notes: str = "") -> bool:
        """Acknowledge an anomaly event by ID."""
        from datetime import datetime, timezone
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        try:
            # Check if event exists
            async with self._conn.execute("SELECT id FROM events WHERE id = ?", (event_id,)) as cursor:
                row = await cursor.fetchone()
                if not row:
                    logger.warning(f"Event {event_id} not found to acknowledge")
                    return False

            await self._conn.execute("""
                UPDATE events 
                SET acknowledged = 1, ack_notes = ?, ack_timestamp = ?
                WHERE id = ?
            """, (notes, ts, event_id))
            await self._conn.commit()
            logger.info(f"Acknowledged event {event_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to acknowledge event {event_id}: {e}")
            return False

    async def get_unacknowledged_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Get recent unacknowledged events."""
        async with self._conn.execute("""
            SELECT * FROM events 
            WHERE acknowledged = 0 AND event_type = 'onset'
            ORDER BY created_at DESC LIMIT ?
        """, (limit,)) as cursor:
            rows = await cursor.fetchall()
            return [dict(r) for r in rows]

    async def store_feedback(
        self, message: str, response: str, sources: List[str], rating: int
    ) -> None:
        """Store operator feedback for a chatbot response."""
        try:
            await self._conn.execute("""
                INSERT INTO chat_feedback (message_text, response_text, sources, rating)
                VALUES (?, ?, ?, ?)
            """, (message, response, json.dumps(sources), rating))
            await self._conn.commit()
            logger.info("Stored chat feedback successfully")
        except Exception as e:
            logger.error(f"Failed to store chat feedback: {e}")

    async def get_feedback_weights(self, query: str) -> Dict[str, float]:
        """
        Analyze past feedback to compute RAG collection weights based on query keywords.
        Returns a dict of collection weights to adjust scores.
        """
        if not self._conn:
            return {}
        
        # Simple keyword extraction (words > 3 chars)
        words = [w.lower().strip() for w in query.split() if len(w) > 3]
        if not words:
            return {}

        weights = {}
        try:
            # Query all past feedback
            async with self._conn.execute(
                "SELECT message_text, sources, rating FROM chat_feedback"
            ) as cursor:
                rows = await cursor.fetchall()
                for row in rows:
                    msg = row["message_text"].lower()
                    # Check if any keyword matches the past message
                    if any(w in msg for w in words):
                        try:
                            srcs = json.loads(row["sources"])
                            rating = row["rating"]
                            for s in srcs:
                                weights[s] = weights.get(s, 0.0) + rating
                        except Exception:
                            pass
            return weights
        except Exception as e:
            logger.error(f"Failed to get feedback weights: {e}")
            return {}

    async def close(self) -> None:
        """Close the database connection."""
        if self._conn:
            await self._conn.close()
            self._conn = None
