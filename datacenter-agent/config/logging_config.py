"""
Centralized logging configuration for the OWL datacenter agent.

Provides structured JSON logging with named loggers per module.
Call setup_logging() once from main.py at startup.

Log Levels:
    DEBUG   — tick-by-tick sensor data, RAG chunk details
    INFO    — lifecycle events, startup, shutdown, alert state changes
    WARNING — degraded states, fallback behaviors
    ERROR   — unrecoverable failures, API errors
"""

import logging
import json
import sys
from datetime import datetime, timezone


class JSONFormatter(logging.Formatter):
    """
    Formats log records as single-line JSON objects.
    
    Output format:
        {"ts": "...", "level": "INFO", "logger": "owl.agent", "msg": "...", "extra": {...}}
    """

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }

        # Include exception info if present
        if record.exc_info and record.exc_info[0] is not None:
            log_entry["exception"] = self.formatException(record.exc_info)

        # Include any extra fields passed via `extra={}` kwarg
        for key in ("component", "tick", "anomaly_id", "subsystem", "event_id"):
            val = getattr(record, key, None)
            if val is not None:
                log_entry[key] = val

        return json.dumps(log_entry, default=str)


class PrettyFormatter(logging.Formatter):
    """
    Human-readable colored formatter for development/console use.
    
    Output format:
        [HH:MM:SS] LEVEL    logger        — message
    """

    COLORS = {
        "DEBUG": "\033[90m",      # gray
        "INFO": "\033[36m",       # cyan
        "WARNING": "\033[33m",    # yellow
        "ERROR": "\033[31m",      # red
        "CRITICAL": "\033[41m",   # red background
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelname, "")
        timestamp = datetime.now().strftime("%H:%M:%S")
        level = f"{record.levelname:<8}"
        logger_name = record.name.replace("owl.", "")
        msg = record.getMessage()

        formatted = f"{color}[{timestamp}] {level} {logger_name:<14}{self.RESET} — {msg}"

        if record.exc_info and record.exc_info[0] is not None:
            formatted += f"\n{self.formatException(record.exc_info)}"

        return formatted


def setup_logging(level: str = "INFO", json_format: bool = False) -> None:
    """
    Configure logging for the entire application.

    Args:
        level: Log level string ("DEBUG", "INFO", "WARNING", "ERROR").
        json_format: If True, use JSON formatter. If False, use pretty console formatter.
    """
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Remove any existing handlers
    root_logger.handlers.clear()

    # Console handler
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(getattr(logging, level.upper(), logging.INFO))

    if json_format:
        handler.setFormatter(JSONFormatter())
    else:
        handler.setFormatter(PrettyFormatter())

    root_logger.addHandler(handler)

    # Suppress noisy third-party loggers
    logging.getLogger("uvicorn").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.error").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("aiosqlite").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """
    Get a named logger under the 'owl' namespace.

    Usage:
        from config.logging_config import get_logger
        logger = get_logger("agent")       # → owl.agent
        logger = get_logger("rag")         # → owl.rag
        logger = get_logger("api.chat")    # → owl.api.chat
    """
    return logging.getLogger(f"owl.{name}")
