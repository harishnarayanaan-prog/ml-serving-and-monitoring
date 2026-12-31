"""Structured request logging with deterministic sampling and secret/PII redaction."""

from __future__ import annotations

import json
import re
from collections import deque
from typing import Any

SENSITIVE_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "auth",
        "token",
        "secret",
        "password",
        "passwd",
        "device_id",
        "operator_id",
        "user_id",
        "email",
        "ssn",
    }
)

# Matches common key-shaped tokens (e.g. sk-..., ghp_..., Bearer ...)
KEY_SHAPED_RE = re.compile(
    r"(?:Bearer\s+[A-Za-z0-9\-._~+/]+=*|(?:sk|pk|ghp|gho|AKIA)[A-Za-z0-9_\-]{8,})"
)


def redact_value(key: str, value: Any) -> Any:
    """Redact sensitive keys or key-shaped string values."""
    if key.lower() in SENSITIVE_KEYS:
        return "[REDACTED]"
    if isinstance(value, dict):
        return redact_dict(value)
    if isinstance(value, list):
        return [redact_value(key, item) for item in value]
    if isinstance(value, str):
        return KEY_SHAPED_RE.sub("[REDACTED]", value)
    return value


def redact_dict(payload: dict[str, Any]) -> dict[str, Any]:
    """Recursively redact sensitive fields from a dictionary."""
    return {k: redact_value(k, v) for k, v in payload.items()}


class StructuredRequestLogger:
    """In-memory ring-buffered structured JSON logger with sampling and redaction."""

    def __init__(self, sample_rate: float = 1.0, max_records: int = 1000) -> None:
        if not 0.0 <= sample_rate <= 1.0:
            raise ValueError("sample_rate must be in [0.0, 1.0]")
        self.sample_rate = sample_rate
        self.records: deque[str] = deque(maxlen=max_records)
        self._counter = 0

    def log(self, event: dict[str, Any]) -> str | None:
        """Log a structured event if selected by deterministic sampling."""
        self._counter += 1
        if self.sample_rate == 0.0:
            return None
        if self.sample_rate < 1.0:
            # Deterministic stride sampling
            threshold = int(round(self.sample_rate * 1000))
            if (self._counter % 1000) >= threshold:
                return None

        sanitized = redact_dict(event)
        line = json.dumps(sanitized, sort_keys=True, default=str)
        self.records.append(line)
        return line
