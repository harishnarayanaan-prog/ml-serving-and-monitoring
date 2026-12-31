"""Thread-safe atomic model holder for zero-downtime hot swaps."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

from modelserve.registry import ModelRegistry


@dataclass(frozen=True)
class ModelSnapshot:
    """Immutable snapshot of the currently active model."""

    version: str
    model: Any
    metadata: dict[str, Any]
    backend: str = "sklearn"


class ModelHolder:
    """Manages atomic hot-swapping of the active production model."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._snapshot: ModelSnapshot | None = None

    def is_ready(self) -> bool:
        """Return True if a model snapshot is currently loaded."""
        with self._lock:
            return self._snapshot is not None

    def get_snapshot(self) -> ModelSnapshot | None:
        """Return the current immutable model snapshot."""
        with self._lock:
            return self._snapshot

    def set_snapshot(self, snapshot: ModelSnapshot) -> None:
        """Atomically replace the active snapshot."""
        with self._lock:
            self._snapshot = snapshot

    def load_from_registry(
        self, registry: ModelRegistry, version: str | None = None
    ) -> ModelSnapshot:
        """Load and verify a model from the registry; on failure keep old model."""
        # Perform I/O and hash verification outside the swap lock, then swap atomically.
        # If verification or deserialization fails, self._snapshot is untouched.
        ver, model, metadata = registry.load_model(version)
        snap = ModelSnapshot(version=ver, model=model, metadata=metadata, backend="sklearn")
        with self._lock:
            self._snapshot = snap
        return snap
