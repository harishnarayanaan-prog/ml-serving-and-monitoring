"""Shadow and canary rollout controller with deterministic routing and auto-rollback."""

from __future__ import annotations

import hashlib
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from modelserve.hot_swap import ModelSnapshot


@dataclass
class RolloutConfig:
    """Configuration for shadow or canary rollout."""

    mode: str = "none"  # "none" | "shadow" | "canary"
    canary_fraction: float = 0.0
    seed: int = 42
    max_error_rate: float = 0.05
    max_p95_latency_ms: float = 50.0
    min_samples: int = 20


@dataclass
class RolloutStats:
    """Observed metrics for candidate model during shadow or canary rollout."""

    total_requests: int = 0
    candidate_requests: int = 0
    candidate_errors: int = 0
    shadow_agreements: int = 0
    shadow_comparisons: int = 0
    candidate_latencies_ms: list[float] = field(default_factory=list)
    auto_rolled_back: bool = False
    rollback_reason: str = ""


class RolloutManager:
    """Coordinates shadow scoring and deterministic canary routing."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.candidate: ModelSnapshot | None = None
        self.config = RolloutConfig()
        self.stats = RolloutStats()

    def configure_shadow(self, candidate: ModelSnapshot) -> None:
        """Enable shadow mode with a candidate model."""
        with self._lock:
            self.candidate = candidate
            self.config = RolloutConfig(mode="shadow")
            self.stats = RolloutStats()

    def configure_canary(
        self,
        candidate: ModelSnapshot,
        fraction: float,
        seed: int = 42,
        max_error_rate: float = 0.05,
        max_p95_latency_ms: float = 50.0,
        min_samples: int = 20,
    ) -> None:
        """Enable deterministic canary mode with automatic rollback thresholds."""
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("canary fraction must be in [0.0, 1.0]")
        with self._lock:
            self.candidate = candidate
            self.config = RolloutConfig(
                mode="canary",
                canary_fraction=fraction,
                seed=seed,
                max_error_rate=max_error_rate,
                max_p95_latency_ms=max_p95_latency_ms,
                min_samples=min_samples,
            )
            self.stats = RolloutStats()

    def disable(self, reason: str = "") -> None:
        """Disable shadow/canary rollout."""
        with self._lock:
            self.candidate = None
            self.config = RolloutConfig(mode="none")
            if reason:
                self.stats.auto_rolled_back = True
                self.stats.rollback_reason = reason

    def should_route_canary(self, request_key: str) -> bool:
        """Deterministically decide if a request goes to the canary candidate."""
        with self._lock:
            if self.config.mode != "canary" or self.candidate is None:
                return False
            digest = hashlib.sha256(f"{self.config.seed}:{request_key}".encode()).digest()
            bucket = int.from_bytes(digest[:8], "big") / float(2**64)
            return bucket < self.config.canary_fraction

    def record_shadow_result(
        self, prod_label: int, cand_label: int | None, latency_ms: float, error: bool = False
    ) -> None:
        """Record shadow comparison without affecting the production response."""
        with self._lock:
            self.stats.total_requests += 1
            self.stats.candidate_requests += 1
            if error:
                self.stats.candidate_errors += 1
            elif cand_label is not None:
                self.stats.shadow_comparisons += 1
                if prod_label == cand_label:
                    self.stats.shadow_agreements += 1
            self.stats.candidate_latencies_ms.append(latency_ms)

    def record_canary_outcome(self, latency_ms: float, error: bool) -> bool:
        """Record canary outcome; return True if automatic rollback triggered."""
        with self._lock:
            self.stats.total_requests += 1
            self.stats.candidate_requests += 1
            if error:
                self.stats.candidate_errors += 1
            self.stats.candidate_latencies_ms.append(latency_ms)

            n = self.stats.candidate_requests
            if n < self.config.min_samples or self.config.mode != "canary":
                return False

            err_rate = self.stats.candidate_errors / n
            if err_rate > self.config.max_error_rate:
                self.disable(
                    reason=f"canary error_rate {err_rate:.3f} > {self.config.max_error_rate:.3f}"
                )
                return True

            sorted_lat = sorted(self.stats.candidate_latencies_ms)
            idx = min(len(sorted_lat) - 1, int(math.ceil(0.95 * len(sorted_lat))) - 1)
            p95 = sorted_lat[idx]
            if p95 > self.config.max_p95_latency_ms:
                self.disable(
                    reason=f"canary p95_latency_ms {p95:.2f} > {self.config.max_p95_latency_ms:.2f}"
                )
                return True

            return False

    def get_status(self) -> dict[str, Any]:
        """Return current rollout status and metrics."""
        with self._lock:
            return {
                "mode": self.config.mode,
                "candidate_version": self.candidate.version if self.candidate else None,
                "canary_fraction": self.config.canary_fraction,
                "total_requests": self.stats.total_requests,
                "candidate_requests": self.stats.candidate_requests,
                "candidate_errors": self.stats.candidate_errors,
                "shadow_comparisons": self.stats.shadow_comparisons,
                "shadow_agreements": self.stats.shadow_agreements,
                "auto_rolled_back": self.stats.auto_rolled_back,
                "rollback_reason": self.stats.rollback_reason,
            }


def timed_predict(model: Any, df: Any) -> tuple[int, float, float]:
    """Run model.predict_proba on a 1-row DataFrame and return (label, prob, latency_ms)."""
    t0 = time.perf_counter()
    prob = float(model.predict_proba(df)[0, 1])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    label = 1 if prob >= 0.5 else 0
    return label, prob, elapsed_ms
