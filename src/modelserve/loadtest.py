"""Async httpx load generator for throughput and latency percentiles."""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass(frozen=True)
class LoadTestResult:
    """Summary of an async load test run (single machine, indicative only)."""

    total_requests: int
    concurrency: int
    success_count: int
    error_count: int
    duration_seconds: float
    throughput_rps: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    setup_note: str


SAMPLE_PAYLOAD: dict[str, Any] = {
    "temperature_c": 68.5,
    "vibration_rms": 2.4,
    "pressure_kpa": 325.0,
    "rpm": 1820.0,
    "power_kw": 49.1,
    "age_hours": 4200.0,
    "machine_type": "pump",
    "operating_mode": "normal",
}


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(q * len(sorted_vals))) - 1))
    return sorted_vals[idx]


async def run_load_test(
    base_url: str = "http://testserver",
    app: Any | None = None,
    n_requests: int = 200,
    concurrency: int = 10,
) -> LoadTestResult:
    """Run an async httpx load test against a live URL or in-process ASGI app."""
    transport = httpx.ASGITransport(app=app) if app is not None else None
    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    errors = 0

    async with httpx.AsyncClient(base_url=base_url, transport=transport, timeout=10.0) as client:

        async def _one(i: int) -> None:
            nonlocal errors
            payload = {**SAMPLE_PAYLOAD, "request_id": f"load-{i}"}
            async with sem:
                t0 = time.perf_counter()
                try:
                    resp = await client.post("/api/predict", json=payload)
                    if resp.status_code != 200:
                        errors += 1
                except Exception:
                    errors += 1
                finally:
                    latencies.append((time.perf_counter() - t0) * 1000.0)

        t_start = time.perf_counter()
        await asyncio.gather(*(_one(i) for i in range(n_requests)))
        duration = max(time.perf_counter() - t_start, 1e-9)

    latencies.sort()
    success_count = n_requests - errors
    mode = "in-process ASGI" if app is not None else base_url
    return LoadTestResult(
        total_requests=n_requests,
        concurrency=concurrency,
        success_count=success_count,
        error_count=errors,
        duration_seconds=duration,
        throughput_rps=n_requests / duration,
        p50_ms=_percentile(latencies, 0.50),
        p95_ms=_percentile(latencies, 0.95),
        p99_ms=_percentile(latencies, 0.99),
        setup_note=f"single machine, localhost ({mode}), small scikit-learn model, indicative only",
    )
