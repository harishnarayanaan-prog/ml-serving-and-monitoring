"""Separate synthetic stream generator for locked TEST evaluation.

Uses independent seeds and includes drift parametrisations not present in DEV
(e.g. bimodal_shift and seasonal_wave).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from modelserve.data import (
    FEATURE_STDS,
    TARGET_COLUMN,
    DriftSpec,
    _compute_failure_probs,
    _generate_base_features,
    generate_dataset,
)


@dataclass(frozen=True)
class TestStreamSpec:
    """Specification for a locked TEST stream."""

    stream_id: str
    seed: int
    drift_type: str
    magnitude: float
    n_samples: int = 300
    start_idx: int = 100


def generate_test_stream(spec: TestStreamSpec) -> pd.DataFrame:
    """Generate a single locked TEST stream."""
    if spec.drift_type == "bimodal_shift":
        rng = np.random.default_rng(spec.seed)
        df = _generate_base_features(spec.n_samples, rng)
        start = int(np.clip(spec.start_idx, 0, spec.n_samples))
        mask = np.zeros(spec.n_samples, dtype=bool)
        mask[start:] = True
        signs = rng.choice([-1.0, 1.0], size=spec.n_samples)
        for feat in ("temperature_c", "vibration_rms"):
            df.loc[mask, feat] = (
                df.loc[mask, feat] + signs[mask] * spec.magnitude * FEATURE_STDS[feat]
            )
        probs = _compute_failure_probs(df)
        df[TARGET_COLUMN] = rng.binomial(1, probs)
        return df

    if spec.drift_type == "seasonal_wave":
        rng = np.random.default_rng(spec.seed)
        df = _generate_base_features(spec.n_samples, rng)
        start = int(np.clip(spec.start_idx, 0, spec.n_samples))
        t = np.arange(spec.n_samples, dtype=float)
        wave = np.zeros(spec.n_samples, dtype=float)
        wave[start:] = np.sin(2.0 * np.pi * (t[start:] - start) / 40.0)
        for feat in ("pressure_kpa", "rpm"):
            df[feat] = df[feat] + wave * spec.magnitude * FEATURE_STDS[feat]
        probs = _compute_failure_probs(df)
        df[TARGET_COLUMN] = rng.binomial(1, probs)
        return df

    return generate_dataset(
        n_samples=spec.n_samples,
        seed=spec.seed,
        drift=DriftSpec(
            drift_type=spec.drift_type,  # type: ignore[arg-type]
            magnitude=spec.magnitude,
            start_idx=spec.start_idx,
            affected_features=("temperature_c", "vibration_rms", "pressure_kpa", "rpm"),
        ),
    )
