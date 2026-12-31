"""Synthetic predictive-maintenance tabular data generator with controllable drift."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

NUMERIC_FEATURES: tuple[str, ...] = (
    "temperature_c",
    "vibration_rms",
    "pressure_kpa",
    "rpm",
    "power_kw",
    "age_hours",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "machine_type",
    "operating_mode",
)

ALL_FEATURES: tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN: str = "failure_risk"

MACHINE_TYPES: tuple[str, ...] = ("pump", "compressor", "turbine")
OPERATING_MODES: tuple[str, ...] = ("idle", "normal", "peak")

DriftType = Literal[
    "no_drift",
    "covariate_mean",
    "covariate_variance",
    "gradual",
    "abrupt",
    "categorical_freq",
    "missing_spike",
    "unit_change",
    "concept_drift",
    "label_shift",
]

FEATURE_MEANS: dict[str, float] = {
    "temperature_c": 65.0,
    "vibration_rms": 2.5,
    "pressure_kpa": 320.0,
    "rpm": 1800.0,
    "power_kw": 48.4,
    "age_hours": 6050.0,
}

FEATURE_STDS: dict[str, float] = {
    "temperature_c": 8.0,
    "vibration_rms": 0.8,
    "pressure_kpa": 35.0,
    "rpm": 220.0,
    "power_kw": 5.0,
    "age_hours": 3435.0,
}


@dataclass(frozen=True)
class DriftSpec:
    """Specification for synthetic drift injection."""

    drift_type: DriftType = "no_drift"
    magnitude: float = 0.0
    start_idx: int = 0
    affected_features: tuple[str, ...] = field(
        default_factory=lambda: ("temperature_c", "vibration_rms", "pressure_kpa")
    )


def _compute_failure_probs(
    df: pd.DataFrame, concept_flipped: np.ndarray | None = None
) -> np.ndarray:
    """Compute latent failure probabilities from features."""
    temp = df["temperature_c"].fillna(65.0).to_numpy(dtype=float)
    vib = df["vibration_rms"].fillna(2.5).to_numpy(dtype=float)
    pres = df["pressure_kpa"].fillna(320.0).to_numpy(dtype=float)
    age = df["age_hours"].fillna(6050.0).to_numpy(dtype=float)

    mode_map = {"idle": -0.6, "normal": 0.0, "peak": 0.85}
    type_map = {"pump": 0.0, "compressor": 0.25, "turbine": 0.45}
    mode_eff = df["operating_mode"].map(mode_map).fillna(0.0).to_numpy(dtype=float)
    type_eff = df["machine_type"].map(type_map).fillna(0.0).to_numpy(dtype=float)

    sign = np.ones(len(df), dtype=float)
    if concept_flipped is not None:
        sign = np.where(concept_flipped, -1.0, 1.0)

    z = (
        -1.9
        + sign * 0.14 * (temp - 65.0)
        + sign * 1.15 * (vib - 2.5)
        + 0.015 * (pres - 320.0)
        + 0.00018 * (age - 6050.0)
        + mode_eff
        + type_eff
    )
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def _generate_base_features(
    n_samples: int,
    rng: np.random.Generator,
    machine_probs: tuple[float, float, float] = (0.5, 0.3, 0.2),
    mode_probs: tuple[float, float, float] = (0.2, 0.6, 0.2),
) -> pd.DataFrame:
    """Generate baseline predictive-maintenance features."""
    temp = np.clip(rng.normal(65.0, 8.0, size=n_samples), 20.0, 130.0)
    vib = np.clip(rng.normal(2.5, 0.8, size=n_samples), 0.1, 15.0)
    pres = np.clip(rng.normal(320.0, 35.0, size=n_samples), 100.0, 600.0)
    rpm = np.clip(rng.normal(1800.0, 220.0, size=n_samples), 500.0, 3600.0)
    power = np.clip(
        0.018 * rpm + 0.05 * pres + rng.normal(0.0, 2.5, size=n_samples),
        5.0,
        120.0,
    )
    age = rng.uniform(100.0, 12000.0, size=n_samples)

    machine_type = rng.choice(MACHINE_TYPES, size=n_samples, p=machine_probs)
    operating_mode = rng.choice(OPERATING_MODES, size=n_samples, p=mode_probs)

    return pd.DataFrame(
        {
            "temperature_c": temp,
            "vibration_rms": vib,
            "pressure_kpa": pres,
            "rpm": rpm,
            "power_kw": power,
            "age_hours": age,
            "machine_type": machine_type,
            "operating_mode": operating_mode,
        }
    )


def generate_dataset(
    n_samples: int,
    seed: int = 42,
    drift: DriftSpec | None = None,
) -> pd.DataFrame:
    """Generate a synthetic predictive-maintenance dataset with optional drift.

    All data is synthetic and deterministic by seed.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")

    rng = np.random.default_rng(seed)
    spec = drift or DriftSpec()

    if spec.drift_type == "label_shift":
        # Generate a large pool and resample to shift P(Y=1) while keeping P(X|Y)
        pool_n = max(n_samples * 5, 2000)
        pool_df = _generate_base_features(pool_n, rng)
        probs = _compute_failure_probs(pool_df)
        pool_y = rng.binomial(1, probs)
        pool_df[TARGET_COLUMN] = pool_y

        pre_n = min(max(spec.start_idx, 0), n_samples)
        post_n = n_samples - pre_n
        parts: list[pd.DataFrame] = []
        if pre_n > 0:
            idx_pre = rng.choice(len(pool_df), size=pre_n, replace=True)
            parts.append(pool_df.iloc[idx_pre].reset_index(drop=True))
        if post_n > 0:
            # Target positive rate shifted upward by magnitude (clamped to [0.05, 0.95])
            base_rate = float(np.mean(pool_y))
            target_rate = float(np.clip(base_rate + 0.25 * spec.magnitude, 0.05, 0.95))
            pos_idx = np.where(pool_y == 1)[0]
            neg_idx = np.where(pool_y == 0)[0]
            n_pos = int(round(post_n * target_rate))
            n_neg = post_n - n_pos
            chosen = np.concatenate(
                [
                    rng.choice(pos_idx, size=n_pos, replace=True),
                    rng.choice(neg_idx, size=n_neg, replace=True),
                ]
            )
            rng.shuffle(chosen)
            parts.append(pool_df.iloc[chosen].reset_index(drop=True))
        return pd.concat(parts, ignore_index=True)

    df = _generate_base_features(n_samples, rng)
    start = int(np.clip(spec.start_idx, 0, n_samples))
    mask = np.zeros(n_samples, dtype=bool)
    mask[start:] = True

    concept_flipped: np.ndarray | None = None

    if spec.drift_type in ("covariate_mean", "abrupt"):
        for feat in spec.affected_features:
            if feat in NUMERIC_FEATURES:
                df.loc[mask, feat] = df.loc[mask, feat] + spec.magnitude * FEATURE_STDS[feat]
    elif spec.drift_type == "covariate_variance":
        scale = max(0.1, 1.0 + spec.magnitude)
        for feat in spec.affected_features:
            if feat in NUMERIC_FEATURES:
                mu = FEATURE_MEANS[feat]
                df.loc[mask, feat] = mu + (df.loc[mask, feat] - mu) * scale
    elif spec.drift_type == "gradual":
        ramp = np.zeros(n_samples, dtype=float)
        post_len = n_samples - start
        if post_len > 1:
            ramp[start:] = np.linspace(0.0, 1.0, post_len)
        elif post_len == 1:
            ramp[start:] = 1.0
        for feat in spec.affected_features:
            if feat in NUMERIC_FEATURES:
                df[feat] = df[feat] + ramp * spec.magnitude * FEATURE_STDS[feat]
    elif spec.drift_type == "categorical_freq":
        shift = float(np.clip(0.25 * spec.magnitude, 0.0, 0.48))
        new_m_probs = np.array([0.5 - shift, 0.3, 0.2 + shift])
        new_m_probs = np.clip(new_m_probs, 0.02, 0.96)
        new_m_probs /= new_m_probs.sum()
        new_o_probs = np.array([0.2 - shift * 0.3, 0.6 - shift * 0.7, 0.2 + shift])
        new_o_probs = np.clip(new_o_probs, 0.02, 0.96)
        new_o_probs /= new_o_probs.sum()
        n_post = int(mask.sum())
        if n_post > 0:
            df.loc[mask, "machine_type"] = rng.choice(MACHINE_TYPES, size=n_post, p=new_m_probs)
            df.loc[mask, "operating_mode"] = rng.choice(OPERATING_MODES, size=n_post, p=new_o_probs)
    elif spec.drift_type == "missing_spike":
        miss_rate = float(np.clip(0.05 + 0.15 * spec.magnitude, 0.05, 0.9))
        for feat in spec.affected_features:
            if feat in NUMERIC_FEATURES:
                drop_mask = mask & (rng.random(n_samples) < miss_rate)
                df.loc[drop_mask, feat] = np.nan
    elif spec.drift_type == "unit_change":
        # Celsius to Fahrenheit unit-change bug on temperature_c
        df.loc[mask, "temperature_c"] = df.loc[mask, "temperature_c"] * 1.8 + 32.0
    elif spec.drift_type == "concept_drift":
        concept_flipped = mask
    elif spec.drift_type == "no_drift":
        pass
    else:
        raise ValueError(f"Unsupported drift_type: {spec.drift_type}")

    probs = _compute_failure_probs(df, concept_flipped=concept_flipped)
    df[TARGET_COLUMN] = rng.binomial(1, probs)
    return df


def compute_dataset_hash(df: pd.DataFrame) -> str:
    """Compute a deterministic SHA-256 hash of a DataFrame."""
    payload = df.to_json(orient="split", double_precision=10).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def dataframe_to_records(df: pd.DataFrame) -> list[dict[str, object]]:
    """Convert feature DataFrame to JSON-safe list of feature dicts."""
    feat_df = df[list(ALL_FEATURES)]
    records: list[dict[str, object]] = []
    for row in feat_df.to_dict(orient="records"):
        clean: dict[str, object] = {}
        for k, v in row.items():
            if pd.isna(v):
                clean[k] = None
            elif isinstance(v, (np.floating, float)):
                clean[k] = float(v)
            else:
                clean[k] = str(v)
        records.append(clean)
    return records


def hash_manifest(manifest: dict[str, object]) -> str:
    """Compute deterministic SHA-256 of a JSON-serializable manifest."""
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()
