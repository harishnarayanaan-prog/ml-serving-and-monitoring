"""Tests for synthetic data generator and drift injection."""

from __future__ import annotations

import numpy as np
import pytest

from modelserve.data import (
    ALL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    DriftSpec,
    compute_dataset_hash,
    generate_dataset,
)


def test_generate_dataset_deterministic_by_seed() -> None:
    df1 = generate_dataset(200, seed=123)
    df2 = generate_dataset(200, seed=123)
    df3 = generate_dataset(200, seed=124)
    assert compute_dataset_hash(df1) == compute_dataset_hash(df2)
    assert compute_dataset_hash(df1) != compute_dataset_hash(df3)
    assert list(df1.columns) == [*ALL_FEATURES, TARGET_COLUMN]


@pytest.mark.parametrize(
    "drift_type",
    [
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
    ],
    ids=lambda d: f"drift-{d}",
)
def test_all_drift_types_generate_expected_shape(drift_type: str) -> None:
    df = generate_dataset(
        200,
        seed=42,
        drift=DriftSpec(drift_type=drift_type, magnitude=2.0, start_idx=100),  # type: ignore[arg-type]
    )
    assert len(df) == 200
    assert set(df[TARGET_COLUMN].unique()).issubset({0, 1})


def test_unit_change_shifts_temperature_to_fahrenheit() -> None:
    df = generate_dataset(
        200,
        seed=7,
        drift=DriftSpec(drift_type="unit_change", magnitude=1.0, start_idx=100),
    )
    pre_mean = float(df.loc[:99, "temperature_c"].mean())
    post_mean = float(df.loc[100:, "temperature_c"].mean())
    assert 50.0 < pre_mean < 80.0
    assert post_mean > 130.0


def test_missing_spike_injects_nans_after_start() -> None:
    df = generate_dataset(
        300,
        seed=9,
        drift=DriftSpec(drift_type="missing_spike", magnitude=2.0, start_idx=150),
    )
    assert df.loc[:149, list(NUMERIC_FEATURES)].isna().sum().sum() == 0
    assert df.loc[150:, "temperature_c"].isna().sum() > 10


def test_concept_drift_keeps_features_similar_but_flips_relationship() -> None:
    base = generate_dataset(400, seed=11, drift=DriftSpec(drift_type="no_drift"))
    drifted = generate_dataset(
        400, seed=11, drift=DriftSpec(drift_type="concept_drift", magnitude=1.0, start_idx=0)
    )
    assert abs(float(base["temperature_c"].mean()) - float(drifted["temperature_c"].mean())) < 1e-9
    corr_base = float(np.corrcoef(base["temperature_c"], base[TARGET_COLUMN])[0, 1])
    corr_drift = float(np.corrcoef(drifted["temperature_c"], drifted[TARGET_COLUMN])[0, 1])
    assert corr_base > 0.1
    assert corr_drift < -0.1
