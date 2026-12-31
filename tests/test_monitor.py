"""Tests for drift statistics, multiple testing control, and alert state machine."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

from modelserve.data import DriftSpec, dataframe_to_records, generate_dataset
from modelserve.monitor import (
    DriftAndPerformanceMonitor,
    benjamini_hochberg,
    bonferroni,
    compute_chi_square_categorical,
    compute_ks_2samp,
    compute_psi,
)
from modelserve.train import TrainConfig, train_model


def test_psi_identical_samples_is_zero() -> None:
    arr = np.linspace(0.0, 10.0, 100)
    assert compute_psi(arr, arr) < 1e-9


def test_psi_hand_computed_case() -> None:
    # 2 bins: [0, 5), [5, 10]
    # Expected: 50% in each bin; Actual: 80% in bin 1, 20% in bin 2
    expected = np.array([1.0] * 5 + [8.0] * 5)
    actual = np.array([1.0] * 8 + [8.0] * 2)
    edges = [0.0, 5.0, 10.0]
    psi = compute_psi(expected, actual, bin_edges=edges, eps=1e-9)
    expected_psi = (0.8 - 0.5) * np.log(0.8 / 0.5) + (0.2 - 0.5) * np.log(0.2 / 0.5)
    assert abs(psi - expected_psi) < 1e-4


@given(
    xs=st.lists(
        st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
        min_size=20,
        max_size=60,
    ),
    ys=st.lists(
        st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
        min_size=20,
        max_size=60,
    ),
)
@settings(max_examples=40)
def test_psi_non_negative_property(xs: list[float], ys: list[float]) -> None:
    psi = compute_psi(np.array(xs), np.array(ys))
    assert psi >= 0.0


def test_ks_and_chi_square_match_scipy() -> None:
    rng = np.random.default_rng(42)
    a = rng.normal(0, 1, 100)
    b = rng.normal(1.2, 1, 100)
    ks_stat, ks_p = compute_ks_2samp(a, b)
    ref = stats.ks_2samp(a, b)
    assert abs(ks_stat - float(ref.statistic)) < 1e-12
    assert abs(ks_p - float(ref.pvalue)) < 1e-12

    chi_stat, chi_p = compute_chi_square_categorical(
        {"pump": 50, "compressor": 30, "turbine": 20},
        ["pump"] * 10 + ["compressor"] * 30 + ["turbine"] * 60,
    )
    assert chi_stat > 50.0
    assert chi_p < 1e-10


def test_bh_and_bonferroni_known_example() -> None:
    # Classic BH example: m=4, alpha=0.05 -> thresholds [0.0125, 0.025, 0.0375, 0.05]
    pvals = [0.001, 0.024, 0.04, 0.2]
    assert benjamini_hochberg(pvals, alpha=0.05) == [True, True, False, False]
    assert bonferroni(pvals, alpha=0.05) == [True, False, False, False]


def test_monitor_hysteresis_cooldown_and_delayed_labels(tmp_path) -> None:
    t = train_model(tmp_path / "m", TrainConfig(n_samples=600, seed=42))
    ref_stats = t["metadata"]["reference_stats"]

    now = [0.0]
    mon = DriftAndPerformanceMonitor(
        reference_stats=ref_stats,
        window_size=80,
        psi_threshold=0.25,
        hysteresis_trigger=2,
        hysteresis_clear=2,
        cooldown_seconds=60.0,
        clock=lambda: now[0],
    )

    # First drifted window -> consecutive_breaches=1, alert NOT yet active (hysteresis=2)
    drifted = generate_dataset(
        80, seed=5, drift=DriftSpec(drift_type="covariate_mean", magnitude=3.0, start_idx=0)
    )
    for i, rec in enumerate(dataframe_to_records(drifted)):
        mon.record_prediction(f"p-{i}", rec, 1, 0.8)
    rep1 = mon.compute_drift_report()
    assert rep1["drift_detected"] is True
    assert rep1["alert_active"] is False

    # Second drifted window at t=100 -> alert fires
    now[0] = 100.0
    rep2 = mon.compute_drift_report()
    assert rep2["alert_active"] is True

    # Two clean windows -> alert clears
    clean = generate_dataset(80, seed=6, drift=DriftSpec(drift_type="no_drift"))
    for i, rec in enumerate(dataframe_to_records(clean)):
        mon.record_prediction(f"c-{i}", rec, 0, 0.2)
    now[0] = 110.0
    assert mon.compute_drift_report()["alert_active"] is True
    now[0] = 120.0
    assert mon.compute_drift_report()["alert_active"] is False

    # Delayed label join
    assert mon.record_feedback("c-0", 0) is True
    assert mon.record_feedback("c-1", 1) is True
    assert mon.record_feedback("unknown-id", 1) is False
    perf = mon.compute_performance_report()
    assert perf["labeled_count"] == 2
    assert perf["accuracy"] == 0.5
