"""Pre-registered drift-detection and canary/rollback evaluation harness."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd

from modelserve.data import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    DriftSpec,
    generate_dataset,
    hash_manifest,
)
from modelserve.eval_data_test import TestStreamSpec, generate_test_stream
from modelserve.hot_swap import ModelSnapshot
from modelserve.monitor import (
    benjamini_hochberg,
    compute_chi_square_categorical,
    compute_ks_2samp,
    compute_psi,
)
from modelserve.rollout import RolloutManager
from modelserve.train import TrainConfig, train_model


def wilson_interval(
    successes: int, total: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    """Compute Wilson 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def build_dev_manifest() -> list[dict[str, Any]]:
    """Build >= 200 deterministic DEV stream specs."""
    specs: list[dict[str, Any]] = []
    drift_types = [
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
    magnitudes = [0.5, 1.0, 2.0, 3.0]
    idx = 0
    for dt in drift_types:
        for mag in magnitudes:
            for _rep in range(5):
                specs.append(
                    {
                        "stream_id": f"dev-{idx:03d}",
                        "seed": 1000 + idx,
                        "drift_type": dt,
                        "magnitude": mag,
                        "n_samples": 300,
                        "start_idx": 100,
                    }
                )
                idx += 1
    # Add 40 no-drift control streams -> total 9*4*5 + 40 = 220 streams
    for rep in range(40):
        specs.append(
            {
                "stream_id": f"dev-ctrl-{rep:03d}",
                "seed": 5000 + rep,
                "drift_type": "no_drift",
                "magnitude": 0.0,
                "n_samples": 300,
                "start_idx": 100,
            }
        )
    return specs


def build_test_manifest() -> list[dict[str, Any]]:
    """Build >= 400 deterministic locked TEST stream specs from separate seed space."""
    specs: list[dict[str, Any]] = []
    drift_types = [
        "covariate_mean",
        "covariate_variance",
        "gradual",
        "abrupt",
        "categorical_freq",
        "missing_spike",
        "unit_change",
        "concept_drift",
        "label_shift",
        "bimodal_shift",
        "seasonal_wave",
    ]
    magnitudes = [0.5, 1.0, 2.0, 3.0]
    idx = 0
    for dt in drift_types:
        for mag in magnitudes:
            for _rep in range(8):
                specs.append(
                    {
                        "stream_id": f"test-{idx:03d}",
                        "seed": 100000 + idx,
                        "drift_type": dt,
                        "magnitude": mag,
                        "n_samples": 300,
                        "start_idx": 100,
                    }
                )
                idx += 1
    # Add 60 no-drift control streams -> total 11*4*8 + 60 = 412 streams
    for rep in range(60):
        specs.append(
            {
                "stream_id": f"test-ctrl-{rep:03d}",
                "seed": 200000 + rep,
                "drift_type": "no_drift",
                "magnitude": 0.0,
                "n_samples": 300,
                "start_idx": 100,
            }
        )
    return specs


def _score_window(
    window_df: pd.DataFrame,
    ref_stats: dict[str, Any],
    psi_threshold: float,
    alpha: float,
) -> tuple[bool, bool, bool]:
    """Return (psi_alert, bh_alert, combined_alert) on a single window."""
    num_refs = ref_stats["numeric"]
    cat_refs = ref_stats["categorical"]

    psi_breach = False
    missing_breach = False
    p_values: list[float] = []
    n = len(window_df)

    for feat in NUMERIC_FEATURES:
        ref = num_refs[feat]
        series = window_df[feat]
        miss_rate = float(series.isna().sum()) / max(n, 1)
        if miss_rate >= 0.15:
            missing_breach = True
        vals = series.dropna().to_numpy(dtype=float)
        ref_arr = np.asarray(ref["sample"], dtype=float)
        psi = compute_psi(ref_arr, vals, bin_edges=ref["bin_edges"])
        if psi >= psi_threshold:
            psi_breach = True
        _, ks_p = compute_ks_2samp(ref_arr, vals)
        p_values.append(ks_p)

    for feat in CATEGORICAL_FEATURES:
        vals_cat = [str(v) for v in window_df[feat].dropna().tolist()]
        _, chi_p = compute_chi_square_categorical(cat_refs[feat], vals_cat)
        p_values.append(chi_p)

    bh_alert = any(benjamini_hochberg(p_values, alpha=alpha))
    combined_alert = psi_breach or bh_alert or missing_breach
    return psi_breach, bh_alert, combined_alert


def evaluate_streams(
    streams: list[tuple[dict[str, Any], pd.DataFrame]],
    model: Any,
    ref_stats: dict[str, Any],
    baseline_acc: float,
    window_size: int,
    psi_threshold: float,
    alpha: float,
    step: int = 25,
) -> dict[str, Any]:
    """Evaluate psi_only, bh_only, and combined detectors across streams."""
    detectors = ("psi_only", "bh_only", "combined")
    by_type_mag: dict[str, dict[str, Any]] = {}
    no_drift_windows = 0
    no_drift_alarms = {d: 0 for d in detectors}
    drift_events_total = 0
    drift_without_acc_drop = 0

    for spec, df in streams:
        dt = spec["drift_type"]
        mag = float(spec["magnitude"])
        start_idx = int(spec["start_idx"])
        key = f"{dt}|mag={mag}"
        if dt != "no_drift" and key not in by_type_mag:
            by_type_mag[key] = {
                "drift_type": dt,
                "magnitude": mag,
                "total": 0,
                **{f"{d}_detected": 0 for d in detectors},
                **{f"{d}_delays": [] for d in detectors},
            }

        # Check post-drift model accuracy vs baseline_acc
        if dt != "no_drift":
            drift_events_total += 1
            post_df = df.iloc[start_idx:]
            probs = model.predict_proba(post_df[list(ALL_FEATURES)])[:, 1]
            preds = (probs >= 0.5).astype(int)
            acc = float(np.mean(preds == post_df[TARGET_COLUMN].to_numpy(dtype=int)))
            if (baseline_acc - acc) < 0.03:
                drift_without_acc_drop += 1

        first_delay: dict[str, int | None] = {d: None for d in detectors}
        for end in range(window_size, len(df) + 1, step):
            win = df.iloc[end - window_size : end]
            psi_a, bh_a, comb_a = _score_window(win, ref_stats, psi_threshold, alpha)
            alerts = {"psi_only": psi_a, "bh_only": bh_a, "combined": comb_a}

            if dt == "no_drift":
                no_drift_windows += 1
                for d in detectors:
                    if alerts[d]:
                        no_drift_alarms[d] += 1
            else:
                if end > start_idx:
                    for d in detectors:
                        if alerts[d] and first_delay[d] is None:
                            first_delay[d] = end - start_idx

        if dt != "no_drift":
            rec = by_type_mag[key]
            rec["total"] += 1
            for d in detectors:
                if first_delay[d] is not None:
                    rec[f"{d}_detected"] += 1
                    rec[f"{d}_delays"].append(first_delay[d])

    summary_rows: list[dict[str, Any]] = []
    for key in sorted(by_type_mag.keys()):
        rec = by_type_mag[key]
        tot = rec["total"]
        row: dict[str, Any] = {
            "drift_type": rec["drift_type"],
            "magnitude": rec["magnitude"],
            "total": tot,
        }
        for d in detectors:
            det = rec[f"{d}_detected"]
            lo, hi = wilson_interval(det, tot)
            delays = rec[f"{d}_delays"]
            row[f"{d}_rate"] = det / tot if tot else 0.0
            row[f"{d}_ci95"] = [round(lo, 4), round(hi, 4)]
            row[f"{d}_median_delay"] = float(np.median(delays)) if delays else None
        summary_rows.append(row)

    false_alarm_per_1k = {
        d: (no_drift_alarms[d] / no_drift_windows * 1000.0) if no_drift_windows else 0.0
        for d in detectors
    }
    no_acc_drop_share = drift_without_acc_drop / drift_events_total if drift_events_total else 0.0
    no_acc_drop_ci = wilson_interval(drift_without_acc_drop, drift_events_total)

    return {
        "window_size": window_size,
        "psi_threshold": psi_threshold,
        "alpha": alpha,
        "no_drift_windows": no_drift_windows,
        "false_alarm_per_1k_windows": false_alarm_per_1k,
        "drift_without_acc_drop_count": drift_without_acc_drop,
        "drift_events_total": drift_events_total,
        "drift_without_acc_drop_share": no_acc_drop_share,
        "drift_without_acc_drop_ci95": [round(no_acc_drop_ci[0], 4), round(no_acc_drop_ci[1], 4)],
        "by_type_and_magnitude": summary_rows,
    }


def simulate_canary_deployments(
    n_good: int = 50, n_bad: int = 50, seed: int = 777
) -> dict[str, Any]:
    """Simulate 100 candidate deployments (50 good, 50 bad) under canary auto-rollback."""
    rng = np.random.default_rng(seed)
    good_promoted = 0
    good_blocked = 0
    bad_accepted = 0
    bad_blocked = 0

    for i in range(n_good):
        rm = RolloutManager()
        snap = ModelSnapshot(version=f"good-{i}", model=None, metadata={})
        rm.configure_canary(
            snap,
            fraction=0.2,
            seed=seed + i,
            max_error_rate=0.05,
            max_p95_latency_ms=40.0,
            min_samples=20,
        )
        rolled_back = False
        for _ in range(40):
            err = bool(rng.random() < 0.01)  # 1% transient error rate
            lat = float(rng.normal(8.0, 2.0))
            if rm.record_canary_outcome(lat, err):
                rolled_back = True
                break
        if rolled_back:
            good_blocked += 1
        else:
            good_promoted += 1

    for i in range(n_bad):
        rm = RolloutManager()
        snap = ModelSnapshot(version=f"bad-{i}", model=None, metadata={})
        rm.configure_canary(
            snap,
            fraction=0.2,
            seed=seed + 1000 + i,
            max_error_rate=0.05,
            max_p95_latency_ms=40.0,
            min_samples=20,
        )
        rolled_back = False
        for _ in range(40):
            # Half of bad candidates have elevated error rate, half have elevated latency
            if i % 2 == 0:
                err = bool(rng.random() < 0.25)
                lat = float(rng.normal(8.0, 2.0))
            else:
                err = bool(rng.random() < 0.01)
                lat = float(rng.normal(65.0, 10.0))
            if rm.record_canary_outcome(lat, err):
                rolled_back = True
                break
        if rolled_back:
            bad_blocked += 1
        else:
            bad_accepted += 1

    total = n_good + n_bad
    correct = good_promoted + bad_blocked
    return {
        "total_candidates": total,
        "good_candidates": n_good,
        "bad_candidates": n_bad,
        "correct_decisions": correct,
        "correct_rate": correct / total,
        "correct_ci95": [round(x, 4) for x in wilson_interval(correct, total)],
        "good_promoted": good_promoted,
        "good_blocked": good_blocked,
        "good_blocked_rate": good_blocked / n_good,
        "good_blocked_ci95": [round(x, 4) for x in wilson_interval(good_blocked, n_good)],
        "bad_blocked": bad_blocked,
        "bad_accepted": bad_accepted,
        "bad_accepted_rate": bad_accepted / n_bad,
        "bad_accepted_ci95": [round(x, 4) for x in wilson_interval(bad_accepted, n_bad)],
    }


def run_full_evaluation(work_dir: str = "data/generated") -> dict[str, Any]:
    """Run DEV grid tuning, freeze parameters, and evaluate locked TEST once."""
    from pathlib import Path

    out = Path(work_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_res = train_model(out / "eval_model", TrainConfig(n_samples=2000, seed=42))
    import joblib

    model = joblib.load(train_res["model_path"])
    ref_stats = train_res["metadata"]["reference_stats"]
    baseline_acc = float(train_res["metadata"]["metrics"]["accuracy"])

    dev_manifest = build_dev_manifest()
    test_manifest = build_test_manifest()

    dev_sha = hash_manifest({"streams": dev_manifest})
    test_sha = hash_manifest({"streams": test_manifest})

    (out / "dev_manifest.json").write_text(json.dumps(dev_manifest, indent=2), encoding="utf-8")
    (out / "test_manifest.json").write_text(json.dumps(test_manifest, indent=2), encoding="utf-8")

    # Generate DEV streams
    dev_streams = [
        (
            s,
            generate_dataset(
                s["n_samples"],
                seed=s["seed"],
                drift=DriftSpec(
                    drift_type=s["drift_type"],
                    magnitude=s["magnitude"],
                    start_idx=s["start_idx"],
                ),
            ),
        )
        for s in dev_manifest
    ]

    # Pre-registered fixed grid on DEV
    grid = [
        (50, 0.20, 0.05),
        (100, 0.20, 0.05),
        (100, 0.25, 0.01),
        (150, 0.20, 0.05),
    ]
    dev_results = []
    for win_sz, psi_th, alpha in grid:
        res = evaluate_streams(dev_streams, model, ref_stats, baseline_acc, win_sz, psi_th, alpha)
        dev_results.append(res)

    # Select operating point: lowest false-alarm rate <= 50 per 1k windows
    # with highest combined detection
    best_dev = min(
        dev_results,
        key=lambda r: (
            0 if r["false_alarm_per_1k_windows"]["combined"] <= 50.0 else 1,
            -sum(row["combined_rate"] for row in r["by_type_and_magnitude"]),
            r["false_alarm_per_1k_windows"]["combined"],
        ),
    )

    # Freeze operating point and evaluate locked TEST once
    test_streams = [
        (
            s,
            generate_test_stream(
                TestStreamSpec(
                    stream_id=s["stream_id"],
                    seed=s["seed"],
                    drift_type=s["drift_type"],
                    magnitude=s["magnitude"],
                    n_samples=s["n_samples"],
                    start_idx=s["start_idx"],
                )
            ),
        )
        for s in test_manifest
    ]
    test_res = evaluate_streams(
        test_streams,
        model,
        ref_stats,
        baseline_acc,
        window_size=best_dev["window_size"],
        psi_threshold=best_dev["psi_threshold"],
        alpha=best_dev["alpha"],
    )

    canary_res = simulate_canary_deployments(n_good=50, n_bad=50, seed=777)

    report = {
        "note": (
            "synthetic data and synthetic drift written by the author; "
            "shows the behaviour of the detectors, not real-world drift"
        ),
        "dev_manifest_sha256": dev_sha,
        "test_manifest_sha256": test_sha,
        "dev_stream_count": len(dev_manifest),
        "test_stream_count": len(test_manifest),
        "selected_params": {
            "window_size": best_dev["window_size"],
            "psi_threshold": best_dev["psi_threshold"],
            "alpha": best_dev["alpha"],
        },
        "dev_grid_summary": [
            {
                "window_size": r["window_size"],
                "psi_threshold": r["psi_threshold"],
                "alpha": r["alpha"],
                "false_alarm_per_1k": r["false_alarm_per_1k_windows"],
            }
            for r in dev_results
        ],
        "test_evaluation": test_res,
        "canary_simulation": canary_res,
    }
    (out / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
