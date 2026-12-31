"""Tests for CLI commands and evaluation helpers."""

from __future__ import annotations

from pathlib import Path

from modelserve.cli import main
from modelserve.evaluate import build_dev_manifest, build_test_manifest, wilson_interval


def test_manifest_sizes() -> None:
    dev = build_dev_manifest()
    test = build_test_manifest()
    assert len(dev) >= 200
    assert len(test) >= 400
    lo, hi = wilson_interval(45, 50)
    assert 0.0 <= lo <= 0.9 <= hi <= 1.0


def test_cli_train_register_promote_rollback_simulate(tmp_path: Path) -> None:
    train_dir = tmp_path / "train_out"
    reg_dir = tmp_path / "reg"
    sim_csv = tmp_path / "sim.csv"

    assert main(["train", "--out", str(train_dir), "--samples", "300", "--seed", "7"]) == 0
    assert (train_dir / "model.joblib").exists()

    assert (
        main(
            [
                "register",
                "--registry",
                str(reg_dir),
                "--version",
                "1.0.0",
                "--model-dir",
                str(train_dir),
                "--stage",
                "production",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "register",
                "--registry",
                str(reg_dir),
                "--version",
                "1.1.0",
                "--model-dir",
                str(train_dir),
                "--stage",
                "staging",
            ]
        )
        == 0
    )
    assert main(["promote", "--registry", str(reg_dir), "--version", "1.1.0"]) == 0
    assert main(["rollback", "--registry", str(reg_dir)]) == 0
    assert (
        main(["simulate", "--samples", "120", "--drift", "unit_change", "--out", str(sim_csv)]) == 0
    )
    assert sim_csv.exists()


def test_eval_data_test_and_canary_sim() -> None:
    from modelserve.eval_data_test import TestStreamSpec, generate_test_stream
    from modelserve.evaluate import simulate_canary_deployments

    df_bi = generate_test_stream(
        TestStreamSpec(stream_id="t1", seed=101, drift_type="bimodal_shift", magnitude=2.0)
    )
    df_sw = generate_test_stream(
        TestStreamSpec(stream_id="t2", seed=102, drift_type="seasonal_wave", magnitude=2.0)
    )
    assert len(df_bi) == 300
    assert len(df_sw) == 300

    canary = simulate_canary_deployments(n_good=10, n_bad=10, seed=55)
    assert canary["total_candidates"] == 20
    assert canary["correct_decisions"] >= 18
