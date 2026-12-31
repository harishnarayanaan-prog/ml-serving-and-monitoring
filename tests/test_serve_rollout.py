"""Tests for FastAPI serving, hot swap, rollout, logging redaction, and loadtest."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient

from modelserve.hot_swap import ModelSnapshot
from modelserve.loadtest import run_load_test
from modelserve.logging_utils import StructuredRequestLogger
from modelserve.registry import ModelRegistry
from modelserve.rollout import RolloutManager
from modelserve.serve import create_app
from modelserve.train import TrainConfig, train_model

VALID_ITEM = {
    "temperature_c": 66.0,
    "vibration_rms": 2.3,
    "pressure_kpa": 318.0,
    "rpm": 1800.0,
    "power_kw": 48.0,
    "age_hours": 3500.0,
    "machine_type": "pump",
    "operating_mode": "normal",
}


def _setup_registry(tmp_path: Path) -> Path:
    reg_dir = tmp_path / "registry"
    reg = ModelRegistry(reg_dir)
    t1 = train_model(tmp_path / "t1", TrainConfig(n_samples=300, seed=1))
    t2 = train_model(tmp_path / "t2", TrainConfig(n_samples=300, seed=2))
    reg.register("1.0.0", Path(t1["model_path"]), Path(t1["metadata_path"]), stage="production")
    reg.register("1.1.0", Path(t2["model_path"]), Path(t2["metadata_path"]), stage="staging")
    return reg_dir


def test_api_endpoints_and_validation(tmp_path: Path) -> None:
    # Empty registry -> /api/ready returns 503
    empty_app = create_app(registry_dir=tmp_path / "empty_reg", max_request_bytes=4096)
    with TestClient(empty_app) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/ready").status_code == 503

    reg_dir = _setup_registry(tmp_path)
    app = create_app(registry_dir=reg_dir, max_request_bytes=4096, max_batch_size=5)
    with TestClient(app) as client:
        assert client.get("/api/ready").status_code == 200
        assert client.get("/api/models").status_code == 200

        # Valid predict
        r = client.post("/api/predict", json=VALID_ITEM)
        assert r.status_code == 200
        body = r.json()
        assert body["model_version"] == "1.0.0"
        assert body["label"] in (0, 1)
        assert 0.0 <= body["probability"] <= 1.0

        # Feedback
        fb = client.post(
            "/api/feedback", json={"prediction_id": body["prediction_id"], "ground_truth": 0}
        )
        assert fb.status_code == 200
        assert (
            client.post(
                "/api/feedback", json={"prediction_id": "missing", "ground_truth": 0}
            ).status_code
            == 404
        )

        # Batch
        rb = client.post("/api/predict/batch", json={"items": [VALID_ITEM, VALID_ITEM]})
        assert rb.status_code == 200
        assert rb.json()["count"] == 2
        assert (
            client.post("/api/predict/batch", json={"items": [VALID_ITEM] * 6}).status_code == 413
        )

        # Malformed / NaN / Inf / extra fields / wrong type -> 422
        assert client.post("/api/predict", json={**VALID_ITEM, "extra_field": 1}).status_code == 422
        assert (
            client.post("/api/predict", json={**VALID_ITEM, "temperature_c": "hot"}).status_code
            == 422
        )
        nan_payload = (
            b'{"temperature_c": NaN, "machine_type": "pump", "operating_mode": "normal"}'
        )
        assert (
            client.post(
                "/api/predict",
                content=nan_payload,
                headers={"Content-Type": "application/json"},
            ).status_code
            == 422
        )
        assert (
            client.post("/api/predict", json={**VALID_ITEM, "temperature_c": 9999.0}).status_code
            == 422
        )

        # Oversized -> 413
        big_payload = '{"request_id": "' + ("x" * 5000) + '"}'
        assert (
            client.post(
                "/api/predict", content=big_payload, headers={"Content-Type": "application/json"}
            ).status_code
            == 413
        )

        # Monitor & Prometheus metrics
        assert client.get("/api/monitor/drift").status_code == 200
        assert client.get("/api/monitor/performance").status_code == 200
        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert "modelserve_requests_total" in metrics_resp.text
        assert "# TYPE modelserve_ready gauge" in metrics_resp.text


def test_concurrent_requests_during_hot_swap_and_failed_promote(tmp_path: Path) -> None:
    reg_dir = _setup_registry(tmp_path)
    app = create_app(registry_dir=reg_dir)
    with TestClient(app) as client:

        def _send_predict(i: int) -> tuple[int, str]:
            r = client.post("/api/predict", json={**VALID_ITEM, "request_id": f"c-{i}"})
            return r.status_code, r.json()["model_version"]

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_send_predict, i) for i in range(20)]
            prom = pool.submit(client.post, "/api/models/1.1.0/promote")
            results = [f.result() for f in futs]
            prom_resp = prom.result()

        assert prom_resp.status_code == 200
        assert all(code == 200 for code, _ in results)
        assert all(ver in ("1.0.0", "1.1.0") for _, ver in results)

        # Tamper 1.0.0 artifact and attempt rollback -> fails and keeps 1.1.0 active
        (reg_dir / "v1.0.0" / "model.joblib").write_bytes(b"tampered")
        rb_fail = client.post("/api/models/rollback")
        assert rb_fail.status_code == 400
        assert client.get("/api/ready").json()["model_version"] == "1.1.0"


def test_shadow_and_canary_rollout_and_auto_rollback(tmp_path: Path) -> None:
    reg_dir = _setup_registry(tmp_path)
    app = create_app(registry_dir=reg_dir)
    with TestClient(app) as client:
        ms = app.state.ms
        _, cand_model, cand_meta = ms.registry.load_model("1.1.0")
        cand_snap = ModelSnapshot(version="1.1.0", model=cand_model, metadata=cand_meta)

        # Shadow mode never changes response version
        ms.rollout.configure_shadow(cand_snap)
        r = client.post("/api/predict", json=VALID_ITEM)
        assert r.status_code == 200
        assert r.json()["model_version"] == "1.0.0"
        assert ms.rollout.get_status()["shadow_comparisons"] == 1

        # Canary mode: deterministic by seed and within tolerance
        ms.rollout.configure_canary(cand_snap, fraction=0.25, seed=42, min_samples=200)
        canary_hits = 0
        for i in range(200):
            resp = client.post("/api/predict", json={**VALID_ITEM, "request_id": f"req-{i}"})
            if resp.json()["is_canary"]:
                canary_hits += 1
        assert 30 <= canary_hits <= 70  # ~25% of 200

        # Auto-rollback on failing candidate
        class BrokenModel:
            def predict_proba(self, df):  # type: ignore[no-untyped-def]
                raise RuntimeError("boom")

        bad_snap = ModelSnapshot(version="1.2.0", model=BrokenModel(), metadata=cand_meta)
        rm = RolloutManager()
        rm.configure_canary(bad_snap, fraction=1.0, max_error_rate=0.05, min_samples=10)
        triggered = False
        for _ in range(10):
            if rm.record_canary_outcome(latency_ms=1.0, error=True):
                triggered = True
        assert triggered is True
        assert rm.get_status()["mode"] == "none"
        assert rm.get_status()["auto_rolled_back"] is True


def test_request_log_redaction_with_runtime_secrets() -> None:
    logger = StructuredRequestLogger(sample_rate=1.0)
    # Build fake secret at runtime so no key-shaped literal exists in source
    fake_token = "sk-" + ("AbCdEf123456" * 2)
    logged = logger.log(
        {
            "event": "predict",
            "api_key": "should-be-redacted",
            "device_id": "dev-999",
            "note": f"Bearer {fake_token}",
        }
    )
    assert logged is not None
    assert "should-be-redacted" not in logged
    assert "dev-999" not in logged
    assert fake_token not in logged
    assert "[REDACTED]" in logged


def test_loadtest_in_process(tmp_path: Path) -> None:
    reg_dir = _setup_registry(tmp_path)
    app = create_app(registry_dir=reg_dir)
    res = asyncio.run(run_load_test(app=app, n_requests=30, concurrency=5))
    assert res.success_count == 30
    assert res.error_count == 0
    assert res.throughput_rps > 0.0
    assert 0.0 <= res.p50_ms <= res.p95_ms <= res.p99_ms
