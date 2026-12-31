"""FastAPI serving application with validation, hot swap, monitoring, and metrics."""

from __future__ import annotations

import math
import os
import uuid
from pathlib import Path
from typing import Annotated, Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from modelserve.data import ALL_FEATURES
from modelserve.hot_swap import ModelHolder
from modelserve.logging_utils import StructuredRequestLogger
from modelserve.monitor import DriftAndPerformanceMonitor
from modelserve.registry import ModelRegistry, RegistryError, RegistryIntegrityError
from modelserve.rollout import RolloutManager, timed_predict


def _check_finite(v: float | None) -> float | None:
    if v is not None and not math.isfinite(v):
        raise ValueError("Value must be finite (NaN/Inf not allowed)")
    return v


class PredictionInput(BaseModel):
    """Strict Pydantic v2 schema for predictive-maintenance inference."""

    model_config = ConfigDict(extra="forbid")

    temperature_c: Annotated[float | None, Field(ge=-50.0, le=300.0)] = None
    vibration_rms: Annotated[float | None, Field(ge=0.0, le=100.0)] = None
    pressure_kpa: Annotated[float | None, Field(ge=0.0, le=2000.0)] = None
    rpm: Annotated[float | None, Field(ge=0.0, le=20000.0)] = None
    power_kw: Annotated[float | None, Field(ge=0.0, le=1000.0)] = None
    age_hours: Annotated[float | None, Field(ge=0.0, le=200000.0)] = None
    machine_type: Literal["pump", "compressor", "turbine"]
    operating_mode: Literal["idle", "normal", "peak"]
    request_id: str | None = None

    @field_validator(
        "temperature_c",
        "vibration_rms",
        "pressure_kpa",
        "rpm",
        "power_kw",
        "age_hours",
        mode="before",
    )
    @classmethod
    def validate_finite(cls, v: Any) -> Any:
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError("NaN and Infinity are not permitted")
        return v


class BatchPredictionRequest(BaseModel):
    """Batch inference request with explicit size limit."""

    model_config = ConfigDict(extra="forbid")
    items: list[PredictionInput] = Field(min_length=1, max_length=100)


class FeedbackRequest(BaseModel):
    """Delayed ground-truth feedback request."""

    model_config = ConfigDict(extra="forbid")
    prediction_id: str = Field(min_length=1, max_length=128)
    ground_truth: Literal[0, 1]


class PredictionResponse(BaseModel):
    """Single prediction response."""

    prediction_id: str
    label: int
    probability: float
    model_version: str
    is_canary: bool = False


class AppState:
    """Container for runtime serving state."""

    def __init__(
        self,
        registry_dir: Path,
        max_request_bytes: int = 1_048_576,
        max_batch_size: int = 100,
        window_size: int = 100,
        log_sample_rate: float = 1.0,
    ) -> None:
        self.registry = ModelRegistry(registry_dir)
        self.holder = ModelHolder()
        self.monitor = DriftAndPerformanceMonitor(window_size=window_size)
        self.rollout = RolloutManager()
        self.logger = StructuredRequestLogger(sample_rate=log_sample_rate)
        self.max_request_bytes = max_request_bytes
        self.max_batch_size = max_batch_size
        self.request_count = 0
        self.error_count = 0
        self.latency_sum_ms = 0.0

        # Load production model if one is already registered
        if self.registry.get_production_version():
            snap = self.holder.load_from_registry(self.registry)
            self.monitor.set_reference_stats(snap.metadata.get("reference_stats", {}))


def create_app(
    registry_dir: Path | None = None,
    max_request_bytes: int | None = None,
    max_batch_size: int | None = None,
    window_size: int | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    reg_path = Path(registry_dir or os.environ.get("MODELSERVE_REGISTRY_DIR", "./registry"))
    max_bytes = max_request_bytes or int(os.environ.get("MODELSERVE_MAX_REQUEST_BYTES", "1048576"))
    batch_lim = max_batch_size or int(os.environ.get("MODELSERVE_MAX_BATCH_SIZE", "100"))
    win_size = window_size or int(os.environ.get("MODELSERVE_DRIFT_WINDOW_SIZE", "100"))
    cors_origin = os.environ.get("MODELSERVE_CORS_ORIGIN", "http://localhost:5173")

    app = FastAPI(title="modelserve", version="0.1.0")
    app.state.ms = AppState(
        registry_dir=reg_path,
        max_request_bytes=max_bytes,
        max_batch_size=batch_lim,
        window_size=win_size,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[cors_origin],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def limit_request_size(request: Request, call_next: Any) -> Any:
        content_len = request.headers.get("content-length")
        if content_len is not None:
            try:
                if int(content_len) > app.state.ms.max_request_bytes:
                    return JSONResponse(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        content={"detail": "Request payload too large"},
                    )
            except ValueError:
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={"detail": "Invalid Content-Length header"},
                )
        body = await request.body()
        if len(body) > app.state.ms.max_request_bytes:
            return JSONResponse(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                content={"detail": "Request payload too large"},
            )
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        safe_errors = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "Invalid input")),
                "type": str(err.get("type", "validation_error")),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": safe_errors},
        )

    @app.exception_handler(Exception)
    async def safe_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        app.state.ms.error_count += 1
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error"},
        )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/ready")
    def ready() -> JSONResponse:
        if not app.state.ms.holder.is_ready():
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"status": "not_ready", "reason": "no model loaded"},
            )
        snap = app.state.ms.holder.get_snapshot()
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={"status": "ready", "model_version": snap.version if snap else None},
        )

    def _score_one(item: PredictionInput) -> PredictionResponse:
        ms: AppState = app.state.ms
        snap = ms.holder.get_snapshot()
        if snap is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="No model loaded",
            )

        req_key = item.request_id or str(uuid.uuid4())
        pred_id = str(uuid.uuid4())
        feat_dict = {k: getattr(item, k) for k in ALL_FEATURES}
        df = pd.DataFrame([feat_dict])

        is_canary = ms.rollout.should_route_canary(req_key)
        active_snap = snap
        if is_canary and ms.rollout.candidate is not None:
            cand = ms.rollout.candidate
            try:
                label, prob, lat_ms = timed_predict(cand.model, df)
                ms.rollout.record_canary_outcome(lat_ms, error=False)
                active_snap = cand
            except Exception:
                ms.rollout.record_canary_outcome(0.0, error=True)
                label, prob, lat_ms = timed_predict(snap.model, df)
                is_canary = False
        else:
            label, prob, lat_ms = timed_predict(snap.model, df)
            if ms.rollout.config.mode == "shadow" and ms.rollout.candidate is not None:
                try:
                    c_label, _, c_lat = timed_predict(ms.rollout.candidate.model, df)
                    ms.rollout.record_shadow_result(label, c_label, c_lat, error=False)
                except Exception:
                    ms.rollout.record_shadow_result(label, None, 0.0, error=True)

        ms.request_count += 1
        ms.latency_sum_ms += lat_ms
        ms.monitor.record_prediction(pred_id, feat_dict, label, prob)
        ms.logger.log(
            {
                "event": "predict",
                "prediction_id": pred_id,
                "request_id": item.request_id,
                "model_version": active_snap.version,
                "is_canary": is_canary,
                "label": label,
                "probability": round(prob, 6),
            }
        )

        return PredictionResponse(
            prediction_id=pred_id,
            label=label,
            probability=prob,
            model_version=active_snap.version,
            is_canary=is_canary,
        )

    @app.post("/api/predict", response_model=PredictionResponse)
    def predict(payload: PredictionInput) -> PredictionResponse:
        return _score_one(payload)

    @app.post("/api/predict/batch")
    def predict_batch(payload: BatchPredictionRequest) -> dict[str, Any]:
        ms: AppState = app.state.ms
        if len(payload.items) > ms.max_batch_size:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Batch size exceeds limit of {ms.max_batch_size}",
            )
        results = [_score_one(item).model_dump() for item in payload.items]
        return {"predictions": results, "count": len(results)}

    @app.get("/api/models")
    def list_models() -> dict[str, Any]:
        ms: AppState = app.state.ms
        snap = ms.holder.get_snapshot()
        return {
            "active_version": snap.version if snap else None,
            "models": ms.registry.list_models(),
            "rollout": ms.rollout.get_status(),
        }

    @app.post("/api/models/{version}/promote")
    def promote_model(version: str) -> dict[str, Any]:
        ms: AppState = app.state.ms
        try:
            # Verify and load into holder BEFORE updating registry stage
            # so failed loads keep the old model active
            snap = ms.holder.load_from_registry(ms.registry, version=version)
            entry = ms.registry.promote(version)
            ms.monitor.set_reference_stats(snap.metadata.get("reference_stats", {}))
            return {"status": "promoted", "model": entry}
        except RegistryIntegrityError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except RegistryError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @app.post("/api/models/rollback")
    def rollback_model() -> dict[str, Any]:
        ms: AppState = app.state.ms
        try:
            entry = ms.registry.rollback()
            snap = ms.holder.load_from_registry(ms.registry, version=entry["version"])
            ms.monitor.set_reference_stats(snap.metadata.get("reference_stats", {}))
            return {"status": "rolled_back", "model": entry}
        except RegistryIntegrityError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except RegistryError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @app.post("/api/feedback")
    def feedback(payload: FeedbackRequest) -> dict[str, str]:
        ms: AppState = app.state.ms
        ok = ms.monitor.record_feedback(payload.prediction_id, payload.ground_truth)
        if not ok:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Unknown prediction_id",
            )
        return {"status": "recorded"}

    @app.get("/api/monitor/drift")
    def monitor_drift() -> dict[str, Any]:
        return app.state.ms.monitor.compute_drift_report()

    @app.get("/api/monitor/performance")
    def monitor_performance() -> dict[str, Any]:
        return app.state.ms.monitor.compute_performance_report()

    @app.get("/metrics", response_class=PlainTextResponse)
    def prometheus_metrics() -> str:
        ms: AppState = app.state.ms
        drift = ms.monitor.compute_drift_report()
        perf = ms.monitor.compute_performance_report()
        ready_val = 1 if ms.holder.is_ready() else 0
        alert_val = 1 if drift["alert_active"] else 0
        pred_psi = drift["prediction_drift"]["psi"]
        acc_val = perf["accuracy"] if perf["accuracy"] is not None else -1.0

        lines = [
            "# HELP modelserve_ready Whether a model is loaded (1=ready, 0=not ready).",
            "# TYPE modelserve_ready gauge",
            f"modelserve_ready {ready_val}",
            "# HELP modelserve_requests_total Total prediction requests served.",
            "# TYPE modelserve_requests_total counter",
            f"modelserve_requests_total {ms.request_count}",
            "# HELP modelserve_errors_total Total internal errors.",
            "# TYPE modelserve_errors_total counter",
            f"modelserve_errors_total {ms.error_count}",
            "# HELP modelserve_latency_ms_sum Cumulative prediction latency in milliseconds.",
            "# TYPE modelserve_latency_ms_sum counter",
            f"modelserve_latency_ms_sum {ms.latency_sum_ms:.4f}",
            (
                "# HELP modelserve_drift_alert_active "
                "Whether drift alert is active (1=active, 0=clear)."
            ),
            "# TYPE modelserve_drift_alert_active gauge",
            f"modelserve_drift_alert_active {alert_val}",
            "# HELP modelserve_prediction_psi Prediction probability PSI.",
            "# TYPE modelserve_prediction_psi gauge",
            f"modelserve_prediction_psi {pred_psi:.6f}",
            "# HELP modelserve_labeled_accuracy Accuracy on delayed labels (-1 if none).",
            "# TYPE modelserve_labeled_accuracy gauge",
            f"modelserve_labeled_accuracy {acc_val:.6f}",
        ]
        return "\n".join(lines) + "\n"

    return app
