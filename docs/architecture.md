# Architecture

`modelserve` is an offline, deterministic ML serving and monitoring system built on synthetic predictive-maintenance tabular data.

## Module Responsibilities

- `data.py`: Synthetic tabular generator and controllable drift injector.
- `train.py`: Deterministic scikit-learn pipeline, SHA-256 dataset/metadata hashing, and model card generation.
- `registry.py`: Local filesystem registry with semantic versions, SHA-256 verification, and atomic stage transitions (`staging`, `production`, `archived`).
- `hot_swap.py`: Thread-safe `ModelHolder` for atomic in-memory model swaps.
- `monitor.py`: Ring-buffered feature/prediction window, PSI/KS/chi-square, BH/Bonferroni, hysteresis + cooldown alerts, and delayed-label performance join.
- `rollout.py`: Shadow scoring and seeded deterministic canary routing with automatic rollback.
- `serve.py`: FastAPI HTTP API with Pydantic v2 validation, request-size limits, CORS for local Vite origin, and Prometheus `/metrics`.
- `logging_utils.py`: Structured JSON request logger with deterministic sampling and secret/PII redaction.
- `loadtest.py`: Async `httpx` load generator.

## Sequence Diagrams

### Predict & Delayed Feedback

```mermaid
sequenceDiagram
    participant C as Client
    participant API as FastAPI (serve.py)
    participant H as ModelHolder
    participant M as DriftAndPerformanceMonitor

    C->>API: POST /api/predict (features)
    API->>H: get_snapshot()
    H-->>API: immutable ModelSnapshot(version, model)
    API->>API: predict_proba(features)
    API->>M: record_prediction(prediction_id, features, label, prob)
    API-->>C: 200 {prediction_id, label, probability, model_version}

    Note over C,M: Ground truth arrives later
    C->>API: POST /api/feedback {prediction_id, ground_truth}
    API->>M: record_feedback(prediction_id, ground_truth)
    M-->>API: joined=true
    API-->>C: 200 {status: "recorded"}
```

### Atomic Hot Swap

```mermaid
sequenceDiagram
    participant Op as Operator
    participant API as FastAPI (serve.py)
    participant H as ModelHolder
    participant Reg as ModelRegistry

    Op->>API: POST /api/models/{version}/promote
    API->>H: load_from_registry(version)
    H->>Reg: load_model(version)
    Reg->>Reg: verify path within registry & SHA-256
    alt Integrity check fails
        Reg-->>H: raise RegistryIntegrityError
        H-->>API: old snapshot remains active
        API-->>Op: 400 Bad Request
    else Integrity check passes
        Reg-->>H: (version, model, metadata)
        H->>H: atomic swap under RLock
        API->>Reg: promote(version)
        API-->>Op: 200 {status: "promoted"}
    end
```
