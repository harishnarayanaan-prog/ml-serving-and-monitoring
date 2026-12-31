# ML Serving and Monitoring (`modelserve`)

An offline, deterministic ML model serving, registry, drift monitoring, and safe rollout system built on **synthetic** predictive-maintenance tabular data.

> **Disclaimer:** Everything in this repository is **offline, deterministic by seed, and evaluated on synthetic data and synthetic drift written by the author**. It does not represent real-world deployment, real traffic, or production readiness.

## Features
- **Synthetic Data & Drift Injection (`modelserve.data`):** Covariate mean/variance shifts, gradual/abrupt shifts, categorical frequency shifts, missing-value spikes, unit-change bugs (°C to °F), concept drift, label shift, and no-drift controls.
- **Deterministic Training (`modelserve.train`):** Scikit-learn pipeline recording dataset SHA-256, metadata hash, metrics, reference quantiles, and a generated `MODEL_CARD.md`.
- **SHA-256 Verified Registry (`modelserve.registry`):** Semantic versions, atomic `staging`/`production`/`archived` transitions, rollback, and strict hash + path-containment verification before loading.
- **FastAPI Serving & Atomic Hot Swap (`modelserve.serve`, `modelserve.hot_swap`):** Strict Pydantic v2 validation (`422` on bad/NaN/extra inputs, `413` on oversized payloads), zero-downtime model promotion, delayed-label `/api/feedback`, and Prometheus `/metrics`.
- **Drift & Performance Monitor (`modelserve.monitor`):** Ring-buffered feature window, PSI, two-sample KS, Pearson chi-square, Benjamini-Hochberg & Bonferroni correction, prediction drift, and hysteresis + cooldown alerts with an injected clock.
- **Shadow & Canary Rollouts (`modelserve.rollout`):** Shadow scoring without affecting responses; seeded deterministic canary routing with automatic rollback on error-rate or p95 latency breaches.
- **Async Load Generator (`modelserve.loadtest`):** `httpx` async load test reporting throughput and p50/p95/p99 latencies.

## Quickstart
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -e ".[dev]"
modelserve train --out data/generated/m1 --samples 2000 --seed 42
modelserve register --registry registry --version 1.0.0 --model-dir data/generated/m1 --stage production
modelserve serve --registry registry --host 127.0.0.1 --port 8000
```

## Documentation
- [Architecture & Sequence Diagrams](docs/architecture.md)
- [Monitoring Theory](docs/monitoring_theory.md)
- [Pre-Registered Evaluation & Results](docs/evaluation.md)
- [Security Model](docs/security_model.md)
- [Verification Matrix](docs/verification_matrix.md)
