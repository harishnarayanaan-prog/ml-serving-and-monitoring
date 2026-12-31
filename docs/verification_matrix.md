# Verification Matrix

| Component / Feature | Verification Method | Status | Notes |
|---|---|---|---|
| Synthetic data & drift generator (`data.py`) | `tests/test_data.py` | Unit-test verified | Deterministic by seed; 10 drift types |
| Deterministic training & model card (`train.py`) | `tests/test_train_registry.py` | Unit-test verified | Same seed -> identical metadata SHA-256 |
| SHA-256 filesystem registry (`registry.py`) | `tests/test_train_registry.py` | Unit-test verified | Blocks tampered artifacts and path traversal |
| Drift stats, BH/Bonferroni, hysteresis (`monitor.py`) | `tests/test_monitor.py` | Unit-test verified | SciPy parity, Hypothesis properties, injected clock |
| FastAPI endpoints, 413/422, Prometheus (`serve.py`) | `tests/test_serve_rollout.py` | Integration-test verified | No stack traces, NaN/Inf rejected |
| Atomic hot swap (`hot_swap.py`) | `tests/test_serve_rollout.py` | Integration-test verified | Concurrent requests during promotion |
| Shadow & canary rollout (`rollout.py`) | `tests/test_serve_rollout.py` | Integration-test verified | Deterministic routing + auto-rollback |
| Request log redaction (`logging_utils.py`) | `tests/test_serve_rollout.py` | Unit-test verified | Runtime-built fake secrets |
| Async loadtest (`loadtest.py`) | `tests/test_serve_rollout.py`, `modelserve loadtest` | Integration-test verified | In-process ASGI, single machine, indicative only |
| DEV/TEST drift & canary evaluation (`evaluate.py`) | `modelserve eval` | Simulation verified | Synthetic data and synthetic drift |
| Ruff lint (`ruff check .`) | `ruff check .` | Lint verified | Clean |
| Dockerfile | Written in `Dockerfile` | Not verified | Docker not installed on host |
