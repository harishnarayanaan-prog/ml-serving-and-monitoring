# Security Model

## Trust Boundaries & Artifact Integrity

- **No untrusted unpickling:** `joblib.load()` / `pickle` can execute arbitrary code when deserializing untrusted files. `ModelRegistry.load_model()` enforces two invariants before deserializing:
  1. Path containment: the resolved artifact path must reside inside `registry.root_dir`.
  2. Cryptographic integrity: the file's SHA-256 digest must match the digest recorded in `manifest.json`.
- **Optional ONNX backend:** `onnxruntime` inference avoids Python pickle deserialization entirely (see SHOULD tier).

## HTTP API Hardening

- **Input validation:** Pydantic v2 `ConfigDict(extra="forbid")`, explicit numeric bounds, categorical `Literal` enums, and rejection of `NaN`/`Infinity` -> `422 Unprocessable Entity`.
- **Resource limits:** Middleware enforces `MODELSERVE_MAX_REQUEST_BYTES` (`413 Content Too Large`), and `/api/predict/batch` enforces `MODELSERVE_MAX_BATCH_SIZE`.
- **Error sanitization:** Custom exception handlers return structured JSON without stack traces or internal paths.
- **CORS:** Restricted to the configured local Vite origin (`http://localhost:5173` by default).

## Logging & Secrets

- `StructuredRequestLogger` redacts sensitive keys (`api_key`, `authorization`, `token`, `secret`, `password`, `device_id`, `operator_id`) and key-shaped token strings before buffering.
- No credentials or `.env` files are committed to the repository.
