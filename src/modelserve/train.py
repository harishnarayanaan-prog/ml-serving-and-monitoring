"""Deterministic training pipeline, metadata recording, and model card generation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from modelserve import __version__
from modelserve.data import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    MACHINE_TYPES,
    NUMERIC_FEATURES,
    OPERATING_MODES,
    TARGET_COLUMN,
    compute_dataset_hash,
    generate_dataset,
)


@dataclass(frozen=True)
class TrainConfig:
    """Configuration for deterministic model training."""

    n_samples: int = 2000
    seed: int = 42
    test_size: float = 0.25
    model_type: str = "logreg"
    c_reg: float = 1.0
    n_estimators: int = 50
    max_depth: int = 6
    n_psi_bins: int = 10


def build_pipeline(cfg: TrainConfig) -> Pipeline:
    """Build the scikit-learn preprocessing and classification pipeline."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    categories=[list(MACHINE_TYPES), list(OPERATING_MODES)],
                    handle_unknown="ignore",
                ),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, list(NUMERIC_FEATURES)),
            ("cat", categorical_transformer, list(CATEGORICAL_FEATURES)),
        ]
    )

    if cfg.model_type == "logreg":
        clf: Any = LogisticRegression(
            alpha=1.0 / max(cfg.c_reg, 1e-6), max_iter=1000, random_state=cfg.seed
        )
    elif cfg.model_type == "rf":
        clf = RandomForestClassifier(
            n_estimators=cfg.n_estimators,
            max_depth=cfg.max_depth,
            random_state=cfg.seed,
        )
    else:
        raise ValueError(f"Unsupported model_type: {cfg.model_type}")

    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", clf)])


def _compute_reference_stats(
    x_train: pd.DataFrame, train_probs: np.ndarray, n_bins: int
) -> dict[str, Any]:
    """Compute reference distributions (values, quantile edges, categorical counts)."""
    numeric_refs: dict[str, dict[str, Any]] = {}
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    for col in NUMERIC_FEATURES:
        vals = x_train[col].dropna().to_numpy(dtype=float)
        edges = np.unique(np.quantile(vals, quantiles)).tolist()
        numeric_refs[col] = {
            "sample": vals[:500].tolist(),
            "bin_edges": edges,
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
        }

    categorical_refs: dict[str, dict[str, int]] = {}
    for col in CATEGORICAL_FEATURES:
        vc = x_train[col].value_counts().to_dict()
        categorical_refs[col] = {str(k): int(v) for k, v in vc.items()}

    prob_edges = np.unique(np.quantile(train_probs, quantiles)).tolist()
    return {
        "numeric": numeric_refs,
        "categorical": categorical_refs,
        "prediction_probs": {
            "sample": train_probs[:500].tolist(),
            "bin_edges": prob_edges,
        },
    }


def render_model_card(metadata: dict[str, Any]) -> str:
    """Render a markdown model card for the trained model."""
    metrics = metadata["metrics"]
    return f"""# Model Card: modelserve Predictive Maintenance Classifier

- **Code Version:** {metadata["code_version"]}
- **Model Type:** {metadata["config"]["model_type"]}
- **Seed:** {metadata["config"]["seed"]}
- **Dataset SHA-256:** `{metadata["dataset_hash"]}`
- **Metadata Hash:** `{metadata["metadata_hash"]}`

## Intended Use
Offline demonstration and monitoring benchmark on **synthetic** predictive-maintenance tabular data.
Not intended for real-world industrial deployment or safety-critical decisions.

## Training Data
Synthetic tabular dataset ({metadata["config"]["n_samples"]} rows,
6 numeric features, 2 categorical features)
generated deterministically by seed={metadata["config"]["seed"]}.

## Evaluation Metrics (Synthetic Validation Split)
- Accuracy: {metrics["accuracy"]:.4f}
- ROC AUC: {metrics["roc_auc"]:.4f}
- F1 Score: {metrics["f1"]:.4f}
- Log Loss: {metrics["log_loss"]:.4f}

## Limitations
- Trained exclusively on synthetic data with known parametric distributions.
- Performance on real sensor streams is unverified and out of scope.
- Drift detection alerts indicate input/prediction shifts, not necessarily accuracy degradation.
"""


def train_model(
    output_dir: Path,
    cfg: TrainConfig | None = None,
    df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Train a deterministic pipeline and write model, metadata, and model card."""
    config = cfg or TrainConfig()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = df if df is not None else generate_dataset(config.n_samples, seed=config.seed)
    dataset_hash = compute_dataset_hash(dataset)

    x = dataset[list(ALL_FEATURES)]
    y = dataset[TARGET_COLUMN].to_numpy(dtype=int)

    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=config.test_size, random_state=config.seed, stratify=y
    )

    pipeline = build_pipeline(config)
    pipeline.fit(x_train, y_train)

    val_probs = pipeline.predict_proba(x_val)[:, 1]
    val_preds = (val_probs >= 0.5).astype(int)
    train_probs = pipeline.predict_proba(x_train)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_val, val_preds)),
        "roc_auc": float(roc_auc_score(y_val, val_probs)),
        "f1": float(f1_score(y_val, val_preds, zero_division=0)),
        "log_loss": float(log_loss(y_val, val_probs)),
    }

    reference_stats = _compute_reference_stats(x_train, train_probs, config.n_psi_bins)

    metadata_core = {
        "code_version": __version__,
        "dataset_hash": dataset_hash,
        "config": asdict(config),
        "metrics": metrics,
        "features": list(ALL_FEATURES),
        "reference_stats": reference_stats,
    }
    canonical = json.dumps(metadata_core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    metadata_hash = hashlib.sha256(canonical).hexdigest()
    metadata = {**metadata_core, "metadata_hash": metadata_hash}

    model_path = output_dir / "model.joblib"
    metadata_path = output_dir / "metadata.json"
    card_path = output_dir / "MODEL_CARD.md"

    joblib.dump(pipeline, model_path)
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    card_path.write_text(render_model_card(metadata), encoding="utf-8")

    return {
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
        "model_card_path": str(card_path),
        "metadata": metadata,
    }
