"""Tests for deterministic training and SHA-256 verified model registry."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from modelserve.registry import ModelRegistry, RegistryError, RegistryIntegrityError
from modelserve.train import TrainConfig, train_model


def test_training_determinism(tmp_path: Path) -> None:
    r1 = train_model(tmp_path / "run1", TrainConfig(n_samples=400, seed=99))
    r2 = train_model(tmp_path / "run2", TrainConfig(n_samples=400, seed=99))
    assert r1["metadata"]["metadata_hash"] == r2["metadata"]["metadata_hash"]
    assert r1["metadata"]["dataset_hash"] == r2["metadata"]["dataset_hash"]
    assert r1["metadata"]["metrics"] == r2["metadata"]["metrics"]
    assert (tmp_path / "run1" / "MODEL_CARD.md").exists()


def test_registry_register_promote_rollback(tmp_path: Path) -> None:
    t1 = train_model(tmp_path / "t1", TrainConfig(n_samples=300, seed=1))
    t2 = train_model(tmp_path / "t2", TrainConfig(n_samples=300, seed=2))

    reg = ModelRegistry(tmp_path / "reg")
    reg.register(
        "1.0.0",
        Path(t1["model_path"]),
        Path(t1["metadata_path"]),
        Path(t1["model_card_path"]),
        stage="production",
    )
    reg.register(
        "1.1.0",
        Path(t2["model_path"]),
        Path(t2["metadata_path"]),
        Path(t2["model_card_path"]),
        stage="staging",
    )
    assert reg.get_production_version() == "1.0.0"

    reg.promote("1.1.0")
    assert reg.get_production_version() == "1.1.0"
    ver, model, meta = reg.load_model()
    assert ver == "1.1.0"
    assert meta["config"]["seed"] == 2

    reg.rollback()
    assert reg.get_production_version() == "1.0.0"
    ver_rb, _, meta_rb = reg.load_model()
    assert ver_rb == "1.0.0"
    assert meta_rb["config"]["seed"] == 1


def test_registry_refuses_tampered_model(tmp_path: Path) -> None:
    t1 = train_model(tmp_path / "t1", TrainConfig(n_samples=300, seed=1))
    reg = ModelRegistry(tmp_path / "reg")
    reg.register("1.0.0", Path(t1["model_path"]), Path(t1["metadata_path"]), stage="production")

    # Tamper with model artifact bytes
    artifact = tmp_path / "reg" / "v1.0.0" / "model.joblib"
    artifact.write_bytes(b"corrupted-pickle-payload")

    with pytest.raises(RegistryIntegrityError, match="SHA-256 mismatch"):
        reg.load_model("1.0.0")


def test_registry_blocks_path_traversal(tmp_path: Path) -> None:
    t1 = train_model(tmp_path / "t1", TrainConfig(n_samples=300, seed=1))
    reg = ModelRegistry(tmp_path / "reg")
    reg.register("1.0.0", Path(t1["model_path"]), Path(t1["metadata_path"]), stage="production")

    manifest_path = tmp_path / "reg" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["models"]["1.0.0"]["model_relpath"] = "../t1/model.joblib"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(RegistryIntegrityError, match="outside registry"):
        reg.load_model("1.0.0")


def test_registry_rollback_without_history_raises(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "reg")
    with pytest.raises(RegistryError, match="No previous version"):
        reg.rollback()
