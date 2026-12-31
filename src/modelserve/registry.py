"""Local filesystem model registry with SHA-256 verification and atomic stages."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import joblib

Stage = Literal["staging", "production", "archived"]
SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")


class RegistryError(Exception):
    """Base error for model registry operations."""


class RegistryIntegrityError(RegistryError):
    """Raised when a model artifact fails path or SHA-256 verification."""


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelRegistry:
    """Filesystem-backed semantic-version model registry.

    Models are loaded ONLY from within this registry directory after verifying
    their SHA-256 digest against the manifest. Loading pickle/joblib files from
    untrusted paths is unsafe and explicitly blocked.
    """

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root_dir / "manifest.json"
        if not self.manifest_path.exists():
            self._write_manifest({"models": {}, "production": None, "history": []})

    def _read_manifest(self) -> dict[str, Any]:
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def _write_manifest(self, data: dict[str, Any]) -> None:
        tmp_path = self.root_dir / "manifest.json.tmp"
        tmp_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_path, self.manifest_path)

    def _ensure_within_registry(self, path: Path) -> Path:
        resolved = path.resolve()
        try:
            resolved.relative_to(self.root_dir)
        except ValueError as exc:
            raise RegistryIntegrityError(
                f"Refusing to access artifact outside registry: {resolved}"
            ) from exc
        return resolved

    def register(
        self,
        version: str,
        model_path: Path,
        metadata_path: Path,
        model_card_path: Path | None = None,
        stage: Stage = "staging",
    ) -> dict[str, Any]:
        """Register a trained model version and record its SHA-256 digest."""
        if not SEMVER_RE.match(version):
            raise ValueError(f"Version must follow semantic versioning X.Y.Z, got {version!r}")
        manifest = self._read_manifest()
        if version in manifest["models"]:
            raise RegistryError(f"Version {version} is already registered")

        ver_dir = self.root_dir / f"v{version}"
        ver_dir.mkdir(parents=True, exist_ok=True)

        dst_model = ver_dir / "model.joblib"
        dst_meta = ver_dir / "metadata.json"
        shutil.copy2(model_path, dst_model)
        shutil.copy2(metadata_path, dst_meta)
        if model_card_path and Path(model_card_path).exists():
            shutil.copy2(model_card_path, ver_dir / "MODEL_CARD.md")

        sha256 = compute_file_sha256(dst_model)
        entry = {
            "version": version,
            "stage": stage,
            "sha256": sha256,
            "model_relpath": str(dst_model.relative_to(self.root_dir)),
            "metadata_relpath": str(dst_meta.relative_to(self.root_dir)),
            "created_at": datetime.now(UTC).isoformat(),
        }
        manifest["models"][version] = entry
        if stage == "production":
            prev = manifest.get("production")
            if prev and prev in manifest["models"]:
                manifest["models"][prev]["stage"] = "archived"
                manifest["history"].append(prev)
            manifest["production"] = version
        self._write_manifest(manifest)
        return entry

    def list_models(self) -> list[dict[str, Any]]:
        """Return all registered model entries."""
        manifest = self._read_manifest()
        return list(manifest["models"].values())

    def get_production_version(self) -> str | None:
        """Return the current production version, if any."""
        return self._read_manifest().get("production")

    def promote(self, version: str) -> dict[str, Any]:
        """Atomically promote a registered version to production."""
        manifest = self._read_manifest()
        if version not in manifest["models"]:
            raise RegistryError(f"Unknown model version: {version}")

        # Verify integrity before promoting
        self._verify_entry(manifest["models"][version])

        prev = manifest.get("production")
        if prev and prev != version and prev in manifest["models"]:
            manifest["models"][prev]["stage"] = "archived"
            manifest["history"].append(prev)

        manifest["models"][version]["stage"] = "production"
        manifest["production"] = version
        self._write_manifest(manifest)
        return manifest["models"][version]

    def rollback(self) -> dict[str, Any]:
        """Atomically roll back production to the previous archived version."""
        manifest = self._read_manifest()
        history: list[str] = manifest.get("history", [])
        if not history:
            raise RegistryError("No previous version available for rollback")

        target = history.pop()
        if target not in manifest["models"]:
            raise RegistryError(f"Rollback target {target} missing from manifest")

        self._verify_entry(manifest["models"][target])
        current = manifest.get("production")
        if current and current in manifest["models"]:
            manifest["models"][current]["stage"] = "archived"

        manifest["models"][target]["stage"] = "production"
        manifest["production"] = target
        manifest["history"] = history
        self._write_manifest(manifest)
        return manifest["models"][target]

    def _verify_entry(self, entry: dict[str, Any]) -> tuple[Path, Path]:
        model_path = self._ensure_within_registry(self.root_dir / entry["model_relpath"])
        meta_path = self._ensure_within_registry(self.root_dir / entry["metadata_relpath"])
        if not model_path.exists() or not meta_path.exists():
            raise RegistryIntegrityError(f"Missing artifact files for version {entry['version']}")
        actual_hash = compute_file_sha256(model_path)
        if actual_hash != entry["sha256"]:
            raise RegistryIntegrityError(
                f"SHA-256 mismatch for {entry['version']}: "
                f"expected {entry['sha256']}, got {actual_hash}"
            )
        return model_path, meta_path

    def load_model(self, version: str | None = None) -> tuple[str, Any, dict[str, Any]]:
        """Verify SHA-256 and load a model + metadata from the registry."""
        manifest = self._read_manifest()
        target_ver = version or manifest.get("production")
        if not target_ver:
            raise RegistryError("No production model is currently registered")
        if target_ver not in manifest["models"]:
            raise RegistryError(f"Unknown model version: {target_ver}")

        entry = manifest["models"][target_ver]
        model_path, meta_path = self._verify_entry(entry)
        model = joblib.load(model_path)
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        return target_ver, model, metadata
