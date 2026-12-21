"""Local filesystem backend for datasets, run records, and artifacts."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
from pathlib import Path
from typing import Any

from .datasets import validate_survival_csv
from .defaults import COMPLETE_MARKER, DEFAULT_DATASET_ID, default_dataset_path

_ENSURE_LOCK = threading.Lock()
_ENSURED_ROOT: Path | None = None


def root() -> Path:
    return Path(os.environ.get("ARTIFACT_ROOT", "runs"))


def ensure():
    global _ENSURED_ROOT
    base = root()
    for name in ("datasets", "runs"):
        (base / name).mkdir(parents=True, exist_ok=True)
    resolved = base.resolve()
    if _ENSURED_ROOT == resolved:
        return
    with _ENSURE_LOCK:
        if _ENSURED_ROOT == resolved:
            return
        _seed_default()
        _ENSURED_ROOT = resolved


def close() -> None:
    return None


def healthcheck() -> bool:
    ensure()
    base = root()
    if not base.is_dir() or not os.access(base, os.W_OK):
        raise RuntimeError(f"local storage root is not writable: {base}")
    return True


def safe_child(base: Path, *parts: str) -> Path:
    base = base.resolve()
    path = base.joinpath(*parts).resolve()
    if path != base and base not in path.parents:
        raise ValueError("path escapes storage root")
    return path


def dataset_dir(dataset_id: str) -> Path:
    return safe_child(root() / "datasets", dataset_id)


def run_dir(run_id: str) -> Path:
    return safe_child(root() / "runs", run_id)


def _atomic_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


def _seed_default():
    path = default_dataset_path()
    if path is None:
        return
    _store_dataset(path.read_bytes(), dataset_id=DEFAULT_DATASET_ID)


def _store_dataset(content: bytes, dataset_id: str | None = None) -> dict:
    digest = hashlib.sha256(content).hexdigest()
    did = dataset_id or digest[:16]
    ddir = dataset_dir(did)
    manifest_path = ddir / "manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text())
    meta = validate_survival_csv(content)
    ddir.mkdir(parents=True, exist_ok=True)
    data_path = ddir / "data.csv"
    data_path.write_bytes(content)
    manifest = {
        "dataset_id": did,
        "sha256": digest,
        "rows": meta["rows"],
        "columns": meta["columns"],
        "event_rate": meta["event_rate"],
        "status": "valid",
        "path": str(data_path.resolve()),
    }
    _atomic_json(manifest_path, manifest)
    return manifest


def store_dataset(content: bytes) -> dict:
    ensure()
    return _store_dataset(content)


def get_dataset(dataset_id: str) -> dict | None:
    try:
        path = dataset_dir(dataset_id) / "manifest.json"
    except ValueError:
        return None
    return json.loads(path.read_text()) if path.exists() else None


def default_dataset_id() -> str | None:
    try:
        manifest = dataset_dir(DEFAULT_DATASET_ID) / "manifest.json"
    except ValueError:
        return None
    return DEFAULT_DATASET_ID if manifest.is_file() else None


def delete_dataset(dataset_id: str) -> bool:
    ensure()
    if dataset_id == DEFAULT_DATASET_ID:
        raise ValueError("default dataset cannot be deleted")
    if (not dataset_id
            or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
                   for ch in dataset_id)):
        return False
    try:
        ddir = dataset_dir(dataset_id)
    except ValueError:
        return False
    if not ddir.exists():
        return False
    shutil.rmtree(ddir)
    return True


def list_datasets() -> list[dict]:
    base = root() / "datasets"
    if not base.exists():
        return []
    out = []
    for path in sorted(base.glob("*/manifest.json")):
        try:
            out.append(json.loads(path.read_text()))
        except Exception:
            continue
    return out


def run_record_path(run_id: str) -> Path:
    return run_dir(run_id) / "run.json"


def write_run_record(record: dict):
    ensure()
    run_dir(record["run_id"]).mkdir(parents=True, exist_ok=True)
    _atomic_json(run_record_path(record["run_id"]), record)


def read_run_record(run_id: str) -> dict | None:
    try:
        path = run_record_path(run_id)
    except ValueError:
        return None
    return json.loads(path.read_text()) if path.exists() else None


def list_run_records() -> list[dict]:
    base = root() / "runs"
    if not base.exists():
        return []
    out = []
    for path in sorted(base.glob("*/run.json")):
        try:
            out.append(json.loads(path.read_text()))
        except Exception:
            continue
    return out


def list_artifacts(run_id: str) -> list[dict]:
    try:
        base = run_dir(run_id)
    except ValueError:
        return []
    if not base.exists():
        return []
    return [
        {"name": str(p.relative_to(base)), "size": p.stat().st_size}
        for p in sorted(base.rglob("*"))
        if p.is_file() and p.name not in ("run.json", COMPLETE_MARKER)
    ]


def run_completed(run_id: str) -> bool:
    try:
        return (run_dir(run_id) / COMPLETE_MARKER).is_file()
    except ValueError:
        return False


def artifact_path(run_id: str, name: str) -> Path:
    base = run_dir(run_id)
    path = safe_child(base, name)
    if not path.is_file():
        raise FileNotFoundError(name)
    return path


def artifact_uri(run_id: str) -> str:
    return str(run_dir(run_id))


def open_artifact(run_id: str, name: str):
    path = artifact_path(run_id, name)
    return path.open("rb"), path.stat().st_size


def purge_run(run_id: str):
    shutil.rmtree(run_dir(run_id), ignore_errors=True)


def read_model(model_id: str) -> bytes:
    path = run_dir(model_id) / "model.joblib"
    if not path.is_file():
        raise FileNotFoundError("model.joblib")
    return path.read_bytes()


def metrics(run_id: str) -> dict:
    path = run_dir(run_id) / "search-results.json"
    if not path.exists():
        raise FileNotFoundError("search-results.json")
    return json.loads(path.read_text())
