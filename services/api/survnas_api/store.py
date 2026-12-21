"""Selects the local filesystem backend or the PostgreSQL + S3 backend.

The selection is explicit and fail-fast:
- ``STORAGE_BACKEND=local`` forces the local filesystem backend;
- ``STORAGE_BACKEND=cloud`` forces PostgreSQL + S3 and raises on misconfiguration;
- ``STORAGE_BACKEND=auto`` (default) chooses cloud as soon as either
  ``DATABASE_URL`` or ``S3_BUCKET`` is present, and then validates the whole
  cloud configuration instead of silently degrading to local storage.
"""
from __future__ import annotations

import os

from . import cloud, storage as _local

VALID_BACKENDS = ("auto", "local", "cloud")


def backend_name() -> str:
    mode = (os.environ.get("STORAGE_BACKEND") or "auto").strip().lower()
    if mode not in VALID_BACKENDS:
        raise RuntimeError(
            f"invalid STORAGE_BACKEND={mode!r}; expected one of {', '.join(VALID_BACKENDS)}"
        )
    if mode == "local":
        return "local"
    if mode == "cloud":
        return "cloud"
    cloud_requested = bool(os.environ.get("DATABASE_URL") or os.environ.get("S3_BUCKET"))
    return "cloud" if cloud_requested else "local"


def backend():
    if backend_name() == "cloud":
        cloud.validate()
        return cloud
    return _local


def __getattr__(name):
    return getattr(backend(), name)
