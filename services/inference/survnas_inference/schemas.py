"""Shared request schemas for the API gateway and inference service."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    records: list[dict[str, Any]] = Field(min_length=1)
    grid: list[float] | None = None
