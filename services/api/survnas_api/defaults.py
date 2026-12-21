"""Shared configuration defaults for the local and cloud storage backends."""
from __future__ import annotations

import os
from pathlib import Path

DEFAULT_DATASET_ID = "gbsg2"
COMPLETE_MARKER = "_SUCCESS"


def default_dataset_path() -> Path | None:
    candidates: list[Path] = []
    configured = os.environ.get("DEFAULT_DATASET_PATH")
    if configured:
        candidates.append(Path(configured))
    candidates.extend([
        Path("/app/data/gbsg2.csv"),
        Path.cwd() / "data" / "gbsg2.csv",
    ])
    candidates.extend(parent / "data" / "gbsg2.csv" for parent in Path(__file__).resolve().parents)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None
