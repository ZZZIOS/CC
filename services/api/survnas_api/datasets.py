"""Lightweight CSV validation used by API/control-plane without ML dependencies."""
from __future__ import annotations

import csv
import io
import math


def validate_survival_csv(content: bytes) -> dict:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV must be UTF-8 encoded") from exc
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("CSV is empty")
    columns = list(reader.fieldnames)
    if "duration" not in columns or "event" not in columns:
        raise ValueError("CSV must contain duration and event columns")
    features = [column for column in columns if column not in ("duration", "event")]
    if not features:
        raise ValueError("CSV must contain at least one feature column")
    rows = 0
    events = 0
    for row in reader:
        if row.get(None):
            raise ValueError("CSV row has too many columns")
        duration_raw = row.get("duration")
        event_raw = row.get("event")
        if duration_raw is None or event_raw is None:
            raise ValueError("CSV row has too few columns")
        try:
            duration = float(duration_raw)
            event = float(event_raw)
        except ValueError as exc:
            raise ValueError("duration and event must be numeric") from exc
        if not math.isfinite(duration) or duration < 0:
            raise ValueError("duration must be non-negative and finite")
        if event not in (0.0, 1.0):
            raise ValueError("event must be 0 or 1")
        for column in features:
            value = row.get(column)
            if value is None or value == "":
                continue
            try:
                numeric = float(value)
            except ValueError:
                continue
            if math.isinf(numeric):
                raise ValueError("features must be finite after preprocessing")
        rows += 1
        events += int(event == 1.0)
    if rows == 0:
        raise ValueError("CSV has no data rows")
    if events < 10:
        raise ValueError("at least 10 observed events are required")
    return {
        "rows": rows,
        "columns": columns,
        "event_rate": events / rows,
    }
