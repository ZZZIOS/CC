"""FastAPI service for AutoML runs, datasets, and downloadable results."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from . import store as storage
from .reconciler import TERMINAL_STATES, resolve_status
from .runs import RUN_ID_RE, RunSpec, runner_from_env
from .schemas import PredictRequest

_state: dict[str, Any] = {"runner": None, "ready": False}
HTTP_REQUESTS = Counter(
    "survnas_http_requests_total", "HTTP requests", ["method", "path", "status"])
HTTP_LATENCY = Histogram(
    "survnas_http_request_seconds", "HTTP request latency", ["method", "path"])


class RunCreate(BaseModel):
    population: int = 8
    top_k: int = 3
    lf_epochs: int = 2
    epochs: int = 15
    seed: int = 42
    ttl_seconds_after_finished: int = 10
    dataset_id: str | None = None


def _require_run_id(run_id: str) -> str:
    if not RUN_ID_RE.match(run_id):
        raise HTTPException(status_code=400, detail="invalid run id")
    return run_id


def _startup():
    backend_name = storage.backend_name()
    storage.ensure()
    _state["runner"] = runner_from_env(backend_name)
    _state["ready"] = True


def _shutdown():
    _state["ready"] = False
    runner = _state.get("runner")
    _state["runner"] = None
    if runner is not None:
        try:
            runner.close()
        except Exception:
            pass
    try:
        storage.close()
    except Exception:
        pass


@asynccontextmanager
async def _lifespan(app):
    _startup()
    try:
        yield
    finally:
        _shutdown()


app = FastAPI(title="survnas", version="0.1.0", lifespan=_lifespan)


@app.middleware("http")
async def _metrics_middleware(request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    route = request.scope.get("route")
    template = getattr(route, "path", None) if route is not None else None
    path = template or "__unmatched__"
    HTTP_REQUESTS.labels(request.method, path, str(response.status_code)).inc()
    HTTP_LATENCY.labels(request.method, path).observe(time.perf_counter() - started)
    return response


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    if not _state.get("ready"):
        raise HTTPException(status_code=503, detail="service not ready")
    try:
        storage.healthcheck()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"storage unavailable: {exc}") from exc
    return {"status": "ready"}


@app.get("/metrics")
def metrics_endpoint():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


async def _forward_predict(payload: dict) -> dict:
    base = os.environ.get("INFERENCE_URL", "http://survival-inference:8000").rstrip("/")
    timeout = float(os.environ.get("INFERENCE_TIMEOUT", "30"))
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(f"{base}/predict", json=payload)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"inference service unavailable: {exc}") from exc
    if response.status_code >= 500:
        detail = response.text
        try:
            detail = response.json().get("detail", detail)
        except Exception:
            pass
        raise HTTPException(status_code=502, detail=detail)
    if response.status_code >= 400:
        detail = response.text
        try:
            detail = response.json().get("detail", detail)
        except Exception:
            pass
        raise HTTPException(status_code=response.status_code, detail=detail)
    try:
        return response.json()
    except Exception as exc:
        raise HTTPException(status_code=502, detail="invalid inference response") from exc


@app.post("/predict")
async def predict(req: PredictRequest):
    return await _forward_predict(req.model_dump())


@app.get("/v1/runs")
def list_runs():
    return {"runs": storage.list_run_records()}


@app.post("/v1/runs", status_code=202)
def create_run(req: RunCreate):
    runner = _state.get("runner")
    if runner is None:
        raise HTTPException(status_code=503, detail="run controller unavailable")
    run_id = uuid.uuid4().hex[:12]
    dataset_id = req.dataset_id or storage.default_dataset_id()
    if not dataset_id:
        raise HTTPException(
            status_code=400,
            detail="dataset_id is required: upload a dataset first (no default dataset is configured)",
        )
    manifest = storage.get_dataset(dataset_id)
    if manifest is None:
        raise HTTPException(status_code=404, detail="unknown dataset")
    dataset_s3_key = manifest.get("s3_key")
    if dataset_s3_key:
        dataset_path = manifest.get("path") or "/data/gbsg2.csv"
        run_s3_prefix = f"runs/{run_id}"
    else:
        dataset_path = manifest.get("path") or f"/artifacts/datasets/{dataset_id}/data.csv"
        run_s3_prefix = None
    try:
        spec = RunSpec(**req.model_dump(exclude={"dataset_id"}),
                       dataset_path=dataset_path,
                       dataset_s3_key=dataset_s3_key,
                       run_s3_prefix=run_s3_prefix).validate()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        job = runner.create(run_id, spec)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"run controller unavailable: {exc}") from exc
    record = {"run_id": run_id, "job": job, "state": "submitted",
              "artifact": storage.artifact_uri(run_id),
              "dataset_id": dataset_id, "spec": spec.__dict__}
    storage.write_run_record(record)
    return record


@app.get("/v1/runs/{run_id}")
def get_run(run_id: str):
    _require_run_id(run_id)
    record = storage.read_run_record(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="unknown run")
    if record.get("state") in TERMINAL_STATES:
        return record
    runner = _state.get("runner")
    if runner is None:
        raise HTTPException(status_code=503, detail="run controller unavailable")
    try:
        status = runner.status(run_id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"run controller unavailable: {exc}") from exc
    updated = resolve_status(record, status, storage)
    if updated != record:
        latest = storage.read_run_record(run_id)
        if latest is None:
            return updated
        if latest != record:
            return latest
        storage.write_run_record(updated)
    return updated


@app.delete("/v1/runs/{run_id}", status_code=204)
def delete_run(run_id: str, purge: bool = False):
    _require_run_id(run_id)
    record = storage.read_run_record(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="unknown run")
    runner = _state.get("runner")
    if runner is None:
        raise HTTPException(status_code=503, detail="run controller unavailable")
    try:
        runner.delete(run_id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"run controller unavailable: {exc}") from exc
    record = {**record, "state": "deleted", "reason": "deleted by user"}
    storage.write_run_record(record)
    if purge:
        storage.purge_run(run_id)
    return None


@app.post("/v1/datasets", status_code=201)
async def upload_dataset(file: UploadFile = File(...)):
    limit = 20 * 1024 * 1024
    content = await file.read(limit + 1)
    if len(content) > limit:
        raise HTTPException(status_code=413, detail="dataset exceeds 20 MiB")
    try:
        return storage.store_dataset(content)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"invalid dataset: {exc}") from exc


@app.get("/v1/datasets")
def list_datasets():
    return {"datasets": storage.list_datasets()}


@app.get("/v1/datasets/{dataset_id}")
def get_dataset(dataset_id: str):
    manifest = storage.get_dataset(dataset_id)
    if manifest is None:
        raise HTTPException(status_code=404, detail="unknown dataset")
    return manifest


@app.delete("/v1/datasets/{dataset_id}", status_code=204)
def delete_dataset(dataset_id: str):
    if dataset_id == storage.default_dataset_id():
        raise HTTPException(status_code=409, detail="default dataset cannot be deleted")
    try:
        deleted = storage.delete_dataset(dataset_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="unknown dataset")
    return None


@app.get("/v1/runs/{run_id}/metrics")
def run_metrics(run_id: str):
    _require_run_id(run_id)
    try:
        return storage.metrics(run_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="run metrics not found") from exc


@app.get("/v1/runs/{run_id}/artifacts")
def run_artifacts(run_id: str):
    _require_run_id(run_id)
    items = storage.list_artifacts(run_id)
    if not items:
        raise HTTPException(status_code=404, detail="run artifacts not found")
    return {"run_id": run_id, "artifacts": items}


def _stream_body(body):
    while True:
        chunk = body.read(1024 * 1024)
        if not chunk:
            break
        yield chunk


@app.get("/v1/runs/{run_id}/artifacts/{name:path}")
def download_artifact(run_id: str, name: str):
    _require_run_id(run_id)
    try:
        body, size = storage.open_artifact(run_id, name)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail="artifact not found") from exc
    return StreamingResponse(
        _stream_body(body),
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f'attachment; filename="{Path(name).name}"',
            "Content-Length": str(size),
        },
    )


@app.get("/v1/runs/{run_id}/logs")
def run_logs(run_id: str, tail: int = 500):
    _require_run_id(run_id)
    record = storage.read_run_record(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="unknown run")
    runner = _state.get("runner")
    if runner is None:
        raise HTTPException(status_code=503, detail="run controller unavailable")
    try:
        return {"run_id": run_id, "logs": runner.logs(run_id, tail_lines=min(max(tail, 1), 2000))}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="run log not found") from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"logs unavailable: {exc}") from exc


def main():
    import uvicorn
    uvicorn.run("survnas_api.api:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
