"""Stateless inference service: loads model artifacts and serves /predict."""
from __future__ import annotations

import io
import os
import re
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from survival.model import DEVICE, SurvivalMLP, predict_survival

from .schemas import PredictRequest

MODEL_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

app = FastAPI(title="survnas-inference", version="0.1.0")
_model_cache: dict[str, tuple[dict, object]] = {}
_model_lock = threading.Lock()


class HealthResponse(BaseModel):
    status: str


def _s3_model_bytes(model_id: str, bucket: str) -> bytes:
    import boto3
    from botocore.config import Config

    client = boto3.client(
        "s3",
        endpoint_url=os.environ.get("S3_ENDPOINT") or None,
        region_name=os.environ.get("S3_REGION", "us-east-1"),
        aws_access_key_id=os.environ.get("S3_ACCESS_KEY"),
        aws_secret_access_key=os.environ.get("S3_SECRET_KEY"),
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )
    try:
        obj = client.get_object(Bucket=bucket, Key=f"runs/{model_id}/model.joblib")
    except Exception as exc:
        raise FileNotFoundError(f"model {model_id}") from exc
    return obj["Body"].read()


def _local_model_bytes(model_id: str) -> bytes:
    root = Path(os.environ.get("ARTIFACT_ROOT", "runs")).resolve()
    path = (root / "runs" / model_id / "model.joblib").resolve()
    if root not in path.parents or not path.is_file():
        raise FileNotFoundError(f"model {model_id}")
    return path.read_bytes()


def _read_model(model_id: str) -> bytes:
    if not MODEL_ID_RE.match(model_id):
        raise FileNotFoundError(model_id)
    bucket = os.environ.get("S3_BUCKET")
    if bucket:
        return _s3_model_bytes(model_id, bucket)
    return _local_model_bytes(model_id)


def _get_model(model_id: str):
    with _model_lock:
        cached = _model_cache.get(model_id)
    if cached is not None:
        return cached
    raw = _read_model(model_id)
    bundle = joblib.load(io.BytesIO(raw))
    model = SurvivalMLP(int(bundle["d_in"]), bundle["arch"], bundle["n_bins"]).to(DEVICE)
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    with _model_lock:
        if len(_model_cache) >= 8:
            _model_cache.pop(next(iter(_model_cache)))
        _model_cache[model_id] = (bundle, model)
    return bundle, model


@app.get("/health", response_model=HealthResponse)
def health():
    return {"status": "ok"}


@app.get("/ready", response_model=HealthResponse)
def ready():
    return {"status": "ready"}


@app.post("/predict")
def predict(req: PredictRequest):
    try:
        bundle, model = _get_model(req.model_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="model not found") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"failed to load model: {exc}") from exc
    try:
        frame = pd.DataFrame(req.records)
        x = bundle["encoder"].transform(frame)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"invalid records: {exc}") from exc
    if req.grid is None:
        grid = np.asarray(bundle["grid"], float)
    else:
        grid = np.asarray(req.grid, float)
        if len(grid) > 200 or np.any(grid < 0) or np.any(np.diff(grid) <= 0):
            raise HTTPException(status_code=422, detail="grid must be positive, increasing, <=200 points")
    try:
        surv = predict_survival(
            model, torch.as_tensor(x, dtype=torch.float32), grid,
            cox_baseline=bundle.get("cox_baseline"),
            bin_edges=np.asarray(bundle["bin_edges"], float),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail="inference failed") from exc
    risk = (1.0 - surv[:, -1]).tolist()
    return {
        "model_id": req.model_id,
        "model_version": bundle["model_version"],
        "grid": grid.tolist(),
        "risk": risk,
        "survival": surv.tolist(),
    }
