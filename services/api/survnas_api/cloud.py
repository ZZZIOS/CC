"""PostgreSQL metadata and S3/MinIO blob storage for the scalable backend."""
from __future__ import annotations

import hashlib
import json
import os
import threading
from contextlib import contextmanager
from pathlib import Path

from .datasets import validate_survival_csv
from .defaults import COMPLETE_MARKER, DEFAULT_DATASET_ID, default_dataset_path

try:
    import boto3
    from botocore.config import Config
    from botocore.exceptions import ClientError
except Exception as _boto_exc:  # training image / local dev may not need S3 SDK
    boto3 = None
    Config = None
    ClientError = Exception
    _BOTO_ERROR: Exception | None = _boto_exc
else:
    _BOTO_ERROR = None

try:
    import psycopg
    from psycopg.rows import dict_row
except Exception as _psycopg_exc:  # training image has no database client
    psycopg = None
    dict_row = None
    _PSYCOPG_ERROR: Exception | None = _psycopg_exc
else:
    _PSYCOPG_ERROR = None

try:
    from psycopg_pool import ConnectionPool
except Exception as _pool_exc:
    ConnectionPool = None
    _POOL_ERROR: Exception | None = _pool_exc
else:
    _POOL_ERROR = None

_ENSURED = False
_ENSURE_LOCK = threading.Lock()
_POOL = None
_POOL_LOCK = threading.Lock()
_S3 = None


def validate() -> None:
    missing_env = [name for name in ("DATABASE_URL", "S3_BUCKET")
                   if not os.environ.get(name)]
    if missing_env:
        raise RuntimeError(
            "cloud storage is not fully configured; missing environment variables: "
            + ", ".join(missing_env)
        )
    missing_packages = []
    if boto3 is None:
        missing_packages.append(f"boto3 ({_BOTO_ERROR})")
    if psycopg is None:
        missing_packages.append(f"psycopg ({_PSYCOPG_ERROR})")
    if ConnectionPool is None:
        missing_packages.append(f"psycopg-pool ({_POOL_ERROR})")
    if missing_packages:
        raise RuntimeError(
            "cloud storage requires Python packages: "
            + ", ".join(missing_packages)
        )


def enabled() -> bool:
    return bool(boto3 is not None and psycopg is not None
                and ConnectionPool is not None
                and os.environ.get("DATABASE_URL") and os.environ.get("S3_BUCKET"))


def bucket() -> str:
    return os.environ["S3_BUCKET"]


def s3_client():
    global _S3
    if boto3 is None:
        raise RuntimeError(f"boto3 is not installed: {_BOTO_ERROR}")
    if _S3 is None:
        endpoint = os.environ.get("S3_ENDPOINT") or None
        _S3 = boto3.client(
            "s3",
            endpoint_url=endpoint,
            region_name=os.environ.get("S3_REGION", "us-east-1"),
            aws_access_key_id=os.environ.get("S3_ACCESS_KEY"),
            aws_secret_access_key=os.environ.get("S3_SECRET_KEY"),
            config=Config(signature_version="s3v4",
                          s3={"addressing_style": "path"}),
        )
    return _S3


def _pool():
    global _POOL
    validate()
    if _POOL is None:
        with _POOL_LOCK:
            if _POOL is None:
                max_size = int(os.environ.get("DB_POOL_MAX_SIZE", "10"))
                timeout = float(os.environ.get("DB_POOL_TIMEOUT", "10"))
                pool = ConnectionPool(
                    conninfo=os.environ["DATABASE_URL"],
                    min_size=1,
                    max_size=max_size,
                    timeout=timeout,
                    kwargs={"row_factory": dict_row},
                    open=False,
                )
                pool.open(wait=True, timeout=timeout)
                _POOL = pool
    return _POOL


@contextmanager
def _connection():
    with _pool().connection() as conn:
        yield conn


def close() -> None:
    global _POOL
    with _POOL_LOCK:
        pool, _POOL = _POOL, None
    if pool is not None:
        pool.close()


def healthcheck() -> bool:
    validate()
    with _connection() as conn:
        conn.execute("SELECT 1").fetchone()
    s3_client().head_bucket(Bucket=bucket())
    return True


def ensure():
    global _ENSURED
    if _ENSURED:
        return
    with _ENSURE_LOCK:
        if _ENSURED:
            return
        validate()
        _init_schema()
        _ensure_bucket()
        _seed_default()
        _ENSURED = True


def _init_schema():
    statements = [
        """CREATE TABLE IF NOT EXISTS datasets (
            dataset_id TEXT PRIMARY KEY,
            manifest TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )""",
        """CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY,
            record TEXT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )""",
    ]
    with _connection() as conn:
        for statement in statements:
            conn.execute(statement)


def _ensure_bucket():
    s3 = s3_client()
    name = bucket()
    try:
        s3.head_bucket(Bucket=name)
        return
    except Exception:
        pass
    kwargs = {"Bucket": name}
    region = os.environ.get("S3_REGION", "us-east-1")
    if region != "us-east-1" and not os.environ.get("S3_ENDPOINT"):
        kwargs["CreateBucketConfiguration"] = {"LocationConstraint": region}
    try:
        s3.create_bucket(**kwargs)
    except Exception:
        s3.head_bucket(Bucket=name)


def _seed_default():
    path = default_dataset_path()
    if path is None:
        return
    _store_dataset(path.read_bytes(), dataset_id=DEFAULT_DATASET_ID)


def delete_dataset(dataset_id: str) -> bool:
    ensure()
    if dataset_id == DEFAULT_DATASET_ID:
        raise ValueError("default dataset cannot be deleted")
    if (not dataset_id
            or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
                   for ch in dataset_id)):
        return False
    prefix = f"datasets/{dataset_id}/"
    s3 = s3_client()
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket(), Prefix=prefix):
        keys = [{"Key": obj["Key"]} for obj in page.get("Contents", [])]
        if keys:
            s3.delete_objects(Bucket=bucket(), Delete={"Objects": keys})
    with _connection() as conn:
        cur = conn.execute("DELETE FROM datasets WHERE dataset_id = %s", (dataset_id,))
        return cur.rowcount > 0


def default_dataset_id() -> str | None:
    ensure()
    return DEFAULT_DATASET_ID if _manifest(DEFAULT_DATASET_ID) else None


def _manifest(dataset_id: str) -> dict | None:
    with _connection() as conn:
        row = conn.execute(
            "SELECT manifest FROM datasets WHERE dataset_id = %s", (dataset_id,)
        ).fetchone()
    return json.loads(row["manifest"]) if row else None


def _store_dataset(content: bytes, dataset_id: str | None = None) -> dict:
    digest = hashlib.sha256(content).hexdigest()
    did = dataset_id or digest[:16]
    existing = _manifest(did)
    if existing:
        return existing
    meta = validate_survival_csv(content)
    key = f"datasets/{did}/data.csv"
    s3 = s3_client()
    s3.put_object(Bucket=bucket(), Key=key, Body=content,
                  ContentType="text/csv")
    manifest = {
        "dataset_id": did,
        "sha256": digest,
        "rows": meta["rows"],
        "columns": meta["columns"],
        "event_rate": meta["event_rate"],
        "status": "valid",
        "path": f"s3://{bucket()}/{key}",
        "s3_key": key,
    }
    s3.put_object(Bucket=bucket(), Key=f"datasets/{did}/manifest.json",
                  Body=json.dumps(manifest).encode(),
                  ContentType="application/json")
    with _connection() as conn:
        conn.execute(
            """INSERT INTO datasets(dataset_id, manifest) VALUES (%s, %s)
               ON CONFLICT(dataset_id) DO UPDATE SET manifest = EXCLUDED.manifest""",
            (did, json.dumps(manifest)),
        )
    return manifest


def store_dataset(content: bytes) -> dict:
    ensure()
    return _store_dataset(content)


def get_dataset(dataset_id: str) -> dict | None:
    ensure()
    return _manifest(dataset_id)


def list_datasets() -> list[dict]:
    ensure()
    with _connection() as conn:
        rows = conn.execute(
            "SELECT manifest FROM datasets ORDER BY dataset_id"
        ).fetchall()
    return [json.loads(row["manifest"]) for row in rows]


def write_run_record(record: dict):
    ensure()
    payload = json.dumps(record)
    with _connection() as conn:
        conn.execute(
            """INSERT INTO runs(run_id, record, updated_at) VALUES (%s, %s, now())
               ON CONFLICT(run_id) DO UPDATE SET record = EXCLUDED.record,
               updated_at = now()""",
            (record["run_id"], payload),
        )


def read_run_record(run_id: str) -> dict | None:
    ensure()
    with _connection() as conn:
        row = conn.execute(
            "SELECT record FROM runs WHERE run_id = %s", (run_id,)
        ).fetchone()
    return json.loads(row["record"]) if row else None


def list_run_records() -> list[dict]:
    ensure()
    with _connection() as conn:
        rows = conn.execute(
            "SELECT record FROM runs ORDER BY created_at DESC"
        ).fetchall()
    return [json.loads(row["record"]) for row in rows]


def artifact_uri(run_id: str) -> str:
    return f"s3://{bucket()}/runs/{run_id}"


def run_dir(run_id: str) -> str:
    return artifact_uri(run_id)


def list_artifacts(run_id: str) -> list[dict]:
    ensure()
    prefix = f"runs/{run_id}/"
    out = []
    paginator = s3_client().get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket(), Prefix=prefix):
        for obj in page.get("Contents", []):
            name = obj["Key"][len(prefix):]
            if name == COMPLETE_MARKER:
                continue
            out.append({"name": name, "size": obj["Size"]})
    return sorted(out, key=lambda item: item["name"])


def run_completed(run_id: str) -> bool:
    ensure()
    key = f"runs/{run_id}/{COMPLETE_MARKER}"
    try:
        s3_client().head_object(Bucket=bucket(), Key=key)
    except ClientError:
        return False
    return True


def open_artifact(run_id: str, name: str):
    ensure()
    clean = name.lstrip("/")
    if ".." in Path(clean).parts:
        raise ValueError("path escapes storage root")
    key = f"runs/{run_id}/{clean}"
    try:
        obj = s3_client().get_object(Bucket=bucket(), Key=key)
    except ClientError as exc:
        raise FileNotFoundError(name) from exc
    return obj["Body"], obj["ContentLength"]


def metrics(run_id: str) -> dict:
    ensure()
    key = f"runs/{run_id}/search-results.json"
    try:
        obj = s3_client().get_object(Bucket=bucket(), Key=key)
    except ClientError as exc:
        raise FileNotFoundError("search-results.json") from exc
    return json.loads(obj["Body"].read())


def read_model(model_id: str) -> bytes:
    ensure()
    key = f"runs/{model_id}/model.joblib"
    try:
        obj = s3_client().get_object(Bucket=bucket(), Key=key)
    except ClientError as exc:
        raise FileNotFoundError(f"model {model_id}") from exc
    return obj["Body"].read()


def purge_run(run_id: str):
    ensure()
    prefix = f"runs/{run_id}/"
    s3 = s3_client()
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket(), Prefix=prefix):
        keys = [{"Key": obj["Key"]} for obj in page.get("Contents", [])]
        if keys:
            s3.delete_objects(Bucket=bucket(), Delete={"Objects": keys})
    with _connection() as conn:
        conn.execute("DELETE FROM runs WHERE run_id = %s", (run_id,))
