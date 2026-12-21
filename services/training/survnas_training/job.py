"""Training Job wrapper: download dataset from S3, train, upload artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from .s3 import bucket as s3_bucket, client as s3_client

COMPLETE_MARKER = "_SUCCESS"


def _manifest_key(dataset_key: str) -> str:
    parent = dataset_key.rsplit("/", 1)[0]
    return f"{parent}/manifest.json"


def download_verified(dataset_key: str, dest: Path, s3=None, bucket: str | None = None) -> Path:
    """Download a dataset object and verify it against the S3 manifest SHA-256."""
    s3 = s3 or s3_client()
    bucket = bucket or s3_bucket()
    try:
        manifest_obj = s3.get_object(Bucket=bucket, Key=_manifest_key(dataset_key))
        manifest = json.loads(manifest_obj["Body"].read())
    except Exception as exc:
        raise RuntimeError(f"dataset manifest is unavailable for {dataset_key}: {exc}") from exc
    expected = manifest.get("sha256")
    if not expected:
        raise RuntimeError(f"dataset manifest for {dataset_key} has no sha256")
    dest.parent.mkdir(parents=True, exist_ok=True)
    s3.download_file(bucket, dataset_key, str(dest))
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    if digest != expected:
        dest.unlink(missing_ok=True)
        raise RuntimeError(
            f"dataset checksum mismatch for {dataset_key}: expected {expected}, got {digest}"
        )
    return dest


def upload_artifacts(prefix: str, source: Path, s3=None, bucket: str | None = None) -> int:
    """Upload all training artifacts and only then write the completion marker."""
    s3 = s3 or s3_client()
    bucket = bucket or s3_bucket()
    prefix = prefix.rstrip("/")
    count = 0
    for path in sorted(source.rglob("*")):
        if path.is_file() and path.name != COMPLETE_MARKER:
            relative = path.relative_to(source).as_posix()
            s3.upload_file(str(path), bucket, f"{prefix}/{relative}")
            count += 1
    s3.put_object(Bucket=bucket, Key=f"{prefix}/{COMPLETE_MARKER}", Body=b"")
    return count


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-key", required=True)
    ap.add_argument("--output-prefix", required=True)
    ap.add_argument("--population", type=int, default=6)
    ap.add_argument("--generations", type=int, default=2)
    ap.add_argument("--keep-fraction", type=float, default=0.5)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--lf-epochs", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-bins", type=int, default=15)
    args = ap.parse_args(argv)

    work = Path(os.environ.get("WORK_DIR", "/work"))
    work.mkdir(parents=True, exist_ok=True)
    dataset_path = work / "data.csv"
    out_dir = work / "out"
    download_verified(args.dataset_key, dataset_path)

    from .train import main as train_main

    train_argv = [
        "--csv", str(dataset_path),
        "--out", str(out_dir),
        "--population", str(args.population),
        "--generations", str(args.generations),
        "--keep-fraction", str(args.keep_fraction),
        "--lf-epochs", str(args.lf_epochs),
        "--epochs", str(args.epochs),
        "--folds", str(args.folds),
        "--seed", str(args.seed),
        "--n-bins", str(args.n_bins),
    ]
    if args.top_k is not None:
        train_argv.extend(["--top-k", str(args.top_k)])
    train_main(train_argv)
    upload_artifacts(args.output_prefix, out_dir)
    print(f"uploaded artifacts to s3://{s3_bucket()}/{args.output_prefix.rstrip('/')}")


if __name__ == "__main__":
    main()
