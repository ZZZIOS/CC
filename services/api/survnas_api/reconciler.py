"""Single-replica run status reconciler.

Runs as a separate process/Deployment (``python -m survnas_api.reconciler``),
independent from the horizontally scaled API replicas.
"""
from __future__ import annotations

import logging
import os
import signal
import threading

from .runs import runner_from_env

log = logging.getLogger("survnas_api.reconciler")

TERMINAL_STATES = ("succeeded", "failed", "deleted")


def resolve_status(record: dict, status: dict, backend) -> dict:
    """Merge a runner status into a stored run record.

    A Job removed by TTL must not hide failures: a run is considered
    succeeded only when the completion marker and artifacts are present.
    """
    if status.get("state") == "deleted" and record.get("state") != "deleted":
        try:
            artifacts = backend.list_artifacts(record["run_id"])
            completed = backend.run_completed(record["run_id"])
        except Exception:
            artifacts, completed = [], False
        if artifacts and completed:
            status = {
                **status,
                "state": "succeeded",
                "reason": "Job removed after completion; artifacts are present",
            }
        else:
            status = {
                **status,
                "state": "failed",
                "reason": "Job was removed before completion; completion marker or artifacts are missing",
            }
    return {**record, **status}


def reconcile_once(backend, runner) -> int:
    """Poll non-terminal runs once and persist only actual status changes."""
    changed = 0
    for record in backend.list_run_records():
        if record.get("state") in TERMINAL_STATES:
            continue
        run_id = record.get("run_id")
        if not run_id:
            continue
        try:
            status = runner.status(run_id)
        except Exception as exc:
            log.warning("failed to read status for run %s: %s", run_id, exc)
            continue
        updated = resolve_status(record, status, backend)
        if updated == record:
            continue
        latest = backend.read_run_record(run_id)
        if latest is None:
            continue
        if latest.get("state") in TERMINAL_STATES or latest != record:
            continue
        backend.write_run_record(updated)
        changed += 1
    return changed


def run_forever(backend=None, runner=None, interval: float | None = None) -> None:
    if backend is None:
        from . import store
        store.ensure()
        backend = store.backend()
    if runner is None:
        from . import store
        runner = runner_from_env(store.backend_name())
    if interval is None:
        interval = float(os.environ.get("RUN_RECONCILE_SECONDS", "1.0"))
    stop = threading.Event()

    def _stop(signum, frame):
        stop.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _stop)
        except ValueError:
            pass
    try:
        while not stop.is_set():
            try:
                reconcile_once(backend, runner)
            except Exception as exc:
                log.warning("reconcile iteration failed: %s", exc)
            stop.wait(interval)
    finally:
        try:
            runner.close()
        except Exception:
            pass
        try:
            backend.close()
        except Exception:
            pass


def main() -> None:
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
    run_forever()


if __name__ == "__main__":
    main()
