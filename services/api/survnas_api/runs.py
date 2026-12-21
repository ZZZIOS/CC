"""Per-run execution backends: local subprocess or Kubernetes Job."""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .defaults import COMPLETE_MARKER

RUN_ID_RE = re.compile(r"^[a-z0-9-]{6,40}$")


@dataclass
class RunSpec:
    population: int = 8
    top_k: int = 3
    lf_epochs: int = 2
    epochs: int = 15
    seed: int = 42
    ttl_seconds_after_finished: int = 10
    dataset_path: str = "/data/gbsg2.csv"
    dataset_s3_key: str | None = None
    run_s3_prefix: str | None = None

    def validate(self):
        if not 1 <= self.population <= 50:
            raise ValueError("population must be 1..50")
        if not 1 <= self.top_k <= min(10, self.population):
            raise ValueError("top_k must be 1..min(10, population)")
        if not 1 <= self.lf_epochs <= 10:
            raise ValueError("lf_epochs must be 1..10")
        if not 1 <= self.epochs <= 100:
            raise ValueError("epochs must be 1..100")
        if not 0 <= self.seed < 10_000:
            raise ValueError("seed must be 0..9999")
        if not 10 <= self.ttl_seconds_after_finished <= 3600:
            raise ValueError("ttl must be 10..3600")
        if self.dataset_s3_key is not None:
            if not self.dataset_s3_key.startswith("datasets/") or ".." in self.dataset_s3_key.split("/"):
                raise ValueError("dataset_s3_key is not allowed")
            if self.run_s3_prefix is None:
                raise ValueError("run_s3_prefix is required with dataset_s3_key")
        else:
            if self.run_s3_prefix is not None:
                raise ValueError("run_s3_prefix requires dataset_s3_key")
            path = Path(self.dataset_path)
            if not path.is_absolute() or ".." in path.parts:
                raise ValueError("dataset_path must be an absolute path without '..'")
            allowed = [
                Path("/data"),
                Path("/artifacts/datasets"),
                Path(os.environ.get("ARTIFACT_ROOT", "runs")).resolve() / "datasets",
            ]
            if not any(path == base or base in path.parents for base in allowed):
                raise ValueError("dataset_path is not allowed")
        if self.run_s3_prefix is not None:
            if not self.run_s3_prefix.startswith("runs/") or ".." in self.run_s3_prefix.split("/"):
                raise ValueError("run_s3_prefix is not allowed")
        return self


def _check_run_id(run_id: str) -> None:
    if not RUN_ID_RE.match(run_id):
        raise ValueError("invalid run id")


class LocalRunner:
    """Runs training as a local subprocess so the API works without Kubernetes."""

    def __init__(self, artifact_root: str | Path | None = None):
        self.artifact_root = Path(artifact_root or os.environ.get("ARTIFACT_ROOT", "runs"))
        self._lock = threading.Lock()
        self._procs: dict[str, subprocess.Popen] = {}
        self._logs: dict[str, object] = {}
        self._watchers: dict[str, threading.Thread] = {}

    def _run_dir(self, run_id: str) -> Path:
        return self.artifact_root / "runs" / run_id

    @staticmethod
    def job_name(run_id: str) -> str:
        return f"local-{run_id}"

    def _project_pythonpath(self) -> str:
        file_path = Path(__file__).resolve()
        repo = file_path.parents[3] if len(file_path.parents) > 3 else file_path.parents[-1]
        extra = [repo / "services" / "training"]
        existing = os.environ.get("PYTHONPATH")
        parts = [str(p) for p in extra if p.is_dir()]
        if existing:
            parts.append(existing)
        return os.pathsep.join(parts)

    def _command(self, run_id: str, spec: RunSpec) -> list[str]:
        out = self._run_dir(run_id).resolve()
        return [
            sys.executable, "-m", "survnas_training.train",
            "--csv", spec.dataset_path,
            "--out", str(out),
            "--population", str(spec.population),
            "--top-k", str(spec.top_k),
            "--lf-epochs", str(spec.lf_epochs),
            "--epochs", str(spec.epochs),
            "--seed", str(spec.seed),
        ]

    @staticmethod
    def _write_json(path: Path, payload: dict) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        tmp.replace(path)

    def _watch(self, run_id: str, proc: subprocess.Popen, log_handle) -> None:
        try:
            code = proc.wait()
        finally:
            try:
                log_handle.close()
            except Exception:
                pass
        run_dir = self._run_dir(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        marker = run_dir / COMPLETE_MARKER
        if code == 0:
            marker.touch()
        else:
            marker.unlink(missing_ok=True)
        self._write_json(run_dir / "exit.json", {
            "returncode": code,
            "finished_at": time.time(),
        })
        with self._lock:
            self._procs.pop(run_id, None)
            self._logs.pop(run_id, None)
            self._watchers.pop(run_id, None)

    def create(self, run_id: str, spec: RunSpec) -> str:
        _check_run_id(run_id)
        dataset = Path(spec.dataset_path)
        if not dataset.is_file():
            raise FileNotFoundError(f"dataset file not found: {dataset}")
        run_dir = self._run_dir(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / "train.log"
        log_handle = log_path.open("ab")
        env = dict(os.environ)
        env["PYTHONPATH"] = self._project_pythonpath()
        try:
            proc = subprocess.Popen(
                self._command(run_id, spec),
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=env,
                start_new_session=True,
            )
        except Exception:
            log_handle.close()
            raise
        (run_dir / "pid").write_text(str(proc.pid))
        watcher = threading.Thread(
            target=self._watch, args=(run_id, proc, log_handle),
            daemon=True, name=f"local-run-{run_id}",
        )
        with self._lock:
            self._procs[run_id] = proc
            self._logs[run_id] = log_handle
            self._watchers[run_id] = watcher
        watcher.start()
        return self.job_name(run_id)

    def _exit_info(self, run_id: str) -> dict | None:
        path = self._run_dir(run_id) / "exit.json"
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text())
        except Exception:
            return None

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except (ProcessLookupError, PermissionError):
            return False
        return True

    def status(self, run_id: str) -> dict:
        _check_run_id(run_id)
        info = self._exit_info(run_id)
        if info is not None:
            code = int(info.get("returncode", 1))
            return {
                "state": "succeeded" if code == 0 else "failed",
                "job": self.job_name(run_id),
                "returncode": code,
                "conditions": [{
                    "type": "Complete" if code == 0 else "Failed",
                    "status": "True",
                    "reason": "LocalProcessFinished",
                    "message": f"training exited with code {code}",
                }],
            }
        with self._lock:
            proc = self._procs.get(run_id)
        if proc is not None:
            code = proc.poll()
            if code is None:
                return {"state": "running", "job": self.job_name(run_id)}
            return {
                "state": "succeeded" if code == 0 else "failed",
                "job": self.job_name(run_id),
                "returncode": code,
            }
        run_dir = self._run_dir(run_id)
        if (run_dir / COMPLETE_MARKER).is_file():
            return {"state": "succeeded", "job": self.job_name(run_id)}
        pid_file = run_dir / "pid"
        if pid_file.is_file():
            try:
                pid = int(pid_file.read_text().strip())
            except ValueError:
                pid = -1
            if pid > 0 and self._pid_alive(pid):
                return {"state": "running", "job": self.job_name(run_id)}
        return {
            "state": "failed",
            "job": self.job_name(run_id),
            "conditions": [{
                "type": "Failed", "status": "True",
                "reason": "LocalProcessMissing",
                "message": "local training process is not running and produced no exit status",
            }],
        }

    def delete(self, run_id: str) -> None:
        _check_run_id(run_id)
        with self._lock:
            proc = self._procs.pop(run_id, None)
            self._logs.pop(run_id, None)
            watcher = self._watchers.pop(run_id, None)
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    proc.kill()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    pass
        if watcher is not None and watcher is not threading.current_thread():
            watcher.join(timeout=5)

    def logs(self, run_id: str, tail_lines: int = 500) -> str:
        _check_run_id(run_id)
        log_path = self._run_dir(run_id) / "train.log"
        if not log_path.is_file():
            raise FileNotFoundError("run log not found")
        lines = log_path.read_text(errors="replace").splitlines()
        return "\n".join(lines[-max(tail_lines, 1):])

    def close(self) -> None:
        return None


class KubernetesRunner:
    """Creates one Job (and therefore one training Pod) per user run."""

    def __init__(self, namespace: str, image: str,
                 service_account: str, s3_secret: str = "survnas-storage"):
        from kubernetes import client, config
        self._client = client
        try:
            config.load_incluster_config()
        except Exception as in_cluster_exc:
            try:
                config.load_kube_config()
            except Exception as kubeconfig_exc:
                raise RuntimeError(
                    "Kubernetes API is not available: in-cluster config failed "
                    f"({in_cluster_exc}); kubeconfig failed ({kubeconfig_exc})"
                ) from kubeconfig_exc
        self.namespace = namespace
        self.image = image
        self.service_account = service_account
        self.s3_secret = s3_secret
        self.batch = client.BatchV1Api()

    @staticmethod
    def job_name(run_id: str) -> str:
        return f"survnas-run-{run_id}"

    def _body(self, run_id: str, spec: RunSpec):
        _check_run_id(run_id)
        if not spec.dataset_s3_key or not spec.run_s3_prefix:
            raise ValueError("cloud Kubernetes runs require dataset_s3_key and run_s3_prefix")
        c = self._client
        command = [
            "python", "-m", "survnas_training.job",
            "--dataset-key", spec.dataset_s3_key,
            "--output-prefix", spec.run_s3_prefix,
            "--population", str(spec.population),
            "--top-k", str(spec.top_k),
            "--lf-epochs", str(spec.lf_epochs),
            "--epochs", str(spec.epochs),
            "--seed", str(spec.seed),
        ]
        env_from = [
            c.V1EnvFromSource(secret_ref=c.V1SecretEnvSource(name=self.s3_secret))
        ]
        mounts = [c.V1VolumeMount(name="work", mount_path="/work")]
        volumes = [c.V1Volume(name="work", empty_dir=c.V1EmptyDirVolumeSource())]
        container = c.V1Container(
            name="train",
            image=self.image,
            image_pull_policy="IfNotPresent",
            command=command,
            env_from=env_from,
            volume_mounts=mounts,
            resources=c.V1ResourceRequirements(
                requests={"cpu": "500m", "memory": "512Mi"},
                limits={"cpu": "1", "memory": "1536Mi"},
            ),
            security_context=c.V1SecurityContext(
                allow_privilege_escalation=False,
                capabilities=c.V1Capabilities(drop=["ALL"]),
            ),
        )
        pod = c.V1PodSpec(
            restart_policy="Never",
            service_account_name=self.service_account,
            automount_service_account_token=False,
            containers=[container],
            volumes=volumes,
            security_context=c.V1PodSecurityContext(
                run_as_non_root=True, run_as_user=10001, run_as_group=10001,
                fs_group=10001, seccomp_profile=c.V1SeccompProfile(type="RuntimeDefault"),
            ),
        )
        template = c.V1PodTemplateSpec(
            metadata=c.V1ObjectMeta(labels={"app": "survnas-run", "run-id": run_id}),
            spec=pod,
        )
        return c.V1Job(
            api_version="batch/v1",
            kind="Job",
            metadata=c.V1ObjectMeta(
                name=self.job_name(run_id),
                labels={"app": "survnas-run", "run-id": run_id},
            ),
            spec=c.V1JobSpec(
                template=template,
                backoff_limit=1,
                active_deadline_seconds=3600,
                ttl_seconds_after_finished=spec.ttl_seconds_after_finished,
            ),
        )

    def create(self, run_id: str, spec: RunSpec) -> str:
        _check_run_id(run_id)
        name = self.job_name(run_id)
        self.batch.create_namespaced_job(self.namespace, self._body(run_id, spec))
        return name

    def status(self, run_id: str) -> dict:
        _check_run_id(run_id)
        name = self.job_name(run_id)
        try:
            job = self.batch.read_namespaced_job_status(name, self.namespace)
        except self._client.exceptions.ApiException as exc:
            if exc.status == 404:
                return {"state": "deleted", "job": name,
                        "reason": "Job was removed by TTL or delete"}
            raise
        conditions = []
        for c in (job.status.conditions or []):
            conditions.append({"type": c.type, "status": c.status,
                               "reason": c.reason, "message": c.message})
        state = "running" if job.status.active else "pending"
        if any(c["type"] == "Complete" and c["status"] == "True" for c in conditions):
            state = "succeeded"
        elif any(c["type"] == "Failed" and c["status"] == "True" for c in conditions):
            state = "failed"
        return {
            "state": state,
            "job": name,
            "active": job.status.active,
            "succeeded": job.status.succeeded,
            "failed": job.status.failed,
            "conditions": conditions,
            "start_time": str(job.status.start_time) if job.status.start_time else None,
            "completion_time": str(job.status.completion_time) if job.status.completion_time else None,
        }

    def delete(self, run_id: str) -> None:
        _check_run_id(run_id)
        try:
            self.batch.delete_namespaced_job(
                self.job_name(run_id), self.namespace,
                propagation_policy="Background",
            )
        except self._client.exceptions.ApiException as exc:
            if exc.status != 404:
                raise

    def logs(self, run_id: str, tail_lines: int = 500) -> str:
        _check_run_id(run_id)
        core = self._client.CoreV1Api()
        pods = core.list_namespaced_pod(
            self.namespace, label_selector=f"job-name={self.job_name(run_id)}")
        if not pods.items:
            raise FileNotFoundError("run pod not found")
        pod = pods.items[0].metadata.name
        return core.read_namespaced_pod_log(
            pod, self.namespace, container="train", tail_lines=tail_lines)

    def close(self) -> None:
        return None


def runner_from_env(backend_name: str | None = None):
    if backend_name is None:
        in_cluster = bool(os.environ.get("KUBERNETES_SERVICE_HOST")
                          or os.environ.get("KUBECONFIG"))
        backend_name = "kubernetes" if in_cluster else "local"
    if backend_name == "local":
        return LocalRunner()
    if backend_name != "cloud":
        raise RuntimeError(f"unsupported runner backend: {backend_name!r}")
    namespace = os.environ.get("JOB_NAMESPACE", "survival-nas")
    image = os.environ.get("JOB_IMAGE", "survival-nas-training:dev")
    sa = os.environ.get("JOB_SERVICE_ACCOUNT", "survival-api")
    s3_secret = os.environ.get("JOB_S3_SECRET", "survnas-storage")
    return KubernetesRunner(namespace, image, sa, s3_secret)
