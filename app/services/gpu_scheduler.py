"""GPU scheduler built into the Maestro API.

Start Maestro with MAESTRO_SCHEDULER=1 (and no GPU of its own) and it becomes the one
address for every user. Each job names the GPUs it wants (or none = any free GPU); a GPU
never runs two jobs at once, so overlapping jobs wait in a FIFO queue. For every GPU set
the scheduler starts a normal Maestro worker (one process, or torchrun for several GPUs),
keeps it warm for a while, and stops it when other GPUs need the memory.

API:  POST /api/v1/generate  with optional "gpus": [0,1] and "user": "name"
      GET  /api/v1/gpus/state, POST /api/v1/gpus/jobs, GET /api/v1/gpus/jobs/{id},
      POST /api/v1/gpus/jobs/{id}/cancel;  dashboard at /gpus
Settings (environment):
  MAESTRO_SCHEDULER         1 turns this instance into the scheduler front door
  MAESTRO_SCHED_GPUS        GPUs the scheduler owns (default 0,1,2,3,4,5,6,7)
  MAESTRO_SCHED_IDLE        seconds a warm worker is kept (default 600)
  MAESTRO_SCHED_DATA        job history directory
  MAESTRO_NVML_LIB          directory with a matching libnvidia-ml (NCCL workaround)
"""
import asyncio
import atexit
import json
import os
import sys
import signal
import contextvars
import re
import socket
import subprocess
import time
import traceback
import uuid
from pathlib import Path

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response

HERE = Path(__file__).resolve().parent
APP = HERE.parent
ENABLED = os.environ.get("MAESTRO_SCHEDULER") == "1"
DATA = Path(os.environ.get("MAESTRO_SCHED_DATA", APP / "settings" / "gpu_scheduler"))
GPU_IDS = [int(x) for x in os.environ.get("MAESTRO_SCHED_GPUS", "0,1,2,3,4,5,6,7").split(",")]
IDLE_SECONDS = float(os.environ.get("MAESTRO_SCHED_IDLE", "600"))
NVML_LIB = os.environ.get("MAESTRO_NVML_LIB", "/home/astera/nvml-595.71.05/lib")
WORKER_BOOT_TIMEOUT = 900
CANCEL_GRACE_SECONDS = 30  # then the worker is killed so a wedged job releases its GPUs
ALLOWED_GPU_COUNTS = (1, 2, 4, 8)

# Models whose transformer has sequence-parallel support (shared/parallel.py).
MULTI_GPU_PREFIXES = ("ltx2_19B", "ltx2_22B", "ltx2_25", "minimax_h3")
MULTI_GPU_BLOCKED = ("minimax_h3_fasth3", "minimax_h3_vdn")

GENERATE_PATH = "/api/v1/generate"
PIPELINE_PATH = "/api/v1/director/pipeline/start"
RECAST_PATH = "/api/v1/recast"
# POST endpoints that start GPU work; the front door queues them and a worker runs them.
SUBMIT_PATHS = {
    GENERATE_PATH, PIPELINE_PATH, "/api/v1/blend", "/api/v1/retake", "/api/v1/inpaint", "/api/v1/outpaint",
    "/api/v1/recast", "/api/v1/repaint", "/api/v1/edit-anything", "/api/v1/tools/upscale",
    "/api/v1/tools/film-grain", "/api/v1/tools/revoice", "/api/v1/tools/face-refiner",
}
# Director calls that answer synchronously but use a GPU (writer, audio models, music): they
# run as jobs on the caller's GPUs and the front door returns the worker's reply.
INTERACTIVE_PATHS = {
    "/api/v1/audio/analyze", "/api/v1/director/classify-sections", "/api/v1/director/generate-music",
    "/api/v1/director/plan-prompts", "/api/v1/director/plan-angle-prompts",
    "/api/v1/director/plan-prompts-and-images", "/api/v1/director/plan-short-film-prompts",
    "/api/v1/director/plan-short-film-script", "/api/v1/director/v2/plan",
}
# Live progress of an interactive call, read from the worker running it (?user=<name>).
INTERACTIVE_PROGRESS_PATHS = {"/api/v1/audio/analyze/status", "/api/v1/llm/stream-status"}
FORCED_ID_HEADER = "x-maestro-job-id"
# Resuming a Director run the scheduler started re-queues it on its own GPUs.
RESUME_PATH = re.compile(r"^/api/v1/director/pipeline/([0-9a-f]{8})/resume$")


def _is_pipeline(path: str) -> bool:
    return path == PIPELINE_PATH or bool(RESUME_PATH.match(path))

TERMINAL_OK = {"complete", "completed", "done", "finished", "success", "succeeded"}
TERMINAL_CANCELLED = {"cancelled", "canceled", "interrupted", "stopped"}
TERMINAL_FAILED = {"error", "failed"}


def _redact_diagnostics(text: str) -> str:
    text = re.sub(r"\bhf_[A-Za-z0-9]+\b", "[REDACTED]", text)
    text = re.sub(r"(?i)(Bearer\s+)[^\s\"']+", r"\1[REDACTED]", text)
    return re.sub(r"(?i)((?:token|api_key|password)[\"']?\s*[:=]\s*[\"']?)[^\s\"'&,]+",
                  r"\1[REDACTED]", text)


def _worker_log(gpus: list | tuple) -> Path:
    return DATA / f"worker_{'_'.join(map(str, gpus))}.log"


def _failure_report(job: dict, snapshot: dict | None, worker: "Worker | None") -> dict:
    log_path = _worker_log(job["gpus"])
    excerpt = ""
    log_error = None
    offset = job.get("log_start")
    if offset is None:
        log_error = "This older job has no log boundary; unrelated worker logs were not included."
    else:
        try:
            with log_path.open("rb") as stream:
                end = stream.seek(0, os.SEEK_END)
                end = min(end, job.get("log_end", end))
                stream.seek(max(offset, end - 32768))
                excerpt = stream.read(min(32768, max(0, end - stream.tell()))).decode("utf-8", errors="replace")
        except OSError as exc:
            log_error = f"{type(exc).__name__}: {exc}"
    snapshot = snapshot or {}
    return {
        "version": 1,
        "job_id": job["id"],
        "user": job["user"],
        "gpus": job["gpus"],
        "model_type": job["model_type"],
        "status": job["status"],
        "created_at": job["created"],
        "started_at": job.get("started"),
        "finished_at": job["finished"],
        "stage": job.get("failure_stage") or snapshot.get("phase") or job.get("message"),
        "error": _redact_diagnostics(str(job.get("error") or "")),
        "exception_type": job.get("exception_type"),
        "scheduler_traceback": _redact_diagnostics(job.get("scheduler_traceback") or ""),
        "worker_pid": worker.proc.pid if worker else None,
        "worker_exit_code": worker.proc.poll() if worker else None,
        "worker_http_status": job.get("worker_http_status"),
        "worker_response": _redact_diagnostics(job.get("worker_response") or ""),
        "worker_status": snapshot.get("status"),
        "worker_progress": snapshot.get("progress"),
        "log_file": log_path.name,
        "log_excerpt": _redact_diagnostics(excerpt),
        "log_error": log_error,
    }


def _save_failure_report(job: dict, snapshot: dict | None = None, worker: "Worker | None" = None) -> None:
    directory = DATA / "failures"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{job['id']}.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(_failure_report(job, snapshot, worker), indent=2), encoding="utf-8")
    temporary.replace(path)


def supports_multi_gpu(model_type: str) -> bool:
    return model_type.startswith(MULTI_GPU_PREFIXES) and not model_type.startswith(MULTI_GPU_BLOCKED)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _die_with_parent():
    """Workers must not outlive the front door and keep holding GPUs (Linux PR_SET_PDEATHSIG)."""
    import ctypes
    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)


class Worker:
    def __init__(self, gpus: tuple):
        self.gpus = gpus
        self.port = free_port()
        self.busy = False
        self.last_used = time.time()
        self.model: dict = {}  # {"name", "model_type", "loaded"} from the worker's /api/v1/system-stats
        self.proc = self._spawn()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _spawn(self) -> subprocess.Popen:
        env = os.environ.copy()
        env.update(
            CUDA_VISIBLE_DEVICES=",".join(map(str, self.gpus)),
            SERVER_PORT=str(self.port),
            MAESTRO_INSTANCE_ID="s" + "".join(map(str, self.gpus)),
            PINOKIO_SHARE_LOCAL="false",
            MAESTRO_SCHEDULER="0",
            OMP_NUM_THREADS="16",
            PYTHONUNBUFFERED="1",
        )
        if os.path.isdir(NVML_LIB):
            env["LD_LIBRARY_PATH"] = NVML_LIB + ":" + env.get("LD_LIBRARY_PATH", "")
            env["NCCL_NVLS_ENABLE"] = "0"
        if len(self.gpus) > 1:
            env["MAESTRO_MULTIGPU"] = "1"
            env["MAESTRO_MULTIGPU_SCRATCH"] = f"/dev/shm/maestro_sched_{self.port}_"
            cmd = [str(APP / "env/bin/torchrun"), f"--nproc_per_node={len(self.gpus)}",
                   f"--master_port={free_port()}", "launch.py"]
        else:
            cmd = [str(APP / "env/bin/python"), "launch.py"]
        DATA.mkdir(parents=True, exist_ok=True)
        log = open(DATA / f"worker_{'_'.join(map(str, self.gpus))}.log", "ab")
        return subprocess.Popen(cmd, cwd=APP, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, preexec_fn=_die_with_parent)

    def alive(self) -> bool:
        return self.proc.poll() is None

    async def wait_ready(self, client: httpx.AsyncClient):
        deadline = time.time() + WORKER_BOOT_TIMEOUT
        while time.time() < deadline:
            if not self.alive():
                raise RuntimeError(f"worker for GPUs {list(self.gpus)} exited during startup")
            try:
                if (await client.get(self.url + "/api/v1/jobs", timeout=3)).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(2)
        raise RuntimeError(f"worker for GPUs {list(self.gpus)} did not start in time")

    def stop(self):
        if not self.alive():
            return
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        for _ in range(100):
            if not self.alive():
                return
            time.sleep(0.1)
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


class Scheduler:
    def __init__(self):
        self.jobs: dict[str, dict] = {}
        self.order: list[str] = []
        self.workers: dict[tuple, Worker] = {}
        self.tasks: dict[str, asyncio.Task] = {}
        self.snapshots: dict[str, dict] = {}  # last status payload each worker returned, per job
        self.calls: dict[str, dict] = {}  # interactive job id -> {"body", "headers", "reply" future}
        self.client = httpx.AsyncClient(timeout=30)
        self.gpu_stats: dict[int, dict] = {}
        self._load()

    # ---------- persistence ----------
    def _load(self):
        path = DATA / "jobs.json"
        if not path.exists():
            return
        interrupted = []
        for job in json.loads(path.read_text()):
            if job["status"] in ("queued", "starting", "running"):
                job["failure_stage"] = "scheduler_restart"
                interrupted.append(job)
            self.jobs[job["id"]] = job
            self.order.append(job["id"])
        for job in interrupted:
            self._finish(job, "failed", error="scheduler restarted")

    def _save(self):
        DATA.mkdir(parents=True, exist_ok=True)
        keep = self.order[-300:]
        tmp = DATA / "jobs.json.tmp"
        tmp.write_text(json.dumps([self.jobs[i] for i in keep]))
        tmp.replace(DATA / "jobs.json")

    # ---------- queries ----------
    def _active(self):
        return [j for j in self.jobs.values() if j["status"] in ("starting", "running")]

    def _queued(self):
        return [self.jobs[i] for i in self.order if self.jobs[i]["status"] == "queued"]

    def state(self) -> dict:
        owner = {g: j for j in self._active() for g in j["gpus"]}
        warm = {g for w in self.workers.values() if w.alive() for g in w.gpus}
        models: dict[int, list] = {}
        for w in self.workers.values():
            if w.alive() and w.model.get("loaded"):
                for g in w.gpus:
                    models.setdefault(g, []).append(w.model.get("name") or w.model.get("model_type"))
        front = _front_door_model()
        if front:
            for g in _front_door_gpus():
                models.setdefault(g, []).append(f"{front} (Maestro main)")
        gpus = []
        for g in GPU_IDS:
            job = owner.get(g)
            stat = self.gpu_stats.get(g, {})
            gpus.append({
                "id": g,
                "state": "busy" if job else ("warm" if g in warm else "free"),
                "job": job["id"] if job else None,
                "user": job["user"] if job else None,
                "mem_used": stat.get("mem_used"), "mem_total": stat.get("mem_total"),
                "util": stat.get("util"),
                "models": models.get(g, []),
            })
        queued = self._queued()
        ahead = list(self._active())
        for pos, job in enumerate(queued, 1):
            job["position"] = pos
            wanted = set(job["gpus"]) or set(GPU_IDS)
            job["waiting_on"] = sorted({f"{o['user']} (GPU {','.join(map(str, o['gpus']))})"
                                        for o in ahead if o["gpus"] and wanted & set(o["gpus"])})
            ahead.append(job)
        recent = [self.jobs[i] for i in reversed(self.order[-40:])
                  if self.jobs[i]["status"] not in ("queued", "starting", "running")]
        return {"gpus": gpus, "running": self._active(), "queue": queued, "recent": recent,
                "multi_gpu_models": list(MULTI_GPU_PREFIXES), "blocked": list(MULTI_GPU_BLOCKED)}

    # ---------- submit / cancel ----------
    def submit(self, user: str, gpus: list, request: dict, hold: bool = False,
               path: str = GENERATE_PATH, job_id: str | None = None) -> dict:
        gpus = sorted(set(int(g) for g in gpus or []))
        auto = not gpus  # no GPUs named: run on any single free GPU
        if any(g not in GPU_IDS for g in gpus):
            raise HTTPException(400, f"gpus must be a subset of {GPU_IDS}")
        if gpus and len(gpus) not in ALLOWED_GPU_COUNTS:
            raise HTTPException(400, f"choose 1, 2, 4 or 8 GPUs (got {len(gpus)})")
        model_type = str(request.get("model_type") or request.get("video_model") or "")
        if not model_type and path in (GENERATE_PATH, "/api/v1/gpus/jobs"):
            raise HTTPException(400, "request.model_type is required")
        # Recast (SCAIL-2) has no sequence parallelism; its worker gives each GPU different shots.
        splits_shots = path == RECAST_PATH and (not model_type or model_type.startswith("scail2"))
        if len(gpus) > 1 and not supports_multi_gpu(model_type) and not splits_shots and path not in INTERACTIVE_PATHS:
            raise HTTPException(400, f"{model_type} does not support multi-GPU yet; choose a single GPU")
        job = {"id": job_id or uuid.uuid4().hex[:8], "user": (user or "anonymous")[:40], "gpus": gpus, "auto": auto,
               "model_type": model_type or path.rsplit("/", 1)[-1], "request": request, "path": path,
               "status": "held" if hold else "queued",
               "message": "held until the queue is started" if hold else "waiting for GPUs", "progress": 0, "created": time.time(),
               "started": None, "finished": None, "outputs": [], "error": None}
        self.jobs[job["id"]] = job
        self.order.append(job["id"])
        self._save()
        return job

    def submit_call(self, path: str, body: dict, headers: dict) -> asyncio.Future:
        """Queue an interactive call on the caller's GPUs; the future gets the worker's reply."""
        body = dict(body)
        user, gpus = body.pop("user", ""), body.pop("gpus", None)
        if not body.get("workspace"):
            workspace = _active_workspace()
            if workspace:
                body["workspace"] = workspace
        job = self.submit(str(user or ""), gpus, {}, path=path)
        job.update(interactive=True, model_type=path.rsplit("/", 1)[-1])
        reply = asyncio.get_running_loop().create_future()
        self.calls[job["id"]] = {"body": body, "headers": headers, "reply": reply}
        return reply

    def resubmit(self, job_id: str, path: str) -> dict:
        """Queue a finished job again under the same id, GPUs and user (Director resume)."""
        job = self.jobs[job_id]
        if job["status"] in ("held", "queued", "starting", "running"):
            raise HTTPException(400, "Pipeline is already running.")
        for key in ("failure_stage", "exception_type", "scheduler_traceback", "worker_http_status",
                    "worker_response", "worker_job", "output_files", "failure_report_url",
                    "cancel_requested", "log_start"):
            job.pop(key, None)
        if job.get("auto"):
            job["gpus"] = []
        job.update(path=path, status="queued", message="waiting for GPUs", progress=0, created=time.time(),
                   started=None, finished=None, outputs=[], error=None)
        self.snapshots.pop(job_id, None)
        self.order.remove(job_id)
        self.order.append(job_id)
        self._save()
        return job

    async def cancel(self, job_id: str):
        job = self.jobs.get(job_id)
        if not job:
            raise HTTPException(404, "job not found")
        if job["status"] in ("queued", "held"):
            self._finish(job, "cancelled", message="cancelled while queued")
        elif job["status"] in ("starting", "running"):
            worker = self.workers.get(tuple(job["gpus"]))
            if worker and job.get("worker_job"):
                job.setdefault("cancel_requested", time.time())
                try:
                    await self.client.post(f"{worker.url}/api/v1/cancel/{job['worker_job']}")
                except httpx.HTTPError:
                    pass
        return job

    def _finish(self, job, status, message=None, error=None):
        job.update(status=status, finished=time.time(), error=error)
        if message:
            job["message"] = message
        call = self.calls.pop(job["id"], None)
        if call and not call["reply"].done():
            call["reply"].set_exception(RuntimeError(error or job["message"]))
        if status == "failed":
            try:
                _save_failure_report(job, self.snapshots.get(job["id"]), self.workers.get(tuple(job["gpus"])))
                job["failure_report_url"] = f"/api/v1/gpus/jobs/{job['id']}/failure-report"
            except OSError as exc:
                print(f"[scheduler] Job {job['id']}: could not save failure report: {exc}", flush=True)
        self._save()

    # ---------- scheduling ----------
    def release_held(self) -> list:
        """Move held jobs into the live queue (the UI's 'start queue')."""
        released = [j["id"] for j in self.jobs.values() if j["status"] == "held"]
        for job_id in released:
            self.jobs[job_id].update(status="queued", message="waiting for GPUs")
        if released:
            self._save()
        return released

    async def tick(self):
        blocked = {g for j in self._active() for g in j["gpus"]}
        for job in self._queued():
            if job.get("auto"):
                gpu = self._pick_auto(blocked)
                if gpu is None:
                    continue
                job["gpus"] = [gpu]
            wanted = set(job["gpus"])
            # A job never overtakes an earlier waiting job that wants the same GPUs.
            overlaps = bool(wanted & blocked)
            blocked |= wanted
            if overlaps:
                continue
            job.update(status="starting", message="starting worker", started=time.time())
            self.tasks[job["id"]] = asyncio.create_task(self._run(job))
        now = time.time()
        for key, worker in list(self.workers.items()):
            if not worker.alive() or (not worker.busy and now - worker.last_used > IDLE_SECONDS):
                await asyncio.to_thread(worker.stop)
                self.workers.pop(key, None)

    def _pick_auto(self, blocked: set):
        free = [g for g in GPU_IDS if g not in blocked]
        warm_single = [g for g in free if (g,) in self.workers and self.workers[(g,)].alive()]
        in_warm_group = {g for k, w in self.workers.items() if len(k) > 1 and w.alive() for g in k}
        for group in (warm_single, [g for g in free if g not in in_warm_group], free):
            if group:
                return group[0]
        return None

    async def _get_worker(self, gpus: tuple) -> Worker:
        worker = self.workers.get(gpus)
        if worker and worker.alive():
            return worker
        for key, other in list(self.workers.items()):
            if set(key) & set(gpus):
                await asyncio.to_thread(other.stop)
                self.workers.pop(key, None)
        worker = Worker(gpus)
        self.workers[gpus] = worker
        await worker.wait_ready(self.client)
        return worker

    async def _run(self, job):
        gpus = tuple(job["gpus"])
        worker = None
        failed = False
        try:
            DATA.mkdir(parents=True, exist_ok=True)
            with _worker_log(gpus).open("ab") as log:
                job["log_start"] = log.tell()
                log.write(f"\n[scheduler] Job {job['id']} started at {time.time()}\n".encode())
            job["failure_stage"] = "worker_startup"
            self._save()
            worker = await self._get_worker(gpus)
            worker.busy = True
            job.update(status="running", message="submitting")
            job["failure_stage"] = "submission"
            path = job.get("path") or GENERATE_PATH
            if job.get("interactive"):
                call = self.calls[job["id"]]
                job.update(message="running", failure_stage="interactive")
                resp = await self.client.post(worker.url + path, json=call["body"], headers=call["headers"],
                                              timeout=None)
                if not call["reply"].done():
                    call["reply"].set_result(resp)
                if resp.status_code >= 500:
                    failed = True
                    job["worker_http_status"] = resp.status_code
                    job["worker_response"] = _redact_diagnostics(resp.text[:8192])
                    self._finish(job, "failed", error=f"HTTP {resp.status_code}: {job['worker_response'][:500]}")
                else:
                    self._finish(job, "completed", message="done")
                return
            resp = await self.client.post(worker.url + path, json=job["request"] if path in SUBMIT_PATHS else {},
                                          headers={FORCED_ID_HEADER: job["id"]})
            if resp.is_error:
                job["worker_http_status"] = resp.status_code
                job["worker_response"] = _redact_diagnostics(resp.text[:8192])
            resp.raise_for_status()
            job["worker_job"] = job["id"]
            status_path = (f"/api/v1/director/pipeline/{job['id']}" if _is_pipeline(path)
                           else f"/api/v1/status/{job['id']}")
            errors = 0
            while True:
                await asyncio.sleep(2)
                job["failure_stage"] = "status_poll"
                if not worker.alive():
                    raise RuntimeError("worker died during the job")
                # A rank stuck inside a collective never sees the cancel; free the GPUs anyway.
                if time.time() - job.get("cancel_requested", float("inf")) > CANCEL_GRACE_SECONDS:
                    await asyncio.to_thread(worker.stop)
                    self.workers.pop(gpus, None)
                    self._finish(job, "cancelled", message="cancelled (worker restarted)")
                    break
                try:
                    data = (await self.client.get(worker.url + status_path)).json()
                    errors = 0
                except (httpx.HTTPError, ValueError):
                    # A busy worker can drop a poll; only give up after repeated failures.
                    errors += 1
                    if errors > 15:
                        raise
                    continue
                self.snapshots[job["id"]] = data
                job["failure_stage"] = data.get("phase") or data.get("status") or "generation"
                if _is_pipeline(path) and isinstance(data.get("progress"), dict):
                    prog = data["progress"]
                    data = {**data, "progress": (prog.get("current") or 0) / max(prog.get("total") or 0, 1),
                            "message": prog.get("message", "")}
                job["progress"] = data.get("progress") or 0
                job["message"] = data.get("message") or data.get("phase") or ""
                status = str(data.get("status", "")).lower()
                if status in TERMINAL_OK | TERMINAL_CANCELLED | TERMINAL_FAILED:
                    job["output_files"] = data.get("output_files") or []
                    job["outputs"] = self._outputs(job["output_files"])
                    if status in TERMINAL_OK and not data.get("error"):
                        self._finish(job, "completed", message="done")
                    elif status in TERMINAL_CANCELLED:
                        self._finish(job, "cancelled", message="cancelled")
                    else:
                        failed = True
                        self._finish(job, "failed", error=str(data.get("error") or data.get("message")))
                    break
        except Exception as exc:
            failed = True
            job["exception_type"] = type(exc).__name__
            job["scheduler_traceback"] = _redact_diagnostics(traceback.format_exc())
            detail = job.get("worker_response") or str(exc)
            self._finish(job, "failed", error=f"{type(exc).__name__}: {detail}")
        finally:
            try:
                with _worker_log(gpus).open("ab") as log:
                    log.write(f"\n[scheduler] Job {job['id']} ended with status {job['status']} at {time.time()}\n".encode())
            except OSError as exc:
                print(f"[scheduler] Job {job['id']}: could not write end marker: {exc}", flush=True)
            if worker:
                worker.busy = False
                worker.last_used = time.time()
                # After a failed multi-GPU job other ranks may be stuck; start clean next time.
                if failed and len(gpus) > 1:
                    await asyncio.to_thread(worker.stop)
                    self.workers.pop(gpus, None)

    @staticmethod
    def _outputs(files) -> list:
        out = []
        for f in files or []:
            name = os.path.basename(str(f.get("path") if isinstance(f, dict) else f))
            if name:
                out.append({"name": name, "url": f"/api/v1/gpus/files/{name}"})
        return out

    # ---------- GPU stats ----------
    def _poll_gpus(self):
        env = os.environ.copy()
        if os.path.isdir(NVML_LIB):
            env["LD_LIBRARY_PATH"] = NVML_LIB
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10, env=env).stdout
        except Exception:
            return
        stats = {}
        for line in out.strip().splitlines():
            idx, used, total, util = [int(x) for x in line.split(",")]
            stats[idx] = {"mem_used": used, "mem_total": total, "util": util}
        self.gpu_stats = stats

    async def _poll_worker_models(self):
        for worker in list(self.workers.values()):
            if not worker.alive():
                continue
            try:
                data = (await self.client.get(worker.url + "/api/v1/system-stats", timeout=5)).json()
                worker.model = data.get("model") or {}
            except (httpx.HTTPError, ValueError):
                pass

    async def background(self):
        last_poll = last_models = 0.0
        while True:
            try:
                if time.time() - last_poll > 2:
                    await asyncio.to_thread(self._poll_gpus)
                    last_poll = time.time()
                if time.time() - last_models > 5:
                    await self._poll_worker_models()
                    last_models = time.time()
                await self.tick()
            except Exception as exc:
                print("[scheduler] tick error:", exc, flush=True)
            await asyncio.sleep(1)

    def start(self):
        asyncio.create_task(self.background())
        atexit.register(self.shutdown)

    def shutdown(self):
        for worker in self.workers.values():
            worker.stop()


router = APIRouter()
_sched = None


def get_scheduler() -> Scheduler:
    global _sched
    if _sched is None:
        _sched = Scheduler()
    return _sched


async def start_scheduler():
    if ENABLED:
        get_scheduler().start()


_forced_id = contextvars.ContextVar("maestro_forced_job_id", default=None)


def new_job_id() -> str:
    """Job id for a new Maestro job; a worker reuses the id its front door already handed out."""
    holder = _forced_id.get()
    if holder:
        return holder.pop()
    return uuid.uuid4().hex[:8]


def _front_door_model() -> str | None:
    """Generation model resident in the front door process itself (Director images, audio, etc.)."""
    module = sys.modules.get("launch") or sys.modules.get("__main__")
    wgp = getattr(module, "wgp", None)
    if wgp is None or getattr(wgp, "wan_model", None) is None:
        return None
    model_type = getattr(wgp, "transformer_type", None)
    try:
        return (wgp.get_model_def(model_type) or {}).get("name") or model_type
    except Exception:
        return model_type


def _front_door_gpus() -> list:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    return [int(g) for g in visible.split(",") if g.strip().isdigit()][:1]


def _active_workspace() -> str | None:
    module = sys.modules.get("launch") or sys.modules.get("__main__")
    getter = getattr(module, "_get_active_workspace", None)
    return getter() if getter else None


def _submission_response(job: dict, body: dict) -> dict:
    return {"job_id": job["id"], "pipeline_id": job["id"], "status": job["status"],
            "client_submission_id": body.get("_client_submission_id"), "editor_operation_id": None}


def submit_generate(body: dict):
    """Route a /api/v1/generate body through the scheduler; None when it is not enabled."""
    if not ENABLED:
        return None
    return submit_request(GENERATE_PATH, body)


def submit_request(path: str, body: dict) -> dict:
    request = dict(body)
    user, gpus = request.pop("user", ""), request.pop("gpus", None)
    hold = str(request.pop("_queue_mode", "now") or "now").lower() == "held"
    # The worker has its own idea of the active workspace; pin the one the user is looking at.
    if not request.get("workspace"):
        workspace = _active_workspace()
        if workspace:
            request["workspace"] = workspace
    job = get_scheduler().submit(str(user or ""), gpus, request, hold=hold, path=path)
    return _submission_response(job, request)


def release_held() -> list:
    return _sched.release_held() if ENABLED and _sched else []


def own_job(job_id: str):
    return _sched.jobs.get(job_id) if ENABLED and _sched else None


def status_payload(job: dict) -> dict:
    """Maestro-style /api/v1/status body for a scheduler job (the worker's own body once it has one)."""
    snapshot = _sched.snapshots.get(job["id"]) if _sched else None
    if snapshot and job["status"] != "queued":
        result = {**snapshot, "job_id": job["id"], "gpus": job["gpus"], "user": job["user"]}
        if job["status"] in {"failed", "cancelled", "completed"}:
            result.update(status=job["status"], error=job["error"])
        return result
    status = "running" if job["status"] == "starting" else job["status"]
    return {"job_id": job["id"], "client_submission_id": None, "editor_operation_id": None,
            "show_in_gallery": False, "kind": "generation", "status": status,
            "progress": job["progress"], "step": 0, "total_steps": 0, "phase": "",
            "message": job["message"], "output_files": job.get("output_files", []),
            "finishing_warnings": [], "error": job["error"], "gpus": job["gpus"], "user": job["user"],
            "position": job.get("position")}


_ID_SEGMENT = re.compile(r"^[0-9a-f]{8}$")
_HOP_HEADERS = {"host", "content-length", "connection", "transfer-encoding"}


def _adoptable_pipeline(pipeline_id: str) -> dict | None:
    """Saved state of a Director run this front door started itself and no longer runs."""
    from services import director_pipeline

    live = director_pipeline.get_pipeline(pipeline_id)
    if live is not None and live.get("status") in ("running", "queued", "planning", "paused"):
        return None
    try:
        return json.loads((APP / "outputs" / f"_director_pipeline_{pipeline_id}.json").read_text())
    except (OSError, ValueError):
        return None


def _job_in_path(path: str):
    if _sched is None or path.startswith("/api/v1/gpus"):
        return None
    for segment in path.split("/"):
        if _ID_SEGMENT.match(segment) and segment in _sched.jobs:
            return _sched.jobs[segment]
    return None


async def _proxy_to_worker(request: Request, job: dict):
    """Forward a request about a running scheduler job to the worker that owns it."""
    worker = _sched.workers.get(tuple(job["gpus"]))
    if job["status"] not in ("starting", "running") or not worker or not worker.alive():
        return None
    url = worker.url + request.url.path + (f"?{request.url.query}" if request.url.query else "")
    headers = {k: v for k, v in request.headers.items() if k.lower() not in _HOP_HEADERS}
    for attempt in range(2):
        try:
            resp = await _sched.client.request(request.method, url, content=await request.body(),
                                               headers=headers, timeout=120)
            break
        except httpx.HTTPError as exc:
            # The worker can close an idle keep-alive connection just as it is reused (ReadError).
            if attempt or request.method != "GET" or isinstance(exc, httpx.TimeoutException):
                return None
    return Response(resp.content, status_code=resp.status_code, media_type=resp.headers.get("content-type"))


def _running_calls(user: str | None = None) -> list:
    """Running interactive jobs, newest first, optionally only those of one user."""
    calls = [j for j in _sched.jobs.values() if j.get("interactive") and j["status"] == "running"
             and (user is None or j["user"] == (user or "anonymous")[:40])]
    return sorted(calls, key=lambda j: j["created"], reverse=True)


async def _run_call(request: Request, path: str):
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        return None
    headers = {k: v for k, v in request.headers.items() if k.lower() not in _HOP_HEADERS | {"content-type"}}
    try:
        reply = get_scheduler().submit_call(path, body, headers)
    except HTTPException as exc:
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
    try:
        resp = await reply
    except Exception as exc:
        return JSONResponse({"detail": str(exc)}, status_code=502)
    return Response(resp.content, status_code=resp.status_code, media_type=resp.headers.get("content-type"))


def _jobs_list_entry(job: dict) -> dict:
    entry = dict(status_payload(job))
    entry.setdefault("created_at", job["created"])
    entry["created_at"] = job["created"]
    entry["show_in_gallery"] = False
    return entry


async def _merge_job_list(response):
    body = b"".join([chunk async for chunk in response.body_iterator])
    try:
        data = json.loads(body)
    except ValueError:
        return Response(body, status_code=response.status_code, media_type=response.media_type)
    live = [_jobs_list_entry(j) for j in _sched.jobs.values()
            if j["status"] in ("held", "queued", "starting", "running") and not j.get("interactive")]
    data["jobs"] = sorted(data.get("jobs", []) + live, key=lambda j: j.get("created_at", 0))
    data["busy"] = bool(data.get("busy") or live)
    return JSONResponse(data)


async def _scheduler_middleware(request: Request, call_next):
    forced = request.headers.get(FORCED_ID_HEADER)
    if forced:
        _forced_id.set([forced])
    if not ENABLED:
        return await call_next(request)
    path = request.url.path
    if request.method == "POST" and path in SUBMIT_PATHS:
        try:
            body = await request.json()
        except ValueError:
            body = None
        if isinstance(body, dict):
            try:
                return JSONResponse(submit_request(path, body))
            except HTTPException as exc:
                return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
    elif request.method == "POST" and RESUME_PATH.match(path) and (
            _job_in_path(path) or _adoptable_pipeline(RESUME_PATH.match(path).group(1))):
        pipeline_id = RESUME_PATH.match(path).group(1)
        try:
            if _job_in_path(path):
                job = get_scheduler().resubmit(pipeline_id, path)
            else:
                # Not started through the scheduler: queue it like a new run, on the GPUs
                # named in the request body or any free one.
                try:
                    body = await request.json()
                except ValueError:
                    body = {}
                body = body if isinstance(body, dict) else {}
                saved = _adoptable_pipeline(pipeline_id) or {}
                job = get_scheduler().submit(str(body.get("user") or ""), body.get("gpus"),
                                             {"video_model": saved.get("video_model") or ""},
                                             path=path, job_id=pipeline_id)
        except HTTPException as exc:
            return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
        return JSONResponse({"status": "resumed", "pipeline_id": job["id"]})
    elif request.method == "POST" and path in INTERACTIVE_PATHS:
        response = await _run_call(request, path)
        if response is not None:
            return response
    elif request.method == "GET" and path in INTERACTIVE_PROGRESS_PATHS:
        for job in _running_calls(request.query_params.get("user", "")):
            proxied = await _proxy_to_worker(request, job)
            if proxied is not None:
                return proxied
    elif path == "/api/v1/jobs" and request.method == "GET":
        return await _merge_job_list(await call_next(request))
    elif request.method == "GET" and path.startswith("/api/v1/status/") and not _job_in_path(path) \
            and _running_calls():
        # A job an interactive call started inside its worker (Director music) is polled by id.
        response = await call_next(request)
        if response.status_code != 404:
            return response
        for job in _running_calls():
            proxied = await _proxy_to_worker(request, job)
            if proxied is not None and proxied.status_code != 404:
                return proxied
        return response
    elif path.startswith("/api/v1/"):
        job = _job_in_path(path)
        if job and request.method == "GET" and path == f"/api/v1/director/pipeline/{job['id']}" \
                and RESUME_PATH.match(job.get("path", "")) and job["status"] in ("queued", "starting"):
            # The saved state still says "failed" until a worker picks the resume up.
            return JSONResponse({"id": job["id"], "status": "running", "phase": "resuming",
                                 "progress": {"current": 0, "total": 1, "message": job["message"]}})
        if job:
            proxied = await _proxy_to_worker(request, job)
            is_status = request.method == "GET" and path.startswith("/api/v1/status/")
            # A Director run's id is not a generation job inside its worker, so the worker answers 404.
            if proxied is not None and not (is_status and proxied.status_code == 404):
                return proxied
            if is_status:
                return JSONResponse(status_payload(job))
            if request.method == "GET" and path == f"/api/v1/director/pipeline/{job['id']}" \
                    and job["status"] in ("starting", "running"):
                # The front door only has the saved state, which reports a live run as crashed.
                return JSONResponse(_sched.snapshots.get(job["id"]) or {
                    "id": job["id"], "status": "running", "phase": "starting",
                    "progress": {"current": 0, "total": 1, "message": job["message"]}})
    return await call_next(request)


def install(api):
    api.include_router(router)
    api.add_event_handler("startup", start_scheduler)
    api.middleware("http")(_scheduler_middleware)


@router.get("/gpus", include_in_schema=False)
def gpu_dashboard():
    return FileResponse(HERE / "gpu_scheduler_dashboard.html")


def _require() -> Scheduler:
    if not ENABLED:
        raise HTTPException(404, "GPU scheduler is not enabled (start Maestro with MAESTRO_SCHEDULER=1)")
    return get_scheduler()


@router.get("/api/v1/gpus/state")
def gpu_state():
    return _require().state()


@router.post("/api/v1/gpus/jobs")
def gpu_submit(body: dict):
    request = body.get("request")
    if not isinstance(request, dict):
        raise HTTPException(400, "request (the Maestro generate body) is required")
    return _require().submit(str(body.get("user") or ""), body.get("gpus") or [], request)


@router.get("/api/v1/gpus/jobs/{job_id}")
def gpu_job(job_id: str):
    sched = _require()
    if job_id not in sched.jobs:
        raise HTTPException(404, "job not found")
    return sched.jobs[job_id]


@router.get("/api/v1/gpus/jobs/{job_id}/failure-report")
def gpu_failure_report(job_id: str):
    if not _ID_SEGMENT.fullmatch(job_id):
        raise HTTPException(404, "failure report not found")
    sched = _require()
    path = DATA / "failures" / f"{job_id}.json"
    if not path.exists():
        job = sched.jobs.get(job_id)
        if job and job["status"] == "failed":
            try:
                _save_failure_report(job)
            except OSError as exc:
                print(f"[scheduler] Job {job_id}: could not save failure report: {exc}", flush=True)
                raise HTTPException(500, "Could not save the failure report.") from exc
    if not path.is_file():
        raise HTTPException(404, "No failure report is available for this job.")
    return FileResponse(path, media_type="application/json", filename=f"maestro-failure-{job_id}.json")


@router.post("/api/v1/gpus/jobs/{job_id}/cancel")
async def gpu_cancel(job_id: str):
    return await _require().cancel(job_id)


@router.get("/api/v1/gpus/files/{name}")
def gpu_file(name: str):
    outputs = (APP / "outputs").resolve()
    path = (outputs / name).resolve()
    if outputs not in path.parents or not path.is_file():
        raise HTTPException(404, "file not found")
    return FileResponse(path)
