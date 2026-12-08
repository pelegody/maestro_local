"""Maestro GPU scheduler.

One port for every user. Each job names the GPUs it wants; a GPU never runs two
jobs at once, so jobs that overlap wait in a FIFO queue. For every GPU set the
scheduler starts a Maestro worker (one process, or torchrun for several GPUs),
keeps it warm for a while, and stops it when other GPUs need the memory.

Run from the repo root:  app/env/bin/python scheduler/server.py
Settings (environment):
  MAESTRO_SCHED_PORT        dashboard/API port (default 42001)
  MAESTRO_SCHED_GPUS        GPUs the scheduler owns (default 0,1,2,3,4,5,6,7)
  MAESTRO_SCHED_IDLE        seconds a warm worker is kept (default 600)
  MAESTRO_SCHED_DATA        job history directory
  MAESTRO_NVML_LIB          directory with a matching libnvidia-ml (NCCL workaround)
"""
import asyncio
import json
import os
import signal
import socket
import subprocess
import time
import uuid
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app"
HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("MAESTRO_SCHED_DATA", HERE / "data"))
PORT = int(os.environ.get("MAESTRO_SCHED_PORT", "42001"))
GPU_IDS = [int(x) for x in os.environ.get("MAESTRO_SCHED_GPUS", "0,1,2,3,4,5,6,7").split(",")]
IDLE_SECONDS = float(os.environ.get("MAESTRO_SCHED_IDLE", "600"))
NVML_LIB = os.environ.get("MAESTRO_NVML_LIB", "/home/astera/nvml-595.71.05/lib")
WORKER_BOOT_TIMEOUT = 900
ALLOWED_GPU_COUNTS = (1, 2, 4, 8)

# Models whose transformer has sequence-parallel support (shared/parallel.py).
MULTI_GPU_PREFIXES = ("ltx2_19B", "ltx2_22B", "minimax_h3")
MULTI_GPU_BLOCKED = ("minimax_h3_fasth3", "minimax_h3_vdn")

TERMINAL_OK = {"complete", "completed", "done", "finished", "success", "succeeded"}
TERMINAL_CANCELLED = {"cancelled", "canceled", "interrupted", "stopped"}
TERMINAL_FAILED = {"error", "failed"}


def supports_multi_gpu(model_type: str) -> bool:
    return model_type.startswith(MULTI_GPU_PREFIXES) and not model_type.startswith(MULTI_GPU_BLOCKED)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Worker:
    def __init__(self, gpus: tuple):
        self.gpus = gpus
        self.port = free_port()
        self.busy = False
        self.last_used = time.time()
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
            OMP_NUM_THREADS="16",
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
                                start_new_session=True)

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
        self.client = httpx.AsyncClient(timeout=30)
        self.gpu_stats: dict[int, dict] = {}
        self._load()

    # ---------- persistence ----------
    def _load(self):
        path = DATA / "jobs.json"
        if not path.exists():
            return
        for job in json.loads(path.read_text()):
            if job["status"] in ("queued", "starting", "running"):
                job.update(status="failed", error="scheduler restarted", finished=time.time())
            self.jobs[job["id"]] = job
            self.order.append(job["id"])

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
            })
        queued = self._queued()
        ahead = list(self._active())
        for pos, job in enumerate(queued, 1):
            job["position"] = pos
            wanted = set(job["gpus"])
            job["waiting_on"] = sorted({f"{o['user']} (GPU {','.join(map(str, o['gpus']))})"
                                        for o in ahead if wanted & set(o["gpus"])})
            ahead.append(job)
        recent = [self.jobs[i] for i in reversed(self.order[-40:])
                  if self.jobs[i]["status"] not in ("queued", "starting", "running")]
        return {"gpus": gpus, "running": self._active(), "queue": queued, "recent": recent,
                "multi_gpu_models": list(MULTI_GPU_PREFIXES), "blocked": list(MULTI_GPU_BLOCKED)}

    # ---------- submit / cancel ----------
    def submit(self, user: str, gpus: list, request: dict) -> dict:
        gpus = sorted(set(int(g) for g in gpus))
        if not gpus or any(g not in GPU_IDS for g in gpus):
            raise HTTPException(400, f"gpus must be a non-empty subset of {GPU_IDS}")
        if len(gpus) not in ALLOWED_GPU_COUNTS:
            raise HTTPException(400, f"choose 1, 2, 4 or 8 GPUs (got {len(gpus)})")
        model_type = str(request.get("model_type") or "")
        if not model_type:
            raise HTTPException(400, "request.model_type is required")
        if len(gpus) > 1 and not supports_multi_gpu(model_type):
            raise HTTPException(400, f"{model_type} does not support multi-GPU yet; choose a single GPU")
        job = {"id": uuid.uuid4().hex[:8], "user": (user or "anonymous")[:40], "gpus": gpus,
               "model_type": model_type, "request": request, "status": "queued",
               "message": "waiting for GPUs", "progress": 0, "created": time.time(),
               "started": None, "finished": None, "outputs": [], "error": None}
        self.jobs[job["id"]] = job
        self.order.append(job["id"])
        self._save()
        return job

    async def cancel(self, job_id: str):
        job = self.jobs.get(job_id)
        if not job:
            raise HTTPException(404, "job not found")
        if job["status"] == "queued":
            self._finish(job, "cancelled", message="cancelled while queued")
        elif job["status"] in ("starting", "running"):
            worker = self.workers.get(tuple(job["gpus"]))
            if worker and job.get("worker_job"):
                try:
                    await self.client.post(f"{worker.url}/api/v1/cancel/{job['worker_job']}")
                except httpx.HTTPError:
                    pass
        return job

    def _finish(self, job, status, message=None, error=None):
        job.update(status=status, finished=time.time(), error=error)
        if message:
            job["message"] = message
        self._save()

    # ---------- scheduling ----------
    async def tick(self):
        blocked = {g for j in self._active() for g in j["gpus"]}
        for job in self._queued():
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
                del self.workers[key]

    async def _get_worker(self, gpus: tuple) -> Worker:
        worker = self.workers.get(gpus)
        if worker and worker.alive():
            return worker
        for key, other in list(self.workers.items()):
            if set(key) & set(gpus):
                await asyncio.to_thread(other.stop)
                del self.workers[key]
        worker = Worker(gpus)
        self.workers[gpus] = worker
        await worker.wait_ready(self.client)
        return worker

    async def _run(self, job):
        gpus = tuple(job["gpus"])
        worker = None
        failed = False
        try:
            worker = await self._get_worker(gpus)
            worker.busy = True
            job.update(status="running", message="submitting")
            resp = await self.client.post(worker.url + "/api/v1/generate", json=job["request"])
            resp.raise_for_status()
            job["worker_job"] = resp.json()["job_id"]
            errors = 0
            while True:
                await asyncio.sleep(2)
                if not worker.alive():
                    raise RuntimeError("worker died during the job")
                try:
                    data = (await self.client.get(f"{worker.url}/api/v1/status/{job['worker_job']}")).json()
                    errors = 0
                except (httpx.HTTPError, ValueError):
                    # A busy worker can drop a poll; only give up after repeated failures.
                    errors += 1
                    if errors > 15:
                        raise
                    continue
                job["progress"] = data.get("progress") or 0
                job["message"] = data.get("message") or data.get("phase") or ""
                status = str(data.get("status", "")).lower()
                if status in TERMINAL_OK | TERMINAL_CANCELLED | TERMINAL_FAILED:
                    job["outputs"] = self._outputs(data.get("output_files"))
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
            self._finish(job, "failed", error=f"{type(exc).__name__}: {exc}")
        finally:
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
                out.append({"name": name, "url": f"/files/{name}"})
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

    async def background(self):
        last_poll = 0.0
        while True:
            try:
                if time.time() - last_poll > 2:
                    await asyncio.to_thread(self._poll_gpus)
                    last_poll = time.time()
                await self.tick()
            except Exception as exc:
                print("[scheduler] tick error:", exc, flush=True)
            await asyncio.sleep(1)

    def shutdown(self):
        for worker in self.workers.values():
            worker.stop()


app = FastAPI(title="Maestro GPU scheduler")
sched = Scheduler()


@app.on_event("startup")
async def _start():
    asyncio.create_task(sched.background())


@app.on_event("shutdown")
def _stop():
    sched.shutdown()


@app.get("/")
def dashboard():
    return FileResponse(HERE / "dashboard.html")


@app.get("/api/state")
def api_state():
    return sched.state()


@app.post("/api/jobs")
def api_submit(body: dict):
    request = body.get("request")
    if not isinstance(request, dict):
        raise HTTPException(400, "request (the Maestro generate body) is required")
    return sched.submit(str(body.get("user") or ""), body.get("gpus") or [], request)


@app.get("/api/jobs/{job_id}")
def api_job(job_id: str):
    if job_id not in sched.jobs:
        raise HTTPException(404, "job not found")
    return sched.jobs[job_id]


@app.post("/api/jobs/{job_id}/cancel")
async def api_cancel(job_id: str):
    return await sched.cancel(job_id)


@app.get("/files/{name}")
def api_file(name: str):
    path = (APP / "outputs" / name).resolve()
    if (APP / "outputs").resolve() not in path.parents or not path.is_file():
        raise HTTPException(404, "file not found")
    return FileResponse(path)


if __name__ == "__main__":
    print(f"Maestro scheduler on GPUs {GPU_IDS}: http://127.0.0.1:{PORT}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="warning")
