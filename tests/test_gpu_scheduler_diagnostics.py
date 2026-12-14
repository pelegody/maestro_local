import asyncio
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from services import gpu_scheduler as scheduler


def failed_job():
    return {
        "id": "1234abcd", "user": "test", "gpus": [1], "model_type": "ideogram46_dev_fp8",
        "created": 1, "started": 2, "finished": 3, "status": "failed", "error": "edit unchanged",
        "message": "generating", "progress": 0, "path": scheduler.GENERATE_PATH, "request": {},
    }


def test_report_keeps_only_this_jobs_log_and_redacts_credentials(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "DATA", tmp_path)
    log = tmp_path / "worker_1.log"
    log.write_bytes(b"OLD JOB ERROR\n")
    job = failed_job()
    job["log_start"] = log.stat().st_size
    with log.open("ab") as stream:
        stream.write(b"Traceback: current job\nhf_fixtureSecret\nAuthorization: Bearer secret\npassword=hidden\n")
    worker = SimpleNamespace(proc=SimpleNamespace(pid=42, poll=lambda: -9))
    scheduler._save_failure_report(job, {"phase": "decoding", "status": "running"}, worker)
    report = json.loads((tmp_path / "failures/1234abcd.json").read_text())
    assert report["stage"] == "decoding"
    assert report["worker_exit_code"] == -9
    assert "current job" in report["log_excerpt"]
    assert "OLD JOB ERROR" not in report["log_excerpt"]
    for secret in ("hf_fixtureSecret", "Bearer secret", "password=hidden"):
        assert secret not in report["log_excerpt"]
    assert report["log_error"] is None
    job["log_end"] = log.stat().st_size
    with log.open("ab") as stream:
        stream.write(b"NEXT JOB ERROR\n")
    bounded = scheduler._failure_report(job, None, worker)
    assert "NEXT JOB ERROR" not in bounded["log_excerpt"]


def test_legacy_report_omits_unrelated_logs_and_excerpt_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "DATA", tmp_path)
    (tmp_path / "worker_1.log").write_text("unrelated" + "x" * 40000)
    job = failed_job()
    legacy = scheduler._failure_report(job, None, None)
    assert legacy["log_excerpt"] == ""
    assert "older job" in legacy["log_error"]
    job["log_start"] = 0
    report = scheduler._failure_report(job, None, None)
    assert len(report["log_excerpt"]) == 32768
    assert "unrelated" not in report["log_excerpt"]


def test_worker_startup_failure_persists_traceback_and_job_boundary(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "DATA", tmp_path)
    sched = scheduler.Scheduler()
    job = failed_job()
    job.update(status="starting", finished=None)
    sched.jobs[job["id"]] = job
    sched.order = [job["id"]]

    async def fail_start(_gpus):
        raise RuntimeError("worker exited during startup")

    monkeypatch.setattr(sched, "_get_worker", fail_start)

    async def run():
        await sched._run(job)
        await sched.client.aclose()

    asyncio.run(run())
    report = json.loads((tmp_path / "failures/1234abcd.json").read_text())
    assert report["stage"] == "worker_startup"
    assert report["exception_type"] == "RuntimeError"
    assert "fail_start" in report["scheduler_traceback"]
    assert "1234abcd started" in report["log_excerpt"]
    assert job["status"] == "failed"
    assert job["failure_report_url"].endswith("/1234abcd/failure-report")
    saved = json.loads((tmp_path / "jobs.json").read_text())[0]
    assert saved["status"] == "failed"
    assert saved["log_start"] == 0


def test_terminal_scheduler_failure_overrides_stale_running_snapshot(monkeypatch):
    job = failed_job()
    monkeypatch.setattr(scheduler, "_sched", SimpleNamespace(
        snapshots={job["id"]: {"status": "running", "error": None, "step": 7}},
    ))
    result = scheduler.status_payload(job)
    assert result["status"] == "failed"
    assert result["error"] == "edit unchanged"
    assert result["step"] == 7


def test_completed_render_is_not_a_failure_even_if_worker_later_crashes(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "DATA", tmp_path)
    sched = scheduler.Scheduler()
    job = failed_job()
    sched.jobs[job["id"]] = job
    sched.order = [job["id"]]
    sched.workers[(1,)] = SimpleNamespace(proc=SimpleNamespace(pid=42, poll=lambda: -6))
    sched._finish(job, "completed", message="done")
    assert job["status"] == "completed"
    assert not (tmp_path / "failures").exists()
    asyncio.run(sched.client.aclose())


def test_submission_rejection_keeps_workers_exact_validation_reason(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "DATA", tmp_path)
    sched = scheduler.Scheduler()
    job = failed_job()
    job.update(status="starting", finished=None)
    sched.jobs[job["id"]] = job
    sched.order = [job["id"]]
    worker = SimpleNamespace(url="http://worker", busy=False, last_used=0,
                             proc=SimpleNamespace(pid=42, poll=lambda: None))

    async def get_worker(_gpus):
        sched.workers[(1,)] = worker
        return worker

    async def reject(*args, **kwargs):
        return httpx.Response(400, json={"detail": "Reference image is required"},
                              request=httpx.Request("POST", "http://worker/api/v1/generate"))

    monkeypatch.setattr(sched, "_get_worker", get_worker)
    monkeypatch.setattr(sched.client, "post", reject)

    async def run():
        await sched._run(job)
        await sched.client.aclose()

    asyncio.run(run())
    report = json.loads((tmp_path / "failures/1234abcd.json").read_text())
    assert report["stage"] == "submission"
    assert report["worker_http_status"] == 400
    assert "Reference image is required" in report["error"]
    assert json.loads(report["worker_response"])["detail"] == "Reference image is required"


def test_failure_report_route_recovers_legacy_job_and_rejects_path_traversal(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "DATA", tmp_path)
    job = failed_job()
    monkeypatch.setattr(scheduler, "_require", lambda: SimpleNamespace(jobs={job["id"]: job}))
    response = scheduler.gpu_failure_report(job["id"])
    assert Path(response.path).is_file()
    assert "maestro-failure-1234abcd.json" in response.headers["content-disposition"]
    with pytest.raises(scheduler.HTTPException) as error:
        scheduler.gpu_failure_report("../jobs")
    assert error.value.status_code == 404
    with pytest.raises(scheduler.HTTPException) as error:
        scheduler.gpu_failure_report("abcdef12")
    assert error.value.status_code == 404
