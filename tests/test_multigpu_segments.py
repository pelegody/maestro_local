import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest
from fastapi import HTTPException

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
from services import gpu_scheduler as scheduler

# Two CPU ranks over gloo run the real protocol with a stand-in for wgp.
RANKS = textwrap.dedent("""
    import os, sys, time, types
    from pathlib import Path
    import torch.distributed as dist

    mode, out = sys.argv[1], Path(sys.argv[2])
    wgp = sys.modules["wgp"] = types.ModuleType("wgp")
    wgp.save_path = wgp.image_save_path = wgp.audio_save_path = str(out)
    wgp.server_config, wgp.wan_model = {}, None

    def generate_video(task, send_cmd, plugin_data, state, **params):
        index = task["id"]
        if mode == "fail" and index == 2:
            send_cmd("error", "boom")
            return
        deadline = time.time() + (60 if mode == "cancel" else 0.3)
        while time.time() < deadline and not state["gen"]["abort"]:
            time.sleep(0.05)
        if state["gen"]["abort"]:
            return
        path = os.path.join(wgp.save_path, "same_name.mp4")
        Path(path).write_text(f"{index} {os.environ['RANK']}")
        state["gen"].setdefault("artifact_list", []).append(path)

    wgp.generate_video = generate_video
    from shared import multigpu

    dist.init_process_group("gloo")
    if multigpu.rank():
        job = multigpu._receive(0)
        multigpu._run_segments(dist.distributed_c10d._get_default_store(), job)
    else:
        segments = [{"task": {"id": i}, "params": {}, "plugin_data": {}} for i in range(5)]
        started = time.time()
        try:
            results = multigpu.render_segments(
                segments, {"gen": {}}, str(out), {},
                is_cancelled=lambda: mode == "cancel" and time.time() - started > 1,
                on_progress=lambda *a: None,
            )
        except RuntimeError as exc:
            print("ERROR", exc)
        else:
            if results is None:
                print("CANCELLED")
            else:
                texts = [Path(paths[0]).read_text().split() for paths in results]
                print("ORDER", [int(t[0]) for t in texts], "RANKS", sorted({t[1] for t in texts}))
    dist.destroy_process_group()
""")


def run_ranks(tmp_path, mode):
    script = tmp_path / "ranks.py"
    script.write_text(RANKS)
    out = tmp_path / "out"
    out.mkdir()
    port = str(scheduler.free_port())
    processes = [
        subprocess.Popen(
            [sys.executable, str(script), mode, str(out)],
            env={**os.environ, "PYTHONPATH": str(APP), "RANK": str(rank), "WORLD_SIZE": "2",
                 "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": port, "GLOO_SOCKET_IFNAME": "lo"},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        for rank in (0, 1)
    ]
    try:
        output = [p.communicate(timeout=60)[0] for p in processes]
    finally:
        for p in processes:
            p.kill()
    assert [p.returncode for p in processes] == [0, 0], output
    assert not list(out.glob(".segment*"))
    return output[0]


def test_ranks_split_segments_and_return_them_in_order(tmp_path):
    assert "ORDER [0, 1, 2, 3, 4] RANKS ['0', '1']" in run_ranks(tmp_path, "ok")


def test_failed_segment_stops_the_batch(tmp_path):
    assert "ERROR Segment 3: boom" in run_ranks(tmp_path, "fail")


def test_cancel_reaches_every_rank(tmp_path):
    assert "CANCELLED" in run_ranks(tmp_path, "cancel")


def test_only_recast_may_use_several_gpus_without_sequence_parallelism(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "DATA", tmp_path)
    queue = scheduler.Scheduler()
    assert queue.submit("u", [0, 1], {}, path=scheduler.RECAST_PATH)["gpus"] == [0, 1]
    with pytest.raises(HTTPException):
        queue.submit("u", [0, 1], {"model_type": "scail2_14B_recast_fast"})
