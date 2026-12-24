"""Job mirroring and segment splitting for multi-GPU generation.

Rank 0 runs the full Maestro app. Every other rank only runs :func:`follower_main`,
which receives each job's parameters from rank 0 and executes the identical
``wgp.generate_video`` so the model's sequence-parallel collectives line up.
Models without sequence parallelism (SCAIL-2) use :func:`render_segments`
instead: each rank renders different shots of the same job, with no collectives.

Start with ``MAESTRO_MULTIGPU=1 torchrun --nproc_per_node=N launch.py``.
"""
from __future__ import annotations

import contextlib
import json
import os
import random
import shutil
import threading
import time
import traceback
import uuid

import torch
import torch.distributed as dist

from shared import parallel

_STOP = {"stop": True}
_PUBLISHED_KEY = "maestro/jobs_published"


def die_with_parent():
    """Kill this rank if torchrun goes away, so a stopped worker never keeps holding GPU memory."""
    import ctypes
    import signal
    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL)


def enabled() -> bool:
    return os.environ.get("MAESTRO_MULTIGPU") == "1" and int(os.environ.get("WORLD_SIZE", "1")) > 1


def rank() -> int:
    return int(os.environ.get("RANK", "0"))


def init() -> None:
    """Join the process group; ranks are split into ``sp`` x ``cfg`` by env."""
    if parallel.get_state() is not None:
        return
    world = int(os.environ["WORLD_SIZE"])
    cfg = int(os.environ.get("MAESTRO_CFG_SIZE", "1"))
    if int(os.environ.get("LOCAL_WORLD_SIZE", world)) == world:
        # Single node: keep NCCL/gloo sockets off the LAN (scanners there would hit
        # NCCL's proxy socket too; see parallel._warmup).
        os.environ.setdefault("NCCL_SOCKET_IFNAME", "lo")
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    parallel.init_parallel(world // cfg, cfg)


def _picklable(task: dict) -> dict:
    # Private keys carry rank-0-only callbacks and background-save handles.
    return {k: v for k, v in task.items() if not str(k).startswith("_")}


def _send(obj) -> None:
    """Rank 0: wake the followers through the rendezvous store, then broadcast ``obj``.

    Idle followers wait on the store, not inside an NCCL broadcast: a rank blocked in a
    pending collective stalls its NCCL watchdog, which then reports a false timeout and
    aborts the worker when the next job arrives more than 10 minutes later.
    """
    dist.distributed_c10d._get_default_store().add(_PUBLISHED_KEY, 1)
    dist.broadcast_object_list([obj], src=0)


def _receive(seen: int):
    """Follower: sleep until rank 0 sends message ``seen + 1``, then receive it."""
    store = dist.distributed_c10d._get_default_store()
    while store.add(_PUBLISHED_KEY, 0) <= seen:
        time.sleep(0.2)
    box = [None]
    dist.broadcast_object_list(box, src=0)
    return box[0]


def publish(task: dict, params: dict, server_config: dict) -> dict:
    """Rank 0: send one job to all followers. Returns the params every rank must use."""
    params = dict(params)
    seed = params.get("seed")
    if seed is None or seed < 0:
        params["seed"] = random.randint(0, 999999999)
    _send({"task": _picklable(task), "params": params, "server_config": dict(server_config)})
    return params


def independent_segments(model_type) -> bool:
    """Models without sequence-parallel support: GPUs render separate segments instead of mirroring."""
    return str(model_type or "").startswith("scail2")


def world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def _claim_segments(store, batch: str, count: int, render) -> None:
    """Every rank: render the next unclaimed segment until none are left or one fails."""
    while not (store.add(f"{batch}/abort", 0) or store.add(f"{batch}/failed", 0)):
        index = store.add(f"{batch}/next", 1) - 1
        if index >= count:
            break
        try:
            store.set(f"{batch}/result/{index}", json.dumps(render(index)))
            store.add(f"{batch}/done", 1)
        except BaseException as exc:
            traceback.print_exc()
            # Only the first failure: ranks aborted because of it fail too.
            if store.add(f"{batch}/failed", 1) == 1:
                store.set(f"{batch}/error", f"Segment {index + 1}: {exc}")
    store.add(f"{batch}/finished", 1)


@contextlib.contextmanager
def _abort_watch(store, batch: str, state: dict):
    """Relay a cancel or another rank's failure into this rank's running generation."""
    stop = threading.Event()

    def watch():
        import wgp

        while not stop.wait(0.5):
            if store.add(f"{batch}/abort", 0) or store.add(f"{batch}/failed", 0):
                state["gen"]["abort"] = True
                if getattr(wgp, "wan_model", None) is not None:
                    wgp.wan_model._interrupt = True

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def _render_segment(segment: dict, index: int, out_dir: str, state: dict) -> list:
    """Run one segment in a private directory, then move its files into ``out_dir``."""
    import wgp

    # Segments share prompt and seed, so ranks would otherwise pick identical filenames.
    private = os.path.join(out_dir, f".segment{index:04d}")
    os.makedirs(private, exist_ok=True)
    saved = wgp.save_path, wgp.image_save_path, wgp.audio_save_path
    wgp.save_path = wgp.image_save_path = wgp.audio_save_path = private
    gen = state["gen"]
    gen.update(prompt_no=index + 1, abort=False)

    def outputs():
        return list(gen.get("artifact_list") or []) + list(gen.get("file_list") or [])

    before = set(outputs())
    errors = []
    try:
        wgp.generate_video(
            segment["task"],
            lambda cmd, data=None: errors.append(str(data)) if cmd == "error" else None,
            plugin_data=segment["plugin_data"],
            **{**segment["params"], "state": state},
        )
        if errors:
            raise RuntimeError(errors[-1])
        produced = dict.fromkeys(p for p in outputs() if p not in before and os.path.isfile(p))
        if not produced:
            raise RuntimeError("generation produced no output; see the worker log")
        moved = {}
        for name in os.listdir(private):
            source = os.path.join(private, name)
            moved[source] = os.path.join(out_dir, f"seg{index:04d}_{name}")
            os.replace(source, moved[source])
        return [moved.get(path, path) for path in produced]
    finally:
        wgp.save_path, wgp.image_save_path, wgp.audio_save_path = saved
        shutil.rmtree(private, ignore_errors=True)


def _run_segments(store, job: dict) -> None:
    segments, state = job["segments"], job["state"]
    with _abort_watch(store, job["batch"], state):
        _claim_segments(
            store, job["batch"], len(segments),
            lambda index: _render_segment(segments[index], index, job["out_dir"], state),
        )


def render_segments(segments: list, state: dict, out_dir: str, server_config: dict,
                    is_cancelled, on_progress) -> list | None:
    """Rank 0: render independent segments across all ranks.

    Returns the output paths of each segment in order, or ``None`` if cancelled.
    Does not return until every rank has stopped writing into ``out_dir``.
    """
    batch = f"maestro/segments/{uuid.uuid4().hex}"
    store = dist.distributed_c10d._get_default_store()
    job = {
        "batch": batch, "segments": [{**s, "task": _picklable(s["task"])} for s in segments],
        "state": state, "out_dir": out_dir, "server_config": dict(server_config),
    }
    _send(job)
    local = threading.Thread(target=_run_segments, args=(store, job), daemon=True)
    local.start()
    reported = None
    while local.is_alive() or store.add(f"{batch}/finished", 0) < world_size():
        if is_cancelled():
            store.add(f"{batch}/abort", 1)
        done = store.add(f"{batch}/done", 0)
        if done != reported:
            reported = done
            on_progress(done, len(segments))
        time.sleep(0.5)
    if is_cancelled():
        return None
    if store.add(f"{batch}/failed", 0):
        raise RuntimeError(store.get(f"{batch}/error").decode())
    return [json.loads(store.get(f"{batch}/result/{i}")) for i in range(len(segments))]


def shutdown() -> None:
    if enabled() and parallel.get_state() is not None and rank() == 0:
        _send(_STOP)


def follower_main() -> None:
    import types

    import wgp

    # Followers run the complete job (sliding windows continue from decoded frames) but
    # write into a scratch directory that is wiped after every job; rank 0 owns the outputs.
    scratch = os.path.join(os.environ.get("MAESTRO_MULTIGPU_SCRATCH", "/dev/shm"), f"maestro_rank{rank()}")
    os.makedirs(scratch, exist_ok=True)
    wgp.save_path = wgp.image_save_path = wgp.audio_save_path = scratch
    if not hasattr(wgp, "app"):
        wgp.app = types.SimpleNamespace()  # prepare_inputs_dict probes the UI app for plugins
    init()
    print(f"[Maestro multi-GPU] rank {rank()} ready", flush=True)
    received = 0
    while True:
        job = _receive(received)
        received += 1
        if job.get("stop"):
            return
        wgp.server_config.update(
            {k: v for k, v in job["server_config"].items() if k not in ("save_path", "image_save_path", "audio_save_path")}
        )
        # Previews are rank 0's job; a different preview decoder would also force a model reload.
        if "segments" in job:
            _run_segments(
                dist.distributed_c10d._get_default_store(),
                {**job, "state": {**job["state"], "_generation_preview_mode": "off"}},
            )
            continue
        job["params"]["state"] = {**job["params"]["state"], "_generation_preview_mode": "off"}
        try:
            wgp.generate_video(job["task"], lambda *a, **k: None, **job["params"])
        except Exception as exc:  # rank 0 reports the error; stay alive for the next job
            print(f"[Maestro multi-GPU] rank {rank()} job failed: {exc}", flush=True)
            traceback.print_exc()
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
            os.makedirs(scratch, exist_ok=True)
