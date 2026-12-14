"""Job mirroring for multi-GPU generation.

Rank 0 runs the full Maestro app. Every other rank only runs :func:`follower_main`,
which receives each job's parameters from rank 0 and executes the identical
``wgp.generate_video`` so the model's sequence-parallel collectives line up.

Start with ``MAESTRO_MULTIGPU=1 torchrun --nproc_per_node=N launch.py``.
"""
from __future__ import annotations

import os
import random
import time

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


def shutdown() -> None:
    if enabled() and parallel.get_state() is not None and rank() == 0:
        _send(_STOP)


def follower_main() -> None:
    import shutil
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
        job["params"]["state"] = {**job["params"]["state"], "_generation_preview_mode": "off"}
        try:
            wgp.generate_video(job["task"], lambda *a, **k: None, **job["params"])
        except Exception as exc:  # rank 0 reports the error; stay alive for the next job
            import traceback

            print(f"[Maestro multi-GPU] rank {rank()} job failed: {exc}", flush=True)
            traceback.print_exc()
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
            os.makedirs(scratch, exist_ok=True)
