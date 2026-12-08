"""Multi-GPU parallel primitives shared by every Maestro model.

Ranks are laid out as ``rank = cfg_rank * sp_size + sp_rank``:

* sequence parallel (SP): the token sequence is sharded over ``sp_size`` ranks and
  self-attention uses a Ulysses all-to-all (sequence <-> heads).
* CFG parallel: ``cfg_size`` groups each evaluate a different guidance branch.

Nothing here is active unless :func:`init_parallel` has been called with a world
size above 1, so single-GPU instances are unaffected.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable

import torch
import torch.distributed as dist


@dataclass
class ParallelState:
    world_size: int
    rank: int
    sp_size: int
    cfg_size: int
    sp_group: object
    cfg_group: object

    @property
    def sp_rank(self) -> int:
        return self.rank % self.sp_size

    @property
    def cfg_rank(self) -> int:
        return self.rank // self.sp_size


_STATE: ParallelState | None = None


def init_parallel(sp_size: int = 1, cfg_size: int = 1, backend: str = "nccl") -> ParallelState:
    """Create SP and CFG process groups. Must be called by every rank (torchrun env)."""
    global _STATE
    if _STATE is not None:
        return _STATE
    if backend == "nccl":
        # Connect every NCCL channel at comm init instead of on first use (see _warmup).
        os.environ.setdefault("NCCL_RUNTIME_CONNECT", "0")
    if not dist.is_initialized():
        dist.init_process_group(backend)
    world, rank = dist.get_world_size(), dist.get_rank()
    if sp_size * cfg_size != world:
        raise ValueError(f"sp_size*cfg_size ({sp_size}*{cfg_size}) must equal world size {world}")
    if backend == "nccl":
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    sp_group = cfg_group = None
    # new_group must be called by all ranks for every group, in the same order.
    for c in range(cfg_size):
        group = dist.new_group(list(range(c * sp_size, (c + 1) * sp_size)))
        if rank // sp_size == c:
            sp_group = group
    for s in range(sp_size):
        group = dist.new_group(list(range(s, world, sp_size)))
        if rank % sp_size == s:
            cfg_group = group
    _STATE = ParallelState(world, rank, sp_size, cfg_size, sp_group, cfg_group)
    if backend == "nccl":
        _warmup(world, sp_group, sp_size, cfg_group, cfg_size)
    return _STATE


def _warmup(world: int, sp_group, sp_size: int, cfg_group, cfg_size: int) -> None:
    """Run every collective we use once, right at startup.

    NCCL's proxy thread wedges in a blocking accept() once anything that is not a
    NCCL peer connects to its listening port (Pinokio probes every new local port
    with an HTTP request). Any connection set up lazily after that, e.g. the ring
    for a job's first all_gather, then waits forever. Connecting everything here,
    seconds after the ports open, keeps later jobs off the proxy.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    groups = [(None, world), (sp_group, sp_size), (cfg_group, cfg_size)]
    for group, size in groups:
        if size <= 1:
            continue
        x = torch.ones(size * 1024, device=device, dtype=torch.bfloat16)
        dist.all_reduce(x, group=group)
        dist.all_gather([torch.empty_like(x) for _ in range(size)], x, group=group)
        dist.all_to_all_single(torch.empty_like(x), x, group=group)
        dist.broadcast(x, src=dist.get_global_rank(group, 0) if group is not None else 0, group=group)
    torch.cuda.synchronize(device)


def get_state() -> ParallelState | None:
    return _STATE


def sp_size() -> int:
    return _STATE.sp_size if _STATE else 1


def cfg_size() -> int:
    return _STATE.cfg_size if _STATE else 1


def sp_active() -> bool:
    return sp_size() > 1


def cfg_active() -> bool:
    return cfg_size() > 1


# ---------------------------------------------------------------- sequence sharding

def shard_sequence(x: torch.Tensor, dim: int = 1) -> tuple[torch.Tensor, int]:
    """Return this rank's shard of ``x`` along ``dim`` (end-padded to a multiple of sp_size).

    Also returns the true global length so :func:`gather_sequence` can trim the padding.
    """
    if not sp_active():
        return x, x.size(dim)
    size, length = _STATE.sp_size, x.size(dim)
    pad = (-length) % size
    if pad:
        shape = list(x.shape)
        shape[dim] = pad
        x = torch.cat([x, x.new_zeros(shape)], dim=dim)
    return x.chunk(size, dim=dim)[_STATE.sp_rank].contiguous(), length


def gather_sequence(x: torch.Tensor, true_len: int, dim: int = 1) -> torch.Tensor:
    """Inverse of :func:`shard_sequence`."""
    if not sp_active():
        return x
    parts = [torch.empty_like(x) for _ in range(_STATE.sp_size)]
    dist.all_gather(parts, x.contiguous(), group=_STATE.sp_group)
    return torch.cat(parts, dim=dim).narrow(dim, 0, true_len)


_SP_LEN: int | None = None


class sp_sequence:
    """Context manager marking that activations are SP shards of a ``true_len`` sequence."""

    def __init__(self, true_len: int | None):
        self.true_len = true_len if sp_active() else None

    def __enter__(self):
        global _SP_LEN
        self._prev, _SP_LEN = _SP_LEN, self.true_len
        return self

    def __exit__(self, *exc):
        global _SP_LEN
        _SP_LEN = self._prev


def current_sp_len() -> int | None:
    """Unpadded global length while inside :class:`sp_sequence`, else None."""
    return _SP_LEN


def shard_bounds(true_len: int) -> tuple[int, int, int]:
    """(start, stop, padded_len) of this rank's shard of a ``true_len`` sequence."""
    size = _STATE.sp_size
    padded = true_len + (-true_len) % size
    per_rank = padded // size
    return _STATE.sp_rank * per_rank, (_STATE.sp_rank + 1) * per_rank, padded


def apply_on_full(local: torch.Tensor, true_len: int, fn: Callable[[torch.Tensor], object]) -> torch.Tensor:
    """Run an in-place op that needs the whole sequence (e.g. RoPE) on a local shard.

    The shard is scattered into a zero buffer, ``fn`` runs on the unpadded view and
    the shard is read back. Costs one extra elementwise pass and no communication.
    """
    start, stop, padded = shard_bounds(true_len)
    buf = local.new_zeros((local.size(0), padded, *local.shape[2:]))
    buf[:, start:stop] = local
    fn(buf[:, :true_len])
    return buf[:, start:stop].contiguous()


def any_rank(flag: bool) -> bool:
    """True if ``flag`` is set on any rank (keeps interrupt handling in lockstep)."""
    if _STATE is None:
        return flag
    t = torch.tensor([1 if flag else 0], device=torch.device("cuda", torch.cuda.current_device()))
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item())


# ------------------------------------------------------------------- Ulysses attention

def _seq_to_heads(x: torch.Tensor) -> torch.Tensor:
    """[B, L/P, H, D] -> [B, L, H/P, D]"""
    p = _STATE.sp_size
    b, ls, h, d = x.shape
    x = x.reshape(b, ls, p, h // p, d).permute(2, 0, 1, 3, 4).contiguous()
    out = torch.empty_like(x)
    dist.all_to_all_single(out, x, group=_STATE.sp_group)
    return out.permute(1, 0, 2, 3, 4).reshape(b, p * ls, h // p, d)


def _heads_to_seq(x: torch.Tensor) -> torch.Tensor:
    """[B, L, H/P, D] -> [B, L/P, H, D]"""
    p = _STATE.sp_size
    b, l, hp, d = x.shape
    x = x.reshape(b, p, l // p, hp, d).permute(1, 0, 2, 3, 4).contiguous()
    out = torch.empty_like(x)
    dist.all_to_all_single(out, x, group=_STATE.sp_group)
    return out.permute(1, 2, 0, 3, 4).reshape(b, l // p, p * hp, d)


def ulysses_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    true_len: int | None = None,
) -> torch.Tensor:
    """Self-attention over a sequence sharded across the SP group.

    ``q/k/v`` are local shards ``[B, L/P, H, D]`` (H divisible by sp_size) and
    ``attn_fn`` is any dense attention taking and returning ``[B, L, H/P, D]``.
    ``true_len`` is the unpadded global length; trailing pad tokens are dropped
    before attention and restored afterwards.
    """
    if not sp_active():
        return attn_fn(q, k, v)
    p = _STATE.sp_size
    if q.size(2) % p:
        raise ValueError(f"attention heads ({q.size(2)}) must be divisible by sp_size ({p})")
    q, k, v = _seq_to_heads(q), _seq_to_heads(k), _seq_to_heads(v)
    full = q.size(1)
    if true_len is not None and true_len < full:
        q, k, v = q[:, :true_len], k[:, :true_len], v[:, :true_len]
    out = attn_fn(q, k, v)
    if out.size(1) < full:
        out = torch.cat([out, out.new_zeros(out.size(0), full - out.size(1), *out.shape[2:])], dim=1)
    return _heads_to_seq(out)


# ----------------------------------------------------------------------- CFG parallel

def cfg_branch_all_gather(local: torch.Tensor) -> list[torch.Tensor]:
    """Collect each CFG group's output (one tensor per branch, ordered by cfg_rank)."""
    if not cfg_active():
        return [local]
    parts = [torch.empty_like(local) for _ in range(_STATE.cfg_size)]
    dist.all_gather(parts, local.contiguous(), group=_STATE.cfg_group)
    return parts


def broadcast_from_root(obj):
    """Broadcast a picklable object from rank 0 so all ranks run identical inputs."""
    if _STATE is None:
        return obj
    box = [obj]
    dist.broadcast_object_list(box, src=0)
    return box[0]
