"""Correctness + speed check for shared.parallel (run on idle GPUs).

    CUDA_VISIBLE_DEVICES=4,5,6,7 env/bin/torchrun --nproc_per_node=4 \
        scripts/bench_parallel.py --sp 4 --cfg 1
"""
import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app"))
from shared import parallel  # noqa: E402


def sdpa(q, k, v):
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return out.transpose(1, 2)


def timed(fn, iters=10):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / iters * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sp", type=int, default=4)
    ap.add_argument("--cfg", type=int, default=1)
    ap.add_argument("--tokens", type=int, default=40001)  # deliberately not divisible
    ap.add_argument("--heads", type=int, default=40)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--cpu", action="store_true", help="gloo/CPU correctness only")
    args = ap.parse_args()

    st = parallel.init_parallel(args.sp, args.cfg, backend="gloo" if args.cpu else "nccl")
    dev = torch.device("cpu") if args.cpu else torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0)
    shape = (1, args.tokens, args.heads, args.dim)
    q, k, v = (torch.randn(shape, device=dev, dtype=torch.float32 if args.cpu else torch.bfloat16) for _ in range(3))

    ref = sdpa(q, k, v)
    qs, true_len = parallel.shard_sequence(q)
    ks, _ = parallel.shard_sequence(k)
    vs, _ = parallel.shard_sequence(v)
    out = parallel.ulysses_attention(qs, ks, vs, sdpa, true_len)
    got = parallel.gather_sequence(out, true_len)
    err = (got.float() - ref.float()).abs().max().item()

    t_single = timed(lambda: sdpa(q, k, v))
    t_sp = timed(lambda: parallel.ulysses_attention(qs, ks, vs, sdpa, true_len))
    if st.rank == 0:
        print(f"max abs err {err:.4g} | single {t_single:.1f} ms | sp{args.sp} {t_sp:.1f} ms | "
              f"speedup {t_single / t_sp:.2f}x")
    assert err < 2e-2, err


if __name__ == "__main__":
    main()
