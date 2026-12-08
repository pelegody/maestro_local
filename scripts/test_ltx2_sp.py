"""LTX2 transformer: single-GPU vs sequence-parallel equivalence on a small random model.

    NCCL_NVLS_ENABLE=0 CUDA_VISIBLE_DEVICES=4,5,6,7 app/env/bin/torchrun --nproc_per_node=4 \
        scripts/test_ltx2_sp.py --sp 4
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app"))
from shared import parallel  # noqa: E402
from models.ltx2.ltx_core.model.transformer.model import LTXModel, LTXModelType  # noqa: E402
from models.ltx2.ltx_core.model.transformer.modality import Modality  # noqa: E402
from models.ltx2.ltx_core.model.transformer.rope import LTXRopeType  # noqa: E402


def make_inputs(dev, frames, h, w, audio_tokens, caption_channels, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, device=dev, generator=g, dtype=torch.bfloat16)
    t = frames * h * w
    f = torch.arange(frames, device=dev).repeat_interleave(h * w)
    y = torch.arange(h, device=dev).repeat_interleave(w).repeat(frames)
    x = torch.arange(w, device=dev).repeat(frames * h)
    pos = torch.stack([f, y, x]).float()[None]  # (1, 3, T)
    pos = torch.stack([pos, pos + 1], dim=-1)  # (1, 3, T, 2) start/end
    video = Modality(
        latent=rnd(1, t, 128), sigma=torch.tensor([0.7], device=dev),
        timesteps=torch.full((1, t), 0.7, device=dev), positions=pos,
        context=rnd(1, 16, caption_channels),
    )
    apos = torch.arange(audio_tokens, device=dev).float()[None, None, :, None].repeat(1, 1, 1, 2)
    audio = Modality(
        latent=rnd(1, audio_tokens, 128), sigma=torch.tensor([0.7], device=dev),
        timesteps=torch.full((1, audio_tokens), 0.7, device=dev), positions=apos,
        context=rnd(1, 16, caption_channels),
    )
    return video, audio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sp", type=int, default=4)
    ap.add_argument("--rope", default="interleaved")
    args = ap.parse_args()
    parallel.init_parallel(args.sp, 1)
    dev = torch.device("cuda", torch.cuda.current_device())

    torch.manual_seed(0)
    cap = 64
    model = LTXModel(
        model_type=LTXModelType.AudioVideo, num_attention_heads=8, attention_head_dim=32,
        audio_num_attention_heads=8, audio_attention_head_dim=16, num_layers=4,
        cross_attention_dim=256, audio_cross_attention_dim=128, caption_channels=cap,
        rope_type=LTXRopeType(args.rope), apply_gated_attention=True,
    )
    with torch.no_grad():
        for name, prm in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                prm.fill_(1.0)
            else:
                prm.normal_(0, 0.05 if "scale_shift" not in name else 0.02)
    model = model.to(dev, torch.bfloat16).eval()

    video, audio = make_inputs(dev, 3, 5, 7, 11, cap, 1)  # 105 video tokens: not divisible by 4
    with torch.no_grad():
        state = parallel._STATE
        parallel._STATE = None
        ref_v, ref_a = model(video, audio, None)
        parallel._STATE = state
        calls = {"n": 0}
        orig = parallel.ulysses_attention

        def counting(*a, **k):
            calls["n"] += 1
            return orig(*a, **k)

        parallel.ulysses_attention = counting
        got_v, got_a = model(video, audio, None)
    parallel.ulysses_attention = orig
    ev = (got_v.float() - ref_v.float()).abs().max().item()
    ea = (got_a.float() - ref_a.float()).abs().max().item()
    scale = ref_v.float().abs().max().item()
    if parallel.get_state().rank == 0:
        print(f"ulysses calls {calls['n']} | video max err {ev:.4g} (ref max {scale:.3g}) | audio max err {ea:.4g}")
    assert ev < 0.05 * max(scale, 1) and ea < 0.05 * max(ref_a.float().abs().max().item(), 1)


if __name__ == "__main__":
    main()
