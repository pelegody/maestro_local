"""Single-GPU vs sequence-parallel equivalence test for the H3 DiT (random weights).

torchrun --nproc_per_node=4 scripts/test_h3_sp.py --sp 4
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app"))
from shared import parallel  # noqa: E402
from models.minimax_h3.packing import build_packed_sequence, build_row_timesteps  # noqa: E402
from models.minimax_h3.transformer import MiniMaxH3Transformer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sp", type=int, default=2)
args = ap.parse_args()

dev = int(os.environ.get("LOCAL_RANK", 0))
torch.cuda.set_device(dev)
parallel.init_parallel(args.sp, 1)
d = torch.device("cuda", dev)

torch.manual_seed(0)
model = MiniMaxH3Transformer(
    hidden_size=64, num_layers=3, token_refiner_layers=1, num_attention_heads=4,
    attention_head_dim=16, ffn_dim=128, text_dim=32, curve_grid=None, curve_dim=8,
    timestep_input_dim=16, time_embed_hidden_size=64, rope_freq_dim=2, dtype=torch.float32,
).to(d).eval()
layout = build_packed_sequence(torch.ones(3, dtype=torch.long), 2, 5, 6, 3, (1, 2, 2))
times, indices = build_row_timesteps(layout, .2, .3, .999, 1.)
nv = layout.video_indices.numel()
na = layout.audio_indices.numel()
g = torch.Generator().manual_seed(1)
kw = dict(
    hidden_states=torch.randn(1, nv, 96, generator=g), audio_hidden_states=torch.randn(1, na, 32, generator=g),
    encoder_hidden_states=torch.randn(1, 3, 32, generator=g), timestep=times, timestep_indices=indices,
    token_tags=layout.token_tags, position_ids=layout.position_ids, video_indices=layout.video_indices,
    audio_indices=layout.audio_indices, text_indices=layout.text_indices, return_dict=False,
)
kw = {k: v.to(d) if torch.is_tensor(v) else v for k, v in kw.items()}
total = layout.position_ids.shape[0]

with torch.inference_mode():
    out = model(**kw)
with torch.inference_mode():
    # Reference without SP: temporarily disable the SP state.
    parallel._STATE, saved = None, parallel._STATE
    base = model(**kw)
    parallel._STATE = saved
err = max((a - b).abs().max().item() for a, b in zip(base, out))
if dev == 0:
    print(f"total rows {total}, sp {args.sp}, max err {err:.3e}")
assert err < 1e-4
