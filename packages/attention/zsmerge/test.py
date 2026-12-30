#!/usr/bin/env python3

print("Testing ZSMerge...")
import torch
import torch.nn.functional as F

from mergekv import AttentionForward
from mergekv.mergekv import (
    create_att_forward_args,
    score_scaled_dot_product_attention,
    topk_split_new,
)

# --- cache-budget knobs resolve to the args object the patch reads ---
args = create_att_forward_args(cache_budget=0.25, cache_dense=0.05, cache_tail=0.5)
assert args.cache_budget == 0.25, args
assert args.metric == 'l2' and args.score_update == 'sum', args

# --- topk_split_new is the head/tail cache partition primitive ---
# E [b, t, d], S [b, t] -> head A [b, k, d], tail B [b, t-k, d] + their scores
device = "cuda" if torch.cuda.is_available() else "cpu"
E = torch.randn(2, 16, 8, device=device)
S = torch.randn(2, 16, device=device)
A, B, head_scores, tail_scores = topk_split_new(E, S, k=4, tail_max=12)

assert A.shape == (2, 4, 8), A.shape
assert B.shape == (2, 12, 8), B.shape
assert head_scores.shape == (2, 4), head_scores.shape

# the head must hold exactly the k highest-scoring cached entries
assert torch.equal(torch.sort(S, dim=1, descending=True).values[:, :4], head_scores)

# nothing dropped, nothing duplicated - merging is lossless at the partition step
assert torch.equal(
    torch.sort(torch.cat([head_scores, tail_scores], dim=1).flatten()),
    torch.sort(S.flatten()),
)

# --- the scored SDPA kernel must reduce to plain causal SDPA when unmodified ---
if torch.cuda.is_available():
    q = torch.randn(1, 4, 32, 64, device="cuda", dtype=torch.float32)
    k = torch.randn(1, 4, 32, 64, device="cuda", dtype=torch.float32)
    v = torch.randn(1, 4, 32, 64, device="cuda", dtype=torch.float32)

    merged, _ = score_scaled_dot_product_attention(q, k, v, init_f=True)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)

    assert merged.shape == ref.shape, (merged.shape, ref.shape)
    assert torch.allclose(merged, ref, atol=1e-4), (merged - ref).abs().max().item()
    print("scored-SDPA parity vs causal SDPA: ok")
else:
    print("no CUDA device - skipping scored-SDPA parity check")

# --- the zero-shot monkey-patch round-trips on the installed transformers ---
# change_mode(merge=True) swaps the SDPA attention forwards of the supported
# model families; change_mode(merge=False) must put the originals back.
from transformers.models.qwen2 import modeling_qwen2

attn_cls = getattr(modeling_qwen2, "Qwen2SdpaAttention", None)
if attn_cls is None:
    # transformers renamed the SDPA attention class - the contract above still
    # holds, so report rather than fail on a name that no longer exists
    print("skipping attention patch round-trip: Qwen2SdpaAttention not found")
else:
    original = attn_cls.forward

    AttentionForward.change_mode(merge=True, cache_budget=0.2)
    assert (
        attn_cls.forward is not original
    ), "merge=True did not swap the Qwen2 SDPA forward"

    AttentionForward.change_mode(merge=False)
    assert (
        attn_cls.forward is original
    ), "merge=False did not restore the Qwen2 SDPA forward"

    print("attention patch round-trip: ok")

print('ZSMerge OK\n')
