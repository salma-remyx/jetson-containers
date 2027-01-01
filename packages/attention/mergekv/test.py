#!/usr/bin/env python3
# Build-time check for the mergekv (ZSMerge) package.
#
# ZSMerge is training-free, so the whole paper claim can be exercised at build
# time on a tiny random-weight model instead of a downloaded checkpoint: with
# merging enabled, the KV cache of a long prompt is held at a fixed token
# budget (top-scored slots + merged residual slots + a rotating tail) instead
# of growing with the prompt, and generation keeps working on top of it.
import torch
from transformers import AutoModelForCausalLM, Qwen2Config
from mergekv import AttentionForward

SEQ_LEN = 2048  # prompt length
BUDGET = 256  # absolute number of KV entries the merged cache is held to
TAIL = 32  # recent tokens kept un-merged (rotating tail)
DENSE = 0.25  # fraction of the budget filled by compensated residual merging

if not torch.cuda.is_available():
    raise RuntimeError(
        'mergekv needs a CUDA device (the merged attention path runs under cuda autocast)'
    )

device = 'cuda'
print(f'Testing mergekv on {torch.cuda.get_device_name(0)}...')

# random weights, 2 layers / GQA - small enough to prefill 2k tokens in the
# build container, and Qwen2 is one of the architectures mergekv patches
config = Qwen2Config(
    vocab_size=512,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=SEQ_LEN * 2,
)
model = (
    AutoModelForCausalLM.from_config(config, attn_implementation='sdpa')
    .to(device)
    .eval()
)

torch.manual_seed(1234)
input_ids = torch.randint(0, config.vocab_size, (1, SEQ_LEN), device=device)

with torch.inference_mode():
    baseline = model(input_ids, use_cache=True)

baseline_len = baseline.past_key_values.get_seq_length()
assert (
    baseline_len == SEQ_LEN
), f'expected an uncompressed cache of {SEQ_LEN} entries, got {baseline_len}'

AttentionForward.change_mode(
    merge=True, cache_budget=BUDGET, cache_dense=DENSE, cache_tail=TAIL
)

with torch.inference_mode():
    merged = model(input_ids, use_cache=True)

merged_len = merged.past_key_values.get_seq_length()
assert merged.logits.shape == (1, SEQ_LEN, config.vocab_size), merged.logits.shape
assert torch.isfinite(merged.logits).all(), 'merged prefill produced non-finite logits'

# the cache is capped at the budget rather than tracking the prompt length
assert (
    merged_len <= BUDGET
), f'merged cache grew to {merged_len} entries, over the {BUDGET} budget'
assert (
    merged_len < baseline_len
), f'merged cache ({merged_len}) did not compress below {baseline_len}'
print(
    f'KV cache {baseline_len} -> {merged_len} entries ({baseline_len / merged_len:.1f}x compression)'
)

# decode steps merge what they evict into the residual slots instead of growing
next_tokens = merged.logits[:, -1:, :].argmax(dim=-1)
with torch.inference_mode():
    step = model(next_tokens, past_key_values=merged.past_key_values, use_cache=True)

assert torch.isfinite(
    step.logits
).all(), 'decode on the merged cache produced non-finite logits'
assert (
    step.past_key_values.get_seq_length() <= BUDGET
), 'decode grew the cache past the budget'

# the patch is a toggle - restoring the original forwards brings the cache back
AttentionForward.change_mode(merge=False)

with torch.inference_mode():
    restored = model(input_ids[:, :64], use_cache=True)

assert (
    restored.past_key_values.get_seq_length() == 64
), 'cache did not grow normally after change_mode(merge=False)'

print('mergekv OK\n')
