Zero-shot (training-free) KV cache compression for long-context transformers, from [ZSMerge](https://arxiv.org/abs/2503.10714) ([SusCom-Lab/ZSMerge](https://github.com/SusCom-Lab/ZSMerge)).

Rather than growing with the prompt, the cache is held at a fixed token budget built from three parts: the top-scored entries, a block of merged residual slots that absorbs whatever gets evicted, and a rotating tail of recent tokens. On Orin's unified LPDDR there is no separate host RAM to spill to, so the cache is what actually bounds context length - compressing it buys context instead of trading it for bandwidth.

`mergekv` patches the SDPA attention forwards of Llama, Mistral, Falcon and Qwen2, so it needs the `transformers<4.48` that upstream pins. `install.sh` downgrades to 4.47.1, the same way the videollama container installs its own transformers pin.

```python
from mergekv import AttentionForward

# 20% of the prompt, a quarter of that budget merged back in as residuals, 32-token tail
AttentionForward.change_mode(merge=True, cache_budget=0.2, cache_dense=0.25, cache_tail=32)

outputs = model(input_ids, use_cache=True)  # the cache stays at the budget while decoding

AttentionForward.change_mode(merge=False)   # restore the original forwards
```

`cache_budget` is a fraction of the prompt below 1, and an absolute entry count at 1 or above.
