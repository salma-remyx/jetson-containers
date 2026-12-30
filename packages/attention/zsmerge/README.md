# zsmerge

> [`CONTAINERS`](#user-content-containers) [`IMAGES`](#user-content-images) [`RUN`](#user-content-run) [`BUILD`](#user-content-build)

<details open>
<summary><b><a id="containers">CONTAINERS</a></b></summary>
<br>

| **`zsmerge:0.1.0`** | |
| :-- | :-- |
| &nbsp;&nbsp;&nbsp;Aliases | `zsmerge` |
| &nbsp;&nbsp;&nbsp;Requires | `L4T ['>=35']` |
| &nbsp;&nbsp;&nbsp;Dependencies | [`pytorch`](/packages/ml/pytorch) [`transformers`](/packages/llm/transformers) |
| &nbsp;&nbsp;&nbsp;Dockerfile | [`Dockerfile`](Dockerfile) |

</details>

<details open>
<summary><b><a id="run">RUN CONTAINER</a></b></summary>
<br>

To start the container, you can use [`jetson-containers run`](/docs/run.md) and [`autotag`](/docs/run.md#autotag), or manually put together a [`docker run`](https://docs.docker.com/engine/reference/command/run/docker) command:
```bash
# automatically pull or build a compatible container image
jetson-containers run $(autotag zsmerge)

# or if using 'docker run' (specify image and mounts/ect)
sudo docker run --runtime nvidia -it --rm --network=host zsmerge:36.4.0

```
> <sup>[`jetson-containers run`](/docs/run.md) forwards arguments to [`docker run`](https://docs.docker.com/engine/reference/command/run/) with some defaults added (like `--runtime nvidia`, mounts a `/data` cache, and detects devices)</sup><br>
> <sup>[`autotag`](/docs/run.md#autotag) finds a container image that's compatible with your version of JetPack/L4T - either locally, pulled from a registry, or by building it.</sup>

To mount your own directories into the container, use the [`-v`](https://docs.docker.com/engine/reference/command/run/#volume) or [`--volume`](https://docs.docker.com/engine/reference/command/run/#volume) flags:
```bash
jetson-containers run -v /path/on/host:/path/in/container $(autotag zsmerge)
```
To launch the container running a command, as opposed to an interactive shell:
```bash
jetson-containers run $(autotag zsmerge) my_app --abc xyz
```
You can pass any options to it that you would to [`docker run`](https://docs.docker.com/engine/reference/command/run/), and it'll print out the full command that it constructs before executing it.
</details>
<details open>
<summary><b><a id="build">BUILD CONTAINER</a></b></summary>
<br>

If you use [`autotag`](/docs/run.md#autotag) as shown above, it'll ask to build the container for you if needed.  To manually build it, first do the [system setup](/docs/setup.md), then run:
```bash
jetson-containers build zsmerge
```
The dependencies from above will be built into the container, and it'll be tested during.  Run it with [`--help`](/jetson_containers/build.py) for build options.
</details>

<details open>
<summary><b>ABOUT</b></summary>
<br>

ZSMerge is a zero-shot KV cache compression method for long-context LLMs. Instead of pruning tokens (irreversible loss) or retraining, it keeps a small high-scoring head of cached KV entries and **merges** the lowest-scoring cached entry into a dense region as new tokens arrive, so the cache is compressed without discarding information outright. It needs no training or calibration data - it is a drop-in swap of the attention forward.

The packaged module is `mergekv`, whose `AttentionForward` entry point monkey-patches the SDPA attention forwards of the supported model families (Llama 1/2/3, Mistral, Falcon, Qwen2):

```python
from mergekv import AttentionForward

tokenizer, model = AttentionForward.model_load(
    "Qwen/Qwen2.5-7B-Instruct",
    merge=True,          # False restores the original attention forwards
    cache_budget=0.2,    # fraction of cached entries kept in the head
    cache_dense=0.02,    # fraction kept as the dense/merged region
    cache_tail=0.5,      # fraction kept as the recent tail
)
```

Gated Hugging Face models need a token at runtime - prefer the file-backed form so the value is not visible in `docker inspect`:
```bash
HUGGINGFACE_TOKEN_FILE=~/.hf_token jetson-containers run $(autotag zsmerge)
```

Note that upstream pins `torch`/`torchvision`/`torchaudio` to its own CUDA 12.4 index and pins `transformers` exactly; the build here drops the torch pins and relaxes the rest so the container's own PyTorch and transformers stacks are reused. ZSMerge ships no `setup.py`, so `/opt/zsmerge` is placed on `PYTHONPATH` rather than installed as a wheel.

Upstream: [SusCom-Lab/ZSMerge](https://github.com/SusCom-Lab/ZSMerge) (MIT) — accompanying paper: [ZSMerge: Zero-Shot KV Cache Compression for Memory-Efficient Long-Context LLMs](https://arxiv.org/abs/2503.10714).
</details>
