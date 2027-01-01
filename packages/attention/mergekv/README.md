# mergekv

> [`CONTAINERS`](#user-content-containers) [`IMAGES`](#user-content-images) [`RUN`](#user-content-run) [`BUILD`](#user-content-build)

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

<details open>
<summary><b><a id="containers">CONTAINERS</a></b></summary>
<br>

| **`mergekv:main`** | |
| :-- | :-- |
| &nbsp;&nbsp;&nbsp;Aliases | `mergekv` |
| &nbsp;&nbsp;&nbsp;Requires | `L4T ['>=35']` |
| &nbsp;&nbsp;&nbsp;Dependencies | [`build-essential`](/packages/build/build-essential) [`pip_cache:cu126`](/packages/cuda/cuda) [`cuda:12.6`](/packages/cuda/cuda) [`cudastack:standard`](/packages/cuda/cuda) [`python`](/packages/build/python) [`numpy`](/packages/numeric/numpy) [`cmake:pip`](/packages/build/cmake/cmake_pip) [`onnx`](/packages/ml/onnx) [`pytorch:2.8`](/packages/pytorch) [`torchvision`](/packages/pytorch/torchvision) [`huggingface_hub`](/packages/llm/huggingface_hub) [`rust`](/packages/build/rust) [`transformers`](/packages/llm/transformers) |
| &nbsp;&nbsp;&nbsp;Dockerfile | [`Dockerfile`](Dockerfile) |

</details>

<details open>
<summary><b><a id="run">RUN CONTAINER</a></b></summary>
<br>

To start the container, you can use [`jetson-containers run`](/docs/run.md) and [`autotag`](/docs/run.md#autotag), or manually put together a [`docker run`](https://docs.docker.com/engine/reference/commandline/run/) command:
```bash
# automatically pull or build a compatible container image
jetson-containers run $(autotag mergekv)

# or if using 'docker run' (specify image and mounts/ect)
sudo docker run --runtime nvidia -it --rm --network=host mergekv:36.4.0

```
> <sup>[`jetson-containers run`](/docs/run.md) forwards arguments to [`docker run`](https://docs.docker.com/engine/reference/commandline/run/) with some defaults added (like `--runtime nvidia`, mounts a `/data` cache, and detects devices)</sup><br>
> <sup>[`autotag`](/docs/run.md#autotag) finds a container image that's compatible with your version of JetPack/L4T - either locally, pulled from a registry, or by building it.</sup>

To mount your own directories into the container, use the [`-v`](https://docs.docker.com/engine/reference/commandline/run/#volume) or [`--volume`](https://docs.docker.com/engine/reference/commandline/run/#volume) flags:
```bash
jetson-containers run -v /path/on/host:/path/in/container $(autotag mergekv)
```
To launch the container running a command, as opposed to an interactive shell:
```bash
jetson-containers run $(autotag mergekv) my_app --abc xyz
```
You can pass any options to it that you would to [`docker run`](https://docs.docker.com/engine/reference/commandline/run/), and it'll print out the full command that it constructs before executing it.
</details>
<details open>
<summary><b><a id="build">BUILD CONTAINER</a></b></summary>
<br>

If you use [`autotag`](/docs/run.md) as shown above, it'll ask you to build the container for you if needed.  To manually build it, first do the [system setup](/docs/setup.md), then run:
```bash
jetson-containers build mergekv
```
The dependencies from above will be built into the container, and it'll be tested during.  Run it with [`--help`](/jetson_containers/build.py) for build options.
</details>
