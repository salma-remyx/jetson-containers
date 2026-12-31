
* Agile-Quant from https://github.com/shawnricecake/agile-quant (installed under `/opt/agile-quant`)
* Performs activation-guided W4 mixed-precision quantization of Llama-family models ([paper](https://arxiv.org/abs/2312.05693), AAAI 2024) - it sits alongside [`awq`](/packages/llm/awq) and [`gptqmodel`](/packages/llm/gptqmodel) and outputs its own quantized checkpoint format rather than AutoAWQ/GPTQ models
* The container applies the upstream install procedure: it pins `transformers==4.31.0` and replaces the llama model files in the transformers package with Agile-Quant's activation-quantized versions (the stock files are backed up under `models/llama.orig` in the transformers install)
* `/opt/agile-quant` is added to `PYTHONPATH` because the patched llama implementation imports Agile-Quant's own `ptq`/`quant` packages

### Quantization

Follow the instructions from https://github.com/shawnricecake/agile-quant#usage to quantize your model of choice.  Or use [`agile-quant/quantize.py`](/packages/llm/agile-quant/quantize.py) (installed as `/usr/local/bin/agile_quantize`), which runs the weight quantization (GPTQ) followed by Agile-Quant's activation quantization, and then evaluates the quantized model (skip with `--skip_eval`):

```bash
./run.sh --env HUGGINGFACE_TOKEN=<YOUR-ACCESS-TOKEN> $(./autotag agile-quant) /bin/bash -c \
  'agile_quantize --model=$(huggingface-downloader meta-llama/Llama-2-7b-hf) \
      --output=/data/models/agile_quant/Llama-2-7b'
```

This saves the quantized checkpoint under `$OUTPUT/checkpoints-quantized/` and the activation quantization info under `$OUTPUT/checkpoints-quantization-info/`.

### Inference / Generation

Load the quantized checkpoint from the steps above for interactive generation (the test step of the upstream `run-gptq-llama.sh`):

```bash
./run.sh --env HUGGINGFACE_TOKEN=<YOUR-ACCESS-TOKEN> $(./autotag agile-quant) /bin/bash -c \
  'MODEL=$(huggingface-downloader meta-llama/Llama-2-7b-hf) && \
   CKPT=$(echo $MODEL | tr "/" "-")-fq-quantized.ckpt && \
   python3 -u /opt/agile-quant/gptq_fq_quant_llama.py \
      --model=$MODEL \
      --dataset wikitext2 --wbits 4 --groupsize 128 --test-generation \
      --load=/data/models/agile_quant/Llama-2-7b/checkpoints-quantized/$CKPT \
      --load-quant-info=/data/models/agile_quant/Llama-2-7b/checkpoints-quantization-info \
      --max-response-length 20 --chat "How about the Northeastern University?"'
```

The checkpoint name is derived from the model path with `/` replaced by `-` (as printed by the quantization step).

### Evaluation

The upstream repo also provides GSM8K and MMLU evaluation scripts (`gptq_evaluate_gsm8k.py`, `gptq_evaluate_mmlu.py`) under `/opt/agile-quant`.
