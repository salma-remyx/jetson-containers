#!/usr/bin/env bash

set -e

test -f /opt/agile-quant/gptq_fq_quant_llama.py

python3 -c 'import transformers; print("transformers", transformers.__version__)'

# Agile-Quant's quantization ops and the patched transformers llama implementation
python3 -c 'from ptq.layers import QLinear, QAct, QIntSoftmax, QIntLayerNorm'
python3 -c 'import transformers.models.llama.modeling_llama'

agile_quantize --help
