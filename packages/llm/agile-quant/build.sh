#!/usr/bin/env bash
set -ex

echo "Building Agile-Quant ${AGILE_QUANT_VERSION} (repo=${AGILE_QUANT_REPO} branch=${AGILE_QUANT_BRANCH})"

git clone --branch=${AGILE_QUANT_BRANCH} --depth=1 https://github.com/${AGILE_QUANT_REPO} /opt/agile-quant ||
git clone --depth=1 https://github.com/${AGILE_QUANT_REPO} /opt/agile-quant

# Agile-Quant's patched llama implementation was cut from the transformers
# 4.31-4.33 era (before the 4.36 Cache refactor), so pin a contemporary
# release before overwriting the llama model files
uv pip install 'transformers==4.31.0' accelerate datasets sentencepiece protobuf

LLAMA_DIR=$(python3 -c 'import transformers, os; print(os.path.join(os.path.dirname(transformers.__file__), "models", "llama"))')

# back up the stock llama implementation before applying the patch
cp -a ${LLAMA_DIR} ${LLAMA_DIR}.orig

# upstream install step 1: replace the llama model files in the transformers
# package with Agile-Quant's activation-quantized versions
cp -v /opt/agile-quant/transformers/models/llama/*.py ${LLAMA_DIR}/

python3 -c 'import transformers; print("transformers", transformers.__version__)'
