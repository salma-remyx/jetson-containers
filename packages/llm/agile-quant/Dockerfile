#---
# name: agile-quant
# group: llm
# config: config.py
# depends: [transformers]
# buildkit_device: nvidia.com/gpu=all
# requires: '>=34.1.0'
# test: test.sh
# docs: docs.md
# notes: https://github.com/shawnricecake/agile-quant
#---
ARG BASE_IMAGE
FROM ${BASE_IMAGE}

ARG AGILE_QUANT_REPO \
    AGILE_QUANT_BRANCH \
    AGILE_QUANT_VERSION \
    FORCE_BUILD="off"

ADD https://api.github.com/repos/${AGILE_QUANT_REPO}/git/refs/heads/master /tmp/agile_quant_version.json

COPY build.sh install.sh /tmp/agile-quant/

RUN /tmp/agile-quant/install.sh || /tmp/agile-quant/build.sh

# the patched transformers llama module imports Agile-Quant's own ptq/quant packages,
# so keep the source tree on the import path of the interactive container
ENV PYTHONPATH=/opt/agile-quant

COPY quantize.py /usr/local/bin/agile_quantize
