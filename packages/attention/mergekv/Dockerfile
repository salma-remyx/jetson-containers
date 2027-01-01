#---
# name: mergekv
# group: attention
# config: config.py
# depends: [pytorch, transformers]
# buildkit_device: nvidia.com/gpu=all
# requires: '>=35'
# test: test.py
# docs: docs.md
# notes: 'ZSMerge: zero-shot KV cache compression for memory-efficient long-context LLMs – https://github.com/SusCom-Lab/ZSMerge'
#---
ARG BASE_IMAGE
FROM ${BASE_IMAGE}

ARG MERGEKV_VERSION \
    FORCE_BUILD=off

COPY build.sh install.sh /tmp/mergekv/

RUN /tmp/mergekv/install.sh || /tmp/mergekv/build.sh

# upstream ships mergekv as a source tree rather than a wheel, so keep the clone
# on the path the same way the spark-tts / chatterbox-tts containers do
ENV PYTHONPATH="/opt/mergekv:${PYTHONPATH}"
