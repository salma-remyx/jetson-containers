#---
# name: zsmerge
# group: attention
# config: config.py
# depends: [pytorch, transformers]
# buildkit_device: nvidia.com/gpu=all
# requires: '>=35'
# test: test.py
# notes: https://github.com/SusCom-Lab/ZSMerge
#---
ARG BASE_IMAGE
FROM ${BASE_IMAGE}

ARG ZSMERGE_VERSION \
    FORCE_BUILD=off

COPY build.sh install.sh /tmp/zsmerge/

RUN /tmp/zsmerge/install.sh || /tmp/zsmerge/build.sh

ENV PYTHONPATH="/opt/zsmerge:${PYTHONPATH}"

WORKDIR /opt/zsmerge
CMD ["/bin/bash"]
