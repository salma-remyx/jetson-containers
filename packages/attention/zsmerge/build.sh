#!/usr/bin/env bash
set -ex

echo "Building ZSMerge ${ZSMERGE_VERSION}"

git clone --depth=1 --branch=v${ZSMERGE_VERSION} https://github.com/SusCom-Lab/ZSMerge /opt/zsmerge ||
git clone --depth=1 https://github.com/SusCom-Lab/ZSMerge /opt/zsmerge

cd /opt/zsmerge

# Upstream pins the torch stack to its own CUDA 12.4 index and pins transformers
# exactly. Drop the torch pins so the container's own pytorch is kept, and relax
# the remaining pins so the container's transformers is reused rather than
# downgraded out from under the rest of the image.
sed -i -E '/^(torch|torchvision|torchaudio)([=<> ]|$)/d' requirements.txt
sed -i -E '/download\.pytorch\.org/d; s/==/>=/g' requirements.txt

uv pip install -r requirements.txt

# ZSMerge ships no setup.py/pyproject, so there is no wheel to build - the
# Dockerfile puts /opt/zsmerge on PYTHONPATH to make `import mergekv` resolve.
ls -d /opt/zsmerge/mergekv
