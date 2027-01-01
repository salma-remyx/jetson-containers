#!/usr/bin/env bash
set -ex

echo "Building mergekv ${MERGEKV_VERSION}"

uv pip install "transformers==4.47.1" python-dotenv

rm -rf /opt/mergekv
git clone https://github.com/SusCom-Lab/ZSMerge /opt/mergekv

cd /opt/mergekv
git checkout ${MERGEKV_VERSION} || echo "WARNING: failed to checkout ${MERGEKV_VERSION}, building from the default branch"

python3 -c 'from mergekv import AttentionForward; print("mergekv", AttentionForward.__name__)'
