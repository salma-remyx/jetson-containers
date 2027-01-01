#!/usr/bin/env bash
set -ex

# mergekv monkey-patches the *SdpaAttention classes that transformers removed in
# the 4.48 attention refactor, so it needs the 4.47.1 that upstream pins
uv pip install "transformers==4.47.1" python-dotenv

if [ "$FORCE_BUILD" == "on" ]; then
	echo "Forcing build of mergekv ${MERGEKV_VERSION}"
	exit 1
fi

git clone --depth=1 --branch=${MERGEKV_VERSION} https://github.com/SusCom-Lab/ZSMerge /opt/mergekv

cd /opt/mergekv
python3 -c 'from mergekv import AttentionForward; print("mergekv", AttentionForward.__name__)'
