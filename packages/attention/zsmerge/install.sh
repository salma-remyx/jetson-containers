#!/usr/bin/env bash
set -ex

if [ "$FORCE_BUILD" == "on" ]; then
    echo "Forcing build of ZSMerge ${ZSMERGE_VERSION}"
    exit 1
fi

# ZSMerge is not published to PyPI - its `mergekv` module only ships in the repo,
# so this is expected to fail over to build.sh unless a wheel is ever published.
uv pip install mergekv==${ZSMERGE_VERSION}
