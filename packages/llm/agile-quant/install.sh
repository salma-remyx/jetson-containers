#!/usr/bin/env bash
set -ex

if [ "$FORCE_BUILD" == "on" ]; then
    echo "Forcing source build of Agile-Quant ${AGILE_QUANT_VERSION}"
    exit 1
fi

# Agile-Quant publishes no wheels or prebuilt artifacts - the upstream repo is a
# source tree that quantizes Llama models through a patched transformers install,
# so always fall through to the source build
exit 1
