#!/usr/bin/env bash
set -euo pipefail

# Apple's newer SDK can be incompatible with the installed linker when the
# FlexNeuART installer builds trec_eval on Apple Silicon.
if [[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 && -z "${SDKROOT:-}" ]]; then
    sdk=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk
    if [[ -d "$sdk" ]]; then
        export SDKROOT="$sdk"
    fi
fi

exec flexneuart_install_extra.sh "$@"
