#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/train_common.bash" xlm_r train_mixed bm25_mix_model1 100 "$@"
