#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/train_common.bash" mbert train_answ_based_qrels bm25_mix_model1 100 "$@"
