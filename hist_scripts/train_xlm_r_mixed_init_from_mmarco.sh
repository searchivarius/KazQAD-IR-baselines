#!/usr/bin/env bash
set -euo pipefail

checkpoint="$HOME/data/model_arch/msmarco_doc_v1/vanilla_bert/xlm_r/training/original/text_raw/0/model.best"

source "$(dirname -- "${BASH_SOURCE[0]}")/train_common.bash" \
    xlm_r train_mixed bm25_mix_model1 100 \
    --init-model "$checkpoint" --experiment-tag init_from_mmarco "$@"
