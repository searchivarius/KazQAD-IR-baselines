#!/usr/bin/env bash
set -euo pipefail

checkpoint="$HOME/data/model_arch/kazqad2023/ir_models/vanilla_bert/from_mmarco_full_iter2/0/cedr_train_answ_based_qrels_2023-08-21_cand_train_100_2023-08-26/0/model.best"

source "$(dirname -- "${BASH_SOURCE[0]}")/train_common.bash" \
    mbert train_mixed bm25_mix_model1 100 \
    --init-model "$checkpoint" --experiment-tag init_from_mmarco_iter2 "$@"
