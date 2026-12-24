#!/usr/bin/env bash
set -euo pipefail

backbone=xlm_r
run_name=bm25_mix_model1
cand_train_qty=100
source_export="cedr_train_mixed_${run_name}_cand_train_${cand_train_qty}_init_from_mmarco"
checkpoint="derived_data/ir_models/vanilla_bert/$backbone/$source_export/0/model.best"

source "$(dirname -- "${BASH_SOURCE[0]}")/train_common.bash" \
    "$backbone" train_mixed "$run_name" "$cand_train_qty" \
    --init-model "$checkpoint" --experiment-tag init_from_mmarco_iter2 "$@"
