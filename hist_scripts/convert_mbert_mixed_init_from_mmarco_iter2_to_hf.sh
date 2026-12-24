#!/usr/bin/env bash
set -euo pipefail

# Export the archived 2023 answer-based checkpoint used for the mBERT release.
model_dir="$HOME/data/model_arch/kazqad2023/ir_models/vanilla_bert/from_mmarco_full_iter2/0/cedr_train_answ_based_qrels_2023-08-21_cand_train_100_2023-08-26"
legacy="$model_dir/0/model.best"
hf="$model_dir/0-hf"

exec python -m flexneucore.verify "$legacy" --convert-to "$hf" "$@"
