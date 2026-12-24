#!/usr/bin/env bash
set -euo pipefail

run="cedr_train_mixed_bm25_mix_model1_cand_train_100"
#legacy="$HOME/data/flexneuart_collections/kazqad/derived_data/ir_models/vanilla_bert/xlm_r/$run/0/model.best"
legacy="$HOME/data/model_arch/kazqad/vanilla_bert/xlm_r/$run/0/model.best"
hf="$HOME/data/model_arch/kazqad/vanilla_bert/xlm_r/$run/0-hf"

exec python -m flexneucore.verify "$legacy" --convert-to "$hf" "$@"
