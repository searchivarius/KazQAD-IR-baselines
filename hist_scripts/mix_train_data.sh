#!/usr/bin/env bash
set -euo pipefail

COLLECT_ROOT=$(cd "${COLLECT_ROOT:-$HOME/data/flexneuart_collections}" && pwd)
FLEXNEUART_SCRIPTS_DIR="${FLEXNEUART_SCRIPTS_DIR:-$HOME/flexneuart_scripts}"
derived_dir="$COLLECT_ROOT/kazqad/derived_data"
answer_based="$derived_dir/cedr_train_answ_based_qrels_bm25_mix_model1_cand_train_100"
regular="$derived_dir/cedr_train_bm25_mix_model1_cand_train_100"
output="$derived_dir/cedr_train_mixed_bm25_mix_model1_cand_train_100"

if [[ -e "$output" || -L "$output" ]]; then
    printf 'Mixed training data already exists: %s\n' "$output" >&2
    exit 1
fi

work_dir=$(mktemp -d "$derived_dir/.mix-train.XXXXXX")
trap 'rm -rf -- "$work_dir"' EXIT

cd "$FLEXNEUART_SCRIPTS_DIR"
# The mixer takes the validation run from the last input.
python ./export_train/mix_train_data.py \
    --input_dirs "$answer_based" "$regular" \
    --output_dir "$work_dir/mixed"
python -c 'import os, sys; os.rename(sys.argv[1], sys.argv[2])' "$work_dir/mixed" "$output"
printf '%s\n' "$output"
