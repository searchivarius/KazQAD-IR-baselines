#!/usr/bin/env bash
set -euo pipefail

COLLECT_ROOT="${COLLECT_ROOT:-$HOME/data/flexneuart_collections}"
DATASET=kazqad
TRAIN_PART=${TRAIN_PART:-train}
N=${N:-2000}

INDEX_FIELD_NAME=title_text_raw
QUERY_FIELD_NAME=text_raw
CONTEXT_SIZE=${CONTEXT_SIZE:-5}
OUTPUT_FIELD_NAME=text_white_space
CACHED_RUN_SUBDIR="${CACHED_RUN_SUBDIR:-derived_data/trec_runs_cached/bm25_mix/$TRAIN_PART/run_${N}.bz2}"
BERT_MODEL_NAME=bert-base-multilingual-cased

exec python3 -m kazqad_ir_baselines.data.create_bitext_from_answ_list \
    --cand_qty "$N" \
    --train_part "$TRAIN_PART" \
    --index_field_name "$INDEX_FIELD_NAME" \
    --query_field_name "$QUERY_FIELD_NAME" \
    --collection_root "$COLLECT_ROOT" \
    --output_field_name "$OUTPUT_FIELD_NAME" \
    --dataset "$DATASET" \
    --cached_run_subdir "$CACHED_RUN_SUBDIR" \
    --context_size "$CONTEXT_SIZE" \
    --bert_model_name "$BERT_MODEL_NAME" \
    "$@"
