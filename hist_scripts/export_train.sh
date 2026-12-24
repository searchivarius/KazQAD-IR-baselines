#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
    '') qrels_prefix=train ;;
    --answer-based-qrels) qrels_prefix=train_answ_based_qrels ;;
    *)
        printf 'Usage: export_train.sh [--answer-based-qrels]\n' >&2
        exit 2
        ;;
esac
if (( $# > 1 )); then
    printf 'Usage: export_train.sh [--answer-based-qrels]\n' >&2
    exit 2
fi

COLLECT_ROOT=$(cd "${COLLECT_ROOT:-$HOME/data/flexneuart_collections}" && pwd)
FLEXNEUART_SCRIPTS_DIR="${FLEXNEUART_SCRIPTS_DIR:-$HOME/flexneuart_scripts}"
dataset=kazqad
index_field=title_text_raw
query_field=text_raw
train_part=train
test_part=dev
cand_train_qty=100
cand_test_qty=50
sample_med_neg_qty=20
thread_qty=10
seed=0
collection_dir="$COLLECT_ROOT/$dataset"
input_dir="$collection_dir/input_data"
derived_dir="$collection_dir/derived_data"
run_names=(bm25_mix_model1)

require_file() {
    if [[ ! -f "$1" ]]; then
        printf 'Required export input is missing: %s\n' "$1" >&2
        exit 1
    fi
}

require_file "$input_dir/$train_part/QuestionFields.jsonl"
require_file "$input_dir/$test_part/QuestionFields.jsonl"
require_file "$input_dir/$test_part/qrels.txt"
require_file "$collection_dir/forward_index/$index_field"
if [[ "$qrels_prefix" == train ]]; then
    require_file "$input_dir/$train_part/qrels.txt"
fi
for run_name in "${run_names[@]}"; do
    train_subdir="${qrels_prefix}_$run_name"
    out_subdir="cedr_${train_subdir}_cand_train_${cand_train_qty}"
    if [[ "$qrels_prefix" != train ]]; then
        require_file "$input_dir/$train_subdir/qrels.txt"
    fi
    for part in "$train_part" "$test_part"; do
        require_file "$derived_dir/trec_runs_cached/$run_name/$part/run_1000.bz2"
    done
    if [[ -e "$derived_dir/$out_subdir" || -L "$derived_dir/$out_subdir" ]]; then
        printf 'CEDR export already exists: %s\n' "$derived_dir/$out_subdir" >&2
        exit 1
    fi
done

work_dir=$(mktemp -d "$derived_dir/.cedr-export.XXXXXX")
trap 'rm -rf -- "$work_dir"' EXIT
work_collection="$work_dir/$dataset"
mkdir -p "$work_collection/input_data"
ln -s "$collection_dir/forward_index" "$work_collection/forward_index"
ln -s "$input_dir/$test_part" "$work_collection/input_data/$test_part"

cd "$FLEXNEUART_SCRIPTS_DIR"
for run_name in "${run_names[@]}"; do
    train_subdir="${qrels_prefix}_$run_name"
    qrels_part="$train_part"
    if [[ "$qrels_prefix" != train ]]; then
        qrels_part="$train_subdir"
    fi
    out_subdir="cedr_${train_subdir}_cand_train_${cand_train_qty}"
    mkdir "$work_collection/input_data/$train_subdir"
    ln -s "$input_dir/$train_part/QuestionFields.jsonl" "$work_collection/input_data/$train_subdir/QuestionFields.jsonl"
    ln -s "$input_dir/$qrels_part/qrels.txt" "$work_collection/input_data/$train_subdir/qrels.txt"

    cache_subdir="derived_data/trec_runs_cached/$run_name/${train_part}_$test_part"
    mkdir -p "$work_collection/$cache_subdir"
    bzip2 -dc "$derived_dir/trec_runs_cached/$run_name/$train_part/run_1000.bz2" \
        "$derived_dir/trec_runs_cached/$run_name/$test_part/run_1000.bz2" \
        | bzip2 -c > "$work_collection/$cache_subdir/run_1000.bz2"

    COLLECT_ROOT="$work_dir" ./export_train/export_cedr.sh "$dataset" "$index_field" "$train_subdir" "$test_part" \
        -thread_qty "$thread_qty" \
        -keep_case \
        -cand_prov trec_runs \
        -cand_prov_uri "$cache_subdir/run_1000.bz2" \
        -out_subdir "$out_subdir" \
        -query_export_field "$query_field" \
        -sample_med_neg_qty "$sample_med_neg_qty" \
        -cand_train_qty "$cand_train_qty" \
        -cand_test_qty "$cand_test_qty" \
        -seed "$seed"
done

for run_name in "${run_names[@]}"; do
    out_subdir="cedr_${qrels_prefix}_${run_name}_cand_train_${cand_train_qty}"
    python3 -c 'import os, sys; os.rename(sys.argv[1], sys.argv[2])' \
        "$work_collection/derived_data/$out_subdir" "$derived_dir/$out_subdir"
    printf '%s\n' "$derived_dir/$out_subdir"
done
