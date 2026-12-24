#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    printf 'Usage: cache_runs_all_n1000.sh [run_part] (default: all query partitions)\n'
    exit 0
fi
if (( $# > 1 )); then
    printf 'Usage: cache_runs_all_n1000.sh [run_part]\n' >&2
    exit 2
fi

script_dir=$(dirname -- "${BASH_SOURCE[0]}")
N=1000
THREAD_QTY=10

cache_partition() {
    local run_part=$1
    local run_name
    for run_name in bm25_title_text_white_space bm25_mix bm25_mix_model1; do
        "$script_dir/cache_run.sh" "$run_name" "$run_part" "$N" "$THREAD_QTY"
    done
}

if (( $# == 1 )); then
    cache_partition "$1"
    exit 0
fi

input_dir="${COLLECT_ROOT:-$HOME/data/flexneuart_collections}/kazqad/input_data"
found=false
for partition_dir in "$input_dir"/*; do
    if [[ -f "$partition_dir/QuestionFields.jsonl" ]]; then
        found=true
        cache_partition "${partition_dir##*/}"
    fi
done
if [[ "$found" == false ]]; then
    printf 'No query partitions found under %s\n' "$input_dir" >&2
    exit 1
fi
