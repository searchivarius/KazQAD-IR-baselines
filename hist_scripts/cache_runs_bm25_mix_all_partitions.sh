#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: cache_runs_bm25_mix_all_partitions.sh [candidate_count]

Cache a BM25-mix run for every query partition in kazqad/input_data.
The candidate count defaults to 2000. Set COLLECT_ROOT or
FLEXNEUART_SCRIPTS_DIR to override the single-partition script's defaults.
USAGE
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi
if (( $# > 1 )); then
    usage >&2
    exit 2
fi

script_dir=$(dirname -- "${BASH_SOURCE[0]}")
input_dir="${COLLECT_ROOT:-$HOME/data/flexneuart_collections}/kazqad/input_data"
candidate_count=${1:-2000}
found=false

for partition_dir in "$input_dir"/*; do
    if [[ -f "$partition_dir/QuestionFields.jsonl" ]]; then
        found=true
        "$script_dir/cache_runs_bm25_mix.sh" "${partition_dir##*/}" "$candidate_count"
    fi
done

if [[ "$found" == false ]]; then
    printf 'No query partitions found under %s\n' "$input_dir" >&2
    exit 1
fi
