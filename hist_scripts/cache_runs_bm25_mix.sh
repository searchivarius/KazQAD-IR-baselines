#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: cache_runs_bm25_mix.sh [run_part] [candidate_count]

run_part                Query partition (default: train).
candidate_count         Number of reranked candidates to cache (default: 2000).
COLLECT_ROOT            Collections directory (default: $HOME/data/flexneuart_collections).
FLEXNEUART_SCRIPTS_DIR   FlexNeuART scripts directory (default: $HOME/flexneuart_scripts).
USAGE
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi
if (( $# > 2 )); then
    usage >&2
    exit 2
fi

script_dir=$(dirname -- "${BASH_SOURCE[0]}")
exec "$script_dir/cache_run.sh" bm25_mix "${1:-train}" "${2:-2000}"
