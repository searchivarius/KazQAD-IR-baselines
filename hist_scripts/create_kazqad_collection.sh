#!/usr/bin/env bash
set -euo pipefail

converter=kazqad_ir_baselines.data.kazqad_to_flexneuart_collection
kazqad_root="$HOME/src/KazQAD"
args=(--output-dir "$HOME/data/flexneuart_collections/kazqad" "$@")

while (( $# )); do
    case "$1" in
        -h|--help) exec python3 -m "$converter" --help ;;
        --kazqad-root)
            if (( $# < 2 )); then
                exec python3 -m "$converter" "${args[@]}"
            fi
            kazqad_root=$2
            shift
            ;;
        --kazqad-root=*) kazqad_root=${1#*=} ;;
        --) break ;;
    esac
    shift
done

if [[ ! -e "$kazqad_root" && ! -L "$kazqad_root" ]]; then
    mkdir -p -- "$(dirname -- "$kazqad_root")"
    git clone --depth 1 -- https://github.com/IS2AI/KazQAD.git "$kazqad_root"
fi

exec python3 -m "$converter" --kazqad-root "$kazqad_root" "${args[@]}"
