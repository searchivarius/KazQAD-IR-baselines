#!/usr/bin/env bash
# Restore published retrieval resources and build only the needed forward indexes.
set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    cat <<'USAGE'
Usage: prepare_flexneuart_collection.sh [train|dev|test ...]

Defaults to dev and test. Set COLLECT_ROOT and FLEXNEUART_SCRIPTS_DIR
to change the collection parent and installed scripts directory. Set
FLEXNEUART_REGISTRY_DIR to use an existing registry checkout.
USAGE
    exit 0
fi

root="${COLLECT_ROOT:-$HOME/data/flexneuart_collections}"
flex_scripts="${FLEXNEUART_SCRIPTS_DIR:-$HOME/flexneuart_scripts}"
registry="${FLEXNEUART_REGISTRY_DIR:-}"
if [[ ! -x "$flex_scripts/index/create_fwd_index.sh" ]]; then
    echo "Install FlexNeuART's additional scripts into $flex_scripts first." >&2
    exit 1
fi
mkdir -p "$root"
root=$(cd "$root" && pwd)
flex_scripts=$(cd "$flex_scripts" && pwd)
collection="$root/kazqad"
if (( $# == 0 )); then
    set -- dev test
fi

resources=()
# Skip complete existing resources. The downloader handles any conflicting
# or incomplete paths without overwriting them.
add_resource() {
    local id=$1
    shift
    local file
    for file in "$@"; do
        if [[ ! -e "$collection/$file" ]]; then
            resources+=(--resource "$id")
            return
        fi
    done
}

add_resource documents/passages/pass input_data/pass/AnswerFields.jsonl.gz
for split in "$@"; do
    case "$split" in train|dev|test) ;; *) echo "Unknown split: $split" >&2; exit 2 ;; esac
    add_resource "queries/questions/$split" "input_data/$split/QuestionFields.jsonl"
    add_resource "qrels/judgments/$split" "input_data/$split/qrels.txt"
done
add_resource lucene_index/lucene_index_title_text_white_space/default \
    lucene_index_title_text_white_space/segments_1
add_resource model1/giza_text_white_space/default \
    derived_data/giza/text_white_space/output.t1.5.bin \
    derived_data/giza/text_white_space/source.vcb \
    derived_data/giza/text_white_space/target.vcb
add_resource feature_model/exper_desc_models_bm25_mix_model/default exper_desc/models/bm25_mix.model
add_resource feature_model/exper_desc_models_bm25_mix_model1_model/default exper_desc/models/bm25_mix_model1.model
add_resource experiment_config/exper_desc/default \
    exper_desc/bm25_title_text_white_space_conf.json \
    exper_desc/extractors/bm25_mix.json \
    exper_desc/extractors/bm25_mix_model1.json

if (( ${#resources[@]} )); then
    if [[ -z "$registry" ]]; then
        temporary=$(mktemp -d)
        trap 'rm -rf "$temporary"' EXIT
        registry="$temporary/registry"
        git clone --depth 1 https://github.com/searchivarius-tech/FlexNeuART-registry.git "$registry"
    else
        registry=$(cd "$registry" && pwd)
    fi
    (cd "$flex_scripts" && python -m resources.collection download \
        --registry "$registry" --collection kazqad --root "$root" "${resources[@]}")
fi

export COLLECT_ROOT="$root"
cd "$flex_scripts"
for field in title_text_raw:textRaw title_white_space:parsedBOW title_bert:parsedBOW text_bert:parsedBOW text_white_space:parsedBOW; do
    name=${field%%:*}
    if [[ ! -e "$collection/forward_index/$name" || ! -e "$collection/forward_index/$name.mapdb_dataDict" ]]; then
        ./index/create_fwd_index.sh kazqad "$field" -clean
    fi
done
echo "Collection ready: $collection"
