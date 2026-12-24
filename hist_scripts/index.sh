#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: COLLECT_ROOT=/path/to/collections FLEXNEUART_SCRIPTS_DIR=/path/to/FlexNeuART/scripts \
    index.sh [collection]

COLLECT_ROOT            Directory containing the collection.
FLEXNEUART_SCRIPTS_DIR  FlexNeuART scripts directory (contains index/).
collection              Collection name (default: kazqad).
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

: "${COLLECT_ROOT:?Set COLLECT_ROOT to the directory containing your collections}"
: "${FLEXNEUART_SCRIPTS_DIR:?Set FLEXNEUART_SCRIPTS_DIR to the FlexNeuART scripts directory}"

collection=${1:-kazqad}
index_scripts="$FLEXNEUART_SCRIPTS_DIR/index"

cd $FLEXNEUART_SCRIPTS_DIR

if [[ ! -d "$COLLECT_ROOT/$collection" ]]; then
    printf 'Collection directory not found: %s\n' "$COLLECT_ROOT/$collection" >&2
    exit 1
fi
for script in create_fwd_index.sh create_lucene_index.sh; do
    if [[ ! -x "$index_scripts/$script" ]]; then
        printf 'FlexNeuART indexing script not found or not executable: %s\n' "$index_scripts/$script" >&2
        exit 1
    fi
done

export COLLECT_ROOT

# Don't create a raw text index for something without title.
#"$index_scripts/create_fwd_index.sh" "$collection" text_raw:textRaw -clean
"$index_scripts/create_fwd_index.sh" "$collection" title_text_raw:textRaw -clean

"$index_scripts/create_lucene_index.sh" "$collection" -index_field title_text_white_space -index_subdir lucene_index_title_text_white_space

"$index_scripts/create_fwd_index.sh" "$collection" title_white_space:parsedBOW -clean
"$index_scripts/create_fwd_index.sh" "$collection" title_bert:parsedBOW -clean
"$index_scripts/create_fwd_index.sh" "$collection" text_bert:parsedBOW -clean
"$index_scripts/create_fwd_index.sh" "$collection" text_white_space:parsedBOW -clean
