#!/usr/bin/env bash
set -euo pipefail

COLLECT_ROOT=$(cd "${COLLECT_ROOT:-$HOME/data/flexneuart_collections}" && pwd)
FLEXNEUART_SCRIPTS_DIR="${FLEXNEUART_SCRIPTS_DIR:-$HOME/flexneuart_scripts}"
dataset=kazqad

min_tran_prob=0.001
top_word_qty=1000000
context_window=${CONTEXT_SIZE:-5}
field=text_white_space
bitext_subdir="bitext.context_wind_$context_window"
model1_subdir=giza
derived_dir="$COLLECT_ROOT/$dataset/derived_data"

for side in answer question; do
    bitext="$derived_dir/$bitext_subdir/${side}_$field"
    if [[ ! -s "$bitext" ]]; then
        printf 'Missing or empty bitext file: %s\n' "$bitext" >&2
        exit 1
    fi
done
index_header="$COLLECT_ROOT/$dataset/forward_index/$field"
if [[ ! -s "$index_header" ]]; then
    printf 'Missing or empty forward-index header: %s\n' "$index_header" >&2
    exit 1
fi
for output in "$derived_dir/$model1_subdir/$field.orig" "$derived_dir/$model1_subdir/$field"; do
    if [[ -e "$output" || -L "$output" ]]; then
        printf 'Model 1 output already exists: %s\n' "$output" >&2
        exit 1
    fi
done

cd "$FLEXNEUART_SCRIPTS_DIR"
if [[ ! -x mgiza/mgizapp/bin/mgiza ]]; then
    printf 'MGIZA is required. Install the FlexNeuART extra scripts with flag 1.\n' >&2
    exit 1
fi
export COLLECT_ROOT

./giza/create_tran.sh "$dataset" "$field" \
    -bitext_subdir "$bitext_subdir" -model1_subdir "$model1_subdir"
./giza/filter_tran_table_and_voc.sh "$dataset" "$field" "$min_tran_prob" "$top_word_qty" \
    -model1_subdir "$model1_subdir"
