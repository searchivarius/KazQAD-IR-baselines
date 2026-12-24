#!/usr/bin/env bash
set -euo pipefail

COLLECT_ROOT=$(cd "${COLLECT_ROOT:-$HOME/data/flexneuart_collections}" && pwd)
FLEXNEUART_SCRIPTS_DIR="${FLEXNEUART_SCRIPTS_DIR:-$HOME/flexneuart_scripts}"
dataset=kazqad
train_part=train
index_field=title_text_raw
thread_qty=10
cand_qty=1000
collection_dir="$COLLECT_ROOT/$dataset"
input_dir="$collection_dir/input_data"
run_names=(bm25_mix bm25_mix_model1)

for run_name in "${run_names[@]}"; do
    cached_run="$collection_dir/derived_data/trec_runs_cached/$run_name/$train_part/run_${cand_qty}.bz2"
    output_qrels="$input_dir/train_answ_based_qrels_$run_name/qrels.txt"
    if [[ ! -s "$cached_run" ]]; then
        printf 'Missing or empty cached run: %s\n' "$cached_run" >&2
        exit 1
    fi
    if [[ -e "$output_qrels" || -L "$output_qrels" ]]; then
        printf 'Output qrels already exist: %s\n' "$output_qrels" >&2
        exit 1
    fi
done

work_dir=$(mktemp -d "$input_dir/.answer-qrels.XXXXXX")
trap 'rm -rf -- "$work_dir"' EXIT
work_part=${work_dir##*/}

# FlexNeuART checks the raw document field name on the query as well.
python3 - "$input_dir/$train_part/QuestionFields.jsonl" "$work_dir/QuestionFields.jsonl" "$index_field" <<'PYTHON'
import json
import sys

source_path, output_path, index_field = sys.argv[1:]
with open(source_path, encoding="utf-8") as source, open(output_path, "w", encoding="utf-8") as output:
    for line in source:
        query = json.loads(line)
        if "answer_list" not in query:
            raise SystemExit(f"{source_path}: missing answer_list. Use the KazQAD collection converter.")
        query.setdefault(index_field, query["text_raw"])
        output.write(json.dumps(query, ensure_ascii=False) + "\n")
PYTHON

cd "$FLEXNEUART_SCRIPTS_DIR"
export COLLECT_ROOT
for run_name in "${run_names[@]}"; do
    ./data_convert/create_answ_based_qrels.sh \
        "$dataset" "$work_part" "$index_field" "input_data/$work_part/$run_name.qrels" \
        -thread_qty "$thread_qty" \
        -cand_prov_uri "derived_data/trec_runs_cached/$run_name/$train_part/run_${cand_qty}.bz2" \
        -cand_prov trec_runs \
        -cand_prov_qty "$cand_qty"
done

for run_name in "${run_names[@]}"; do
    output_dir="$input_dir/train_answ_based_qrels_$run_name"
    mkdir -p "$output_dir"
    ln "$work_dir/$run_name.qrels" "$output_dir/qrels.txt"
    printf '%s\n' "$output_dir/qrels.txt"
done
