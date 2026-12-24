backbone=$1
qrels_prefix=$2
run_name=$3
cand_train_qty=$4
shift 4

train_subdir="cedr_${qrels_prefix}_${run_name}_cand_train_${cand_train_qty}"

source "$(dirname -- "${BASH_SOURCE[0]}")/train_collection_common.bash" \
    kazqad "$backbone" "$train_subdir" "model_conf/$backbone.json" "$@"
