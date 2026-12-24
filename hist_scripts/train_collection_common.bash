dataset=$1
backbone=$2
train_subdir=$3
json_conf=$4
shift 4

device_name=cuda:0
epoch_qty=${EPOCH_QTY:-1}
use_amp=0
init_model=
experiment_tag=
while (( $# )); do
    if [[ "$1" == "--amp" ]]; then
        use_amp=1
        shift
        continue
    fi
    (( $# >= 2 )) || break
    case "$1" in
        --device) device_name=$2 ;;
        --epoch-qty|-epoch_qty) epoch_qty=$2 ;;
        --init-model) init_model=$2 ;;
        --experiment-tag) experiment_tag=$2 ;;
        *) break ;;
    esac
    shift 2
done
if (( $# > 0 )); then
    printf 'Usage: %s [--device mps|cpu|cuda|cuda:<index>] [--epoch-qty N] [--amp] [--init-model PATH --experiment-tag TAG]\n' "${0##*/}" >&2
    exit 2
fi
if [[ -n "$init_model" || -n "$experiment_tag" ]]; then
    if [[ -z "$init_model" || ! "$experiment_tag" =~ ^[a-zA-Z0-9_-]+$ ]]; then
        printf 'Provide both an initial model and an experiment tag with letters, digits, underscores, or hyphens.\n' >&2
        exit 2
    fi
fi
if [[ ! "$epoch_qty" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Expected a positive epoch count, got: %s\n' "$epoch_qty" >&2
    exit 2
fi

set --
if [[ "$device_name" == cuda || "$device_name" =~ ^cuda:[0-9]+$ ]]; then
    use_amp=1
elif [[ "$device_name" != mps && "$device_name" != cpu ]]; then
    printf 'Unsupported device: %s. Use mps, cpu, cuda, or cuda:<index>.\n' "$device_name" >&2
    exit 2
fi
if (( use_amp )); then
    if [[ "$device_name" == cpu ]]; then
        printf 'FP16 AMP requires a CUDA or MPS device.\n' >&2
        exit 2
    fi
    set -- -amp
fi

COLLECT_ROOT=$(cd "${COLLECT_ROOT:-$HOME/data/flexneuart_collections}" && pwd)
FLEXNEUART_SCRIPTS_DIR="${FLEXNEUART_SCRIPTS_DIR:-$HOME/flexneuart_scripts}"
model_type=vanilla_bert
seed=0
experiment_subdir="$backbone/$train_subdir"
collection_dir="$COLLECT_ROOT/$dataset"
derived_dir="$collection_dir/derived_data"
if [[ -n "$init_model" ]]; then
    if [[ "$init_model" != /* ]]; then
        init_model="$collection_dir/$init_model"
    fi
    if [[ ! -f "$init_model" || ! -s "$init_model" ]]; then
        printf 'Missing or empty initial model: %s\n' "$init_model" >&2
        exit 1
    fi
    experiment_subdir+="_$experiment_tag"
    set -- "$@" -init_model "$init_model"
fi
model_dir="$derived_dir/ir_models/$model_type/$experiment_subdir/$seed"

if [[ -e "$model_dir" || -L "$model_dir" ]]; then
    printf 'Training output already exists: %s\n' "$model_dir" >&2
    exit 1
fi
for input in "$collection_dir/$json_conf" \
    "$derived_dir/$train_subdir/"{data_query.tsv,data_docs.tsv,train_pairs.tsv,test_run.txt,qrels.txt}; do
    if [[ ! -s "$input" ]]; then
        printf 'Missing or empty training input: %s\n' "$input" >&2
        exit 1
    fi
done

cd "$FLEXNEUART_SCRIPTS_DIR"
export COLLECT_ROOT
exec ./train_nn/train_model.sh "$dataset" "$train_subdir" "$model_type" \
    -device_name "$device_name" "$@" \
    -save_epoch_snapshots \
    -seed "$seed" \
    -epoch_qty "$epoch_qty" \
    -epoch_repeat_qty 1 \
    -add_exper_subdir "$experiment_subdir" \
    -json_conf "$json_conf"
