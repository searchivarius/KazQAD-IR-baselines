#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/train_collection_common.bash" \
    msmarco_doc_v1 xlm_r training/original/text_raw \
    ../kazqad/model_conf/xlm_r.json "$@"
