#!/usr/bin/env bash
set -euo pipefail

script_dir=$(dirname -- "${BASH_SOURCE[0]}")
exec "$script_dir/export_train.sh" --answer-based-qrels "$@"
