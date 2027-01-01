#!/usr/bin/env bash
# Run against an already-started, idle vLLM server. The label does not change it.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?Usage: bash scripts/sweep.sh MODE [edit|traffic|lengths|all]}
stage=${2:-all}
base=${BASE_URL:-http://127.0.0.1:8000}
case "$mode" in
  bf16|bf16-sync|ngram|fp8) ;;
  *) echo "Expected bf16, bf16-sync, ngram or fp8" >&2; exit 2 ;;
esac
case "$stage" in
  edit|traffic|lengths|all) ;;
  *) echo "Expected edit, traffic, lengths or all" >&2; exit 2 ;;
esac
mkdir -p results

measure() {
  local label=$1
  shift
  local file="results/$mode-$label-$(date -u +%Y%m%dT%H%M%SZ).json"
  echo "Recording $file"
  python3 scripts/benchmark.py --base-url "$base" --mode "$mode" --output "$file" "$@"
}

if [[ $stage == edit || $stage == all ]]; then
  measure edit --workload edit
fi
if [[ $stage == traffic || $stage == all ]]; then
  measure traffic --requests 64 --concurrency 1 4 8 16 32
fi
if [[ $stage == lengths || $stage == all ]]; then
  for workload in explain long-explain; do
    for tokens in 16 128; do
      measure "$workload-out$tokens" --workload "$workload" --output-tokens "$tokens" \
        --requests 16 --concurrency 1 16
    done
  done
fi
