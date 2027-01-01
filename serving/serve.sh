#!/usr/bin/env bash
set -euo pipefail

dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
image="vllm/vllm-openai-rocm:v0.20.2@sha256:e57241b32b416e1a6ec651cb1eb013f83fc710738d15b6328e0cdc428349f651"

fp8_dir="$dir/../.local/fp8-block"
if [[ ${1:-} == --prepare-fp8 ]]; then
  mkdir -p "$fp8_dir"
  docker volume inspect inference-latency-hf >/dev/null
  exec docker run --rm --network none --pull never --user "$(id -u):$(id -g)" \
    --mount type=volume,src=inference-latency-hf,dst=/cache,readonly \
    --mount "type=bind,src=$fp8_dir,dst=/output" \
    --mount "type=bind,src=$dir/config.yaml,dst=/config.yaml,readonly" \
    --mount "type=bind,src=$dir/prepare_fp8.py,dst=/prepare_fp8.py,readonly" \
    --entrypoint python3 "$image" -B /prepare_fp8.py
fi

mounts=()
if [[ ${1:-} == --fp8 ]]; then
  shift
  revision="$(awk '$1 == "revision:" {print $2}' "$dir/config.yaml")"
  model="$(awk '$1 == "model:" {print $2}' "$dir/config.yaml")"
  [[ $revision =~ ^[0-9a-f]{40}$ && -f "$fp8_dir/$revision/manifest.json" ]] || {
    echo "Run bash serving/serve.sh --prepare-fp8 first" >&2
    exit 1
  }
  mounts=(--mount "type=bind,src=$fp8_dir/$revision,dst=/model-fp8,readonly" --env HF_HUB_OFFLINE=1)
  set -- --model /model-fp8 --served-model-name "$model" --quantization fp8 "$@"
fi

smi="$dir/../.local/amdsmi/extracted/opt/rocm-wsl"
test -f "$smi/lib/libamd_smi.so.1.2.2" || { echo "AMD WSL SMI 1.2.2 is missing" >&2; exit 1; }

exec docker run --rm --name inference-latency-vllm \
  "${mounts[@]}" --shm-size=2g \
  --device=/dev/dxg \
  --mount type=bind,src=/usr/lib/wsl/lib/libdxcore.so,dst=/usr/lib/libdxcore.so,readonly \
  --mount type=bind,src=/opt/rocm/lib/librocdxg.so.1.2.0,dst=/usr/lib/librocdxg.so,readonly \
  --env HSA_ENABLE_DXG_DETECTION=1 --env ROCPROFILER_REGISTER_ENABLED=0 --env VLLM_WORKER_MULTIPROC_METHOD=spawn --env LD_PRELOAD=/usr/lib/libdxcore.so:/usr/lib/librocdxg.so \
  --mount "type=bind,src=$smi,dst=/opt/rocm-wsl,readonly" \
  --mount "type=bind,src=$smi/share/amd_smi/amdsmi,dst=/usr/local/lib/python3.12/dist-packages/amdsmi,readonly" \
  --mount "type=bind,src=$dir/config.yaml,dst=/config.yaml,readonly" \
  --mount type=volume,src=inference-latency-hf,dst=/root/.cache/huggingface \
  --publish 127.0.0.1:8000:8000 \
  "$image" --config /config.yaml --host 0.0.0.0 --port 8000 "$@"
