# Run the benchmark on an RX 9060 XT

The measured setup used Windows 11, Docker Desktop with WSL 2 integration for Ubuntu 24.04, and a Radeon RX 9060 XT with 16 GB of VRAM. The launcher depends on WSL’s GPU bridge. Run commands in Ubuntu from the repository root. To inspect prior results without GPU access, use the [offline checks](../README.md#check-the-results-without-a-gpu).

## Prepare the environment

Python 3.11 or newer is sufficient for the client. The [launcher](serve.sh) pins the ROCm image for vLLM 0.20.2 by digest. The [configuration](config.yaml) pins Qwen2.5-1.5B-Instruct. The first launch downloads the image and model. Docker stores the latter in the `inference-latency-hf` volume.

Verify that the WSL GPU device, the AMD [ROCDXG](https://github.com/ROCm/librocdxg) 1.2.0 bridge and DXCore are present before starting.

```bash
docker version
test -c /dev/dxg
test -f /opt/rocm/lib/librocdxg.so.1.2.0
test -f /usr/lib/wsl/lib/libdxcore.so
```

Extract AMD’s WSL SMI 1.2.2 package locally for device discovery. Verify the checksum before extraction.

```bash
(
set -e
mkdir -p .local/amdsmi
curl -fsSLo .local/amdsmi/rocdxg-amd-smi-lib_1.2.2_amd64.deb \
  https://github.com/ROCm/librocdxg/releases/download/v1.2.2/rocdxg-amd-smi-lib_1.2.2_amd64.deb
printf '%s\n' 'f9b601457ea513a223c7dd2cc281fb0aef1d11f21f38ce6108dc76e665ad6cc5  .local/amdsmi/rocdxg-amd-smi-lib_1.2.2_amd64.deb' | sha256sum --check
dpkg-deb -x .local/amdsmi/rocdxg-amd-smi-lib_1.2.2_amd64.deb .local/amdsmi/extracted
)
```

## Run one mode at a time

Start the default BF16 server first and leave the terminal open. It exposes only `127.0.0.1:8000` on the host. Keep it on loopback.

```bash
bash serving/serve.sh
```

Once startup finishes, use another terminal in the same directory. The smoke test should stream a coherent answer containing **Paris**. The current client checks that it received text. Read the answer before proceeding.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/version
curl -fsS http://127.0.0.1:8000/v1/models
python3 -B scripts/smoke_test.py
docker logs inference-latency-vllm 2>&1 | grep -Ei 'scheduling|fp8|speculative'
```

Confirm version `0.20.2`, model ID `Qwen/Qwen2.5-1.5B-Instruct` and the expected scheduler in the startup log. Then run the client on the same machine with no competing requests. For example, run the default BF16 traffic series.

```bash
bash scripts/sweep.sh bf16 traffic
```

Use one of `edit`, `traffic`, `lengths` or `all` as the stage. The last choice includes the other three. Each completed group writes a timestamped file in `results/`. Leave the original files under `results/raw/` unchanged. A printed pass is still in memory until its group finishes. The wrapper uses port 8000 by default. If you call `scripts/benchmark.py` directly, pass `--base-url http://127.0.0.1:8000` since its default is port 18000.

After the client finishes and the running and waiting request counts reach zero, release the GPU before changing modes.

```bash
curl -fsS http://127.0.0.1:8000/metrics | grep -E '^vllm:num_requests_(running|waiting)\{'
```

```bash
docker stop --timeout 25 inference-latency-vllm
```

### Scheduler and speculation controls

Each launch below is an alternative to the default server. Repeat the checks above for each launch. The [sweep script](../scripts/sweep.sh) **only labels measurements**. It never changes the serving mode. Use the matching label for each server.

| Label | Expected configuration | Complete client sweep |
|---|---|---|
| `bf16` | Default asynchronous scheduling | `bash scripts/sweep.sh bf16 all` |
| `bf16-sync` | Synchronous scheduling | `bash scripts/sweep.sh bf16-sync all` |
| `ngram` | Synchronous BF16, four proposed tokens per lookup | `bash scripts/sweep.sh ngram all` |
| `fp8` | Asynchronous, prepared block FP8, no speculation | `bash scripts/sweep.sh fp8 all` |

Launch the synchronous control with

```bash
bash serving/serve.sh --no-async-scheduling
```

Launch n-gram speculation with

```bash
bash serving/serve.sh --speculative-config '{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_min":2,"prompt_lookup_max":5}'
```

### Block-scaled FP8

Once the BF16 image and original weights are cached, [prepare a separate checkpoint](prepare_fp8.py). The conversion uses CPU operations inside the pinned image, with networking off and the original volume mounted read-only. The converter targets the pinned 1.5B model specifically.

```bash
bash serving/serve.sh --prepare-fp8
rev=$(awk '$1 == "revision:" {print $2}' serving/config.yaml)
cat ".local/fp8-block/$rev/manifest.json"
sha256sum ".local/fp8-block/$rev/model.safetensors"
```

Compare the digest with `checkpoint.fp8_sha256` in the [run manifest](../results/manifest.json). Investigate any mismatch before comparing results.

```bash
bash serving/serve.sh --fp8
```

Check that the model root is `/model-fp8`, scheduling is asynchronous and the log reports `TritonFp8BlockScaledMMKernel for Fp8LinearMethod`. Direct online conversion of the BF16 checkpoint with `--quantization fp8` produced corrupt output in this setup. See [which runs counted](../RESULTS.md#which-fp8-runs-count).

Repeat the untimed edit checks before benchmarking. An incorrect prefix raises an exception. Stop and inspect any failures.

```bash
PYTHONPATH=scripts python3 -B - <<'PY'
from benchmark import run_batch

for clients, requests in [(1, 8), (4, 20), (16, 16)]:
    samples, _ = run_batch("http://127.0.0.1:8000", clients, requests, "edit", 64)
    print(clients, len(samples), "checked prefixes")
PY
```

For the separate 24-question check, run `python3 -B scripts/quality.py --mode fp8 --output results/quality-new-fp8.json` against the verified server. Use `bf16` and a different output filename for the reference. Keep these diagnostics outside the timing CSV.

## References

- [vLLM 0.20.2 FP8 W8A8](https://docs.vllm.ai/en/v0.20.2/features/quantization/fp8/)
- [vLLM 0.20.2 speculative decoding](https://docs.vllm.ai/en/v0.20.2/features/speculative_decoding/)
