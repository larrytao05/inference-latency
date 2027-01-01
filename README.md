# LLM inference latency on a single Radeon GPU

[Experimental results](RESULTS.md) · [60-row CSV](results/sweep-60.csv) · [Reproduce the run](serving/README.md) · [Remaining work](RESULTS.md#remaining-work)

When does an increase in tokens per second actually make people wait less?

I tested **Qwen2.5-1.5B-Instruct** on an AMD Radeon RX 9060 XT with 16 GB of VRAM, using vLLM 0.20.2 under WSL 2. The first sweep covered 60 conditions, three timed passes each, and 5,760 requests. It compared block-scaled FP8 and n-gram speculative decoding with BF16 under different prompt lengths, response lengths and client counts.

## What changed for the user?

With 16 clients asking for a 128-token explanation from a 65-token prompt, switching to FP8 cut median completion time from **2.43 s to 1.60 s**. That crossed a meaningful threshold. All 48 FP8 responses met the three latency targets. None of the 48 BF16 responses did.

A longer prompt changed the outcome. With 1,557 input tokens and 16 clients, FP8 generated 34% more tokens per second, but both modes missed the targets on every 128-token response.

| Input → output tokens | Clients | BF16 tokens/s | FP8 tokens/s | BF16 passed | FP8 passed |
|---|---:|---:|---:|---:|---:|
| 65 → 64 | 16 | 820.78 | 1,206.36 | 192/192 | 192/192 |
| 65 → 64 | 32 | 818.49 | 1,212.11 | 48/192 | 48/192 |
| 65 → 128 | 16 | 841.66 | 1,277.42 | 0/48 | 48/48 |
| 1,557 → 128 | 16 | 449.76 | 603.76 | 0/48 | 0/48 |

A response passed if the first text arrived within 250 ms, average time per output token stayed at or below 50 ms, and the stream finished within 2 seconds. **Goodput** counts passing responses per second. These thresholds are choices for this experiment.

- **FP8** increased output throughput by 8.9–51.8% and reduced median completion time in all 15 matched comparisons. Goodput improved in 13.
- **N-gram speculation** improved throughput by 22.7% at one client and 15.6% at four on a code edit that reused much of the input. It slowed all 13 explanation cases. Its control used synchronous BF16 because enabling n-gram lookup changed the scheduler.

![From 16 to 32 clients, FP8 output holds near 1,210 tokens per second while goodput falls from 18.8 to 4.7 responses per second.](results/traffic.png)

## Check the results without a GPU

Run these commands from the repository root with Python 3.11 or newer. The verifier and tests use the standard library.

```bash
python3 -B scripts/verify_results.py
python3 -B -m unittest discover -s scripts -v
```

The verifier checks the 24 [raw measurements](results/raw/) against the [manifest](results/manifest.json), reruns the summarizer and compares the result byte for byte with the saved CSV. Expect 5,760 timed requests, 380,928 output tokens and 608 excluded warmups.

## How the experiment works

1. The [launcher](serving/serve.sh) starts a pinned vLLM container on localhost. The [model configuration](serving/config.yaml) caps the server at 16 active sequences and 4,096 tokens per sequence.
2. The [sweep](scripts/sweep.sh) chooses [prompts](scripts/workloads.py), output lengths and client counts. The [streaming client](scripts/benchmark.py) times each response and collects [server counters](scripts/server_metrics.py) around each batch.
3. The [summarizer](scripts/summarize.py) pools requests for latency percentiles and uses elapsed batch time for rates. [Quality checks](results/quality/) run separately.

To run inference, follow the [Radeon and WSL setup](serving/README.md). The client’s mode label does **not** change the running server. Only the offline, block-scaled FP8 checkpoint passed the concurrency checks.

## What remains

The fixed-concurrency sweep is complete. The next question is how the queue behaves when requests arrive independently of completions. That calls for reproducible arrival schedules, a wider range of prompts and stronger answer-quality checks. A separate 7B experiment still needs a memory feasibility check and its own baseline.
