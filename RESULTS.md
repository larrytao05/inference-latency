# When did FP8 and speculative decoding help?

**Qwen2.5-1.5B-Instruct · Radeon RX 9060 XT 16 GB · vLLM 0.20.2 · 31 Dec 2026 – 1 Jan 2027 UTC**

[60 measured conditions](results/sweep-60.csv) · [Raw timings](results/raw/) · [Run manifest](results/manifest.json) · [Reproduction guide](serving/README.md) · [Remaining work](#remaining-work)

Block-scaled FP8 improved output throughput in all 15 comparisons and goodput in 13. N-gram speculation helped on both code edits and slowed all 13 explanations. The biggest difference for a user came when an optimization moved the whole response inside a latency target.

## When faster generation changed the outcome

Each response had to meet three targets together. The first visible text had to arrive within **250 ms**, the average time per output token had to stay within **50 ms**, and the whole stream had to finish within **2,000 ms**. Goodput counts responses that met all three targets per second. The targets were chosen for this study.

At 16 clients and 128 output tokens, changing the prompt changed what FP8 could achieve. First text, time per output token (TPOT) and completion times below are in milliseconds.

| Input | Mode | First p50 | TPOT p50 | Completion p50 | Completion p95 | Passed | Goodput (req/s) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 65 | BF16 | 102.78 | 18.30 | 2,427.45 | 2,432.86 | 0/48 | 0 |
| 65 | FP8 | 96.06 | 11.82 | 1,596.82 | 1,607.50 | 48/48 | 9.980 |
| 1,557 | BF16 | 1,131.17 | 26.26 | 4,461.58 | 4,549.03 | 0/48 | 0 |
| 1,557 | FP8 | 931.82 | 18.87 | 3,316.16 | 3,387.82 | 0/48 | 0 |

For the short prompt, every BF16 response met the first two targets and missed the completion deadline. FP8 brought even the 95th percentile below 1.61 seconds. The three passes produced 841.08–841.99 output tokens/s on BF16 and 1,272.28–1,282.06 on FP8.

For the long prompt, **44 of 48** requests in each mode already missed the first-text target. All 48 missed the completion target. FP8 still generated 34.2% more tokens per second. That gain would matter under different deadlines.

With the same long prompt and only 16 output tokens, all 48 FP8 responses finished within two seconds. Zero passed all three checks. Of those 48, 42 missed first text and 24 missed TPOT. Some missed both.

## What happened at the concurrency limit

![Output throughput levels off at 16 clients, while responses meeting all three targets per second drop sharply at 32 clients.](results/traffic.png)

The server admitted at most 16 active sequences. For the 65 → 64 explanation task, each timed batch contained 64 requests. At 32 clients, up to 16 more requests could be waiting while the first group ran.

| Mode | Clients | Mean server queue (ms) | First p50 / p95 (ms) | TPOT p50 (ms) | Tokens/s | Passed | Goodput (req/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 16 | 0.020 | 103.85 / 121.84 | 18.36 | 820.78 | 192/192 | 12.825 |
| BF16 | 32 | 917.933 | 1,317.72 / 1,377.87 | 18.43 | 818.49 | 48/192 | 3.197 |
| FP8 | 16 | 0.019 | 95.73 / 104.72 | 11.93 | 1,206.36 | 192/192 | 18.849 |
| FP8 | 32 | 612.981 | 897.00 / 935.61 | 12.26 | 1,212.11 | 48/192 | 4.735 |

At 32 clients all 192 FP8 responses met the TPOT and completion targets. **144 missed first text.** Mean server queue time rose by about 613 ms, while median TPOT rose by just 0.33 ms. This pattern is consistent with requests waiting for admission. These finite batches do not establish a sustained arrival-rate limit.

## All 15 matched workloads

The four throughput columns are output tokens per second. Each row holds the task, lengths and client count fixed. **FP8 Δ** uses default asynchronous BF16. **N-gram Δ** uses synchronous BF16 because this vLLM configuration disabled asynchronous scheduling with n-gram lookup. The last column is accepted draft tokens divided by proposed tokens over the three timed passes.

| Task and input → output | Clients | BF16 | FP8 | FP8 Δ | Sync BF16 | N-gram | N-gram Δ | Accepted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Edit 154 → 64 | 1 | 83.53 | 94.14 | +12.7% | 76.60 | 93.95 | +22.7% | 48.5% |
| Edit 154 → 64 | 4 | 303.07 | 343.36 | +13.3% | 272.98 | 315.60 | +15.6% | 48.5% |
| Explain 65 → 16 | 1 | 76.77 | 83.62 | +8.9% | 72.39 | 45.69 | -36.9% | 0.0% |
| Explain 65 → 16 | 16 | 658.34 | 886.44 | +34.6% | 625.79 | 567.01 | -9.4% | 0.0% |
| Explain 65 → 64 | 1 | 83.70 | 96.15 | +14.9% | 77.04 | 52.37 | -32.0% | 25.0% |
| Explain 65 → 64 | 4 | 308.00 | 347.66 | +12.9% | 283.26 | 200.06 | -29.4% | 25.0% |
| Explain 65 → 64 | 8 | 432.28 | 652.30 | +50.9% | 411.17 | 386.90 | -5.9% | 25.0% |
| Explain 65 → 64 | 16 | 820.78 | 1206.36 | +47.0% | 770.77 | 708.55 | -8.1% | 25.5% |
| Explain 65 → 64 | 32 | 818.49 | 1212.11 | +48.1% | 775.99 | 718.31 | -7.4% | 25.3% |
| Explain 65 → 128 | 1 | 84.54 | 98.19 | +16.1% | 81.58 | 51.08 | -37.4% | 9.4% |
| Explain 65 → 128 | 16 | 841.66 | 1277.42 | +51.8% | 827.17 | 669.22 | -19.1% | 9.7% |
| Explain 1,557 → 16 | 1 | 52.65 | 61.74 | +17.3% | 52.51 | 36.83 | -29.9% | 0.0% |
| Explain 1,557 → 16 | 16 | 114.67 | 141.64 | +23.5% | 117.34 | 106.21 | -9.5% | 0.0% |
| Explain 1,557 → 128 | 1 | 78.07 | 90.78 | +16.3% | 76.03 | 45.90 | -39.6% | 0.0% |
| Explain 1,557 → 128 | 16 | 449.76 | 603.76 | +34.2% | 450.56 | 279.38 | -38.0% | 0.5% |

### What the controls tell us

- **FP8** reduced median and p95 TPOT and completion time in all 15 cases. Median first text improved in 14. At eight clients on 65 → 64 it went from 69.25 to 76.23 ms even though throughput increased 50.9%. Higher goodput in 13 cases mostly came from completing the same number of passing requests faster. The pass count increased in just one case.
- **N-gram** searches for the last 2–5 tokens in prior text and proposes up to four following tokens for the model to verify. On the edit, much of the function could be copied. The model accepted 3,168 of 6,528 proposed tokens across both client counts. At four clients the gain was 15.6% over sync BF16, or 4.1% over default BF16.
- **Explanations** saw n-gram throughput losses of 5.9–39.6% versus sync BF16. With one client on 65 → 128, first text took about 28 ms in both modes. Median completion rose from 1.57 to 2.48 seconds. Passing responses fell from 48 to zero. The recorded acceptance rates suggest a reason to investigate verification overhead. This study did not profile individual kernels.

## How to interpret the numbers

The benchmark ran on one Windows 11 desktop with a Ryzen 5 7600X and an RX 9060 XT (gfx1200), using Ubuntu 24.04 under WSL 2 and Docker Desktop. All timed requests used the PC’s loopback interface. Each mode used the [same base revision](serving/config.yaml), a 4,096-token context limit, 16 active sequence slots, a 0.75 GPU memory fraction and automatic KV cache precision with a BF16 base dtype.

- **Traffic.** A worker started a new request when its previous stream finished, until the batch drained. This is closed-loop traffic. The edit and length tests used 16 requests per batch. At 16 clients that is one burst. The traffic test used 64 requests per batch.
- **Prompts.** The [workloads](scripts/workloads.py) are a Python checkout edit and two versions of a binary-search explanation. The long version adds 96 irrelevant order records. This changes content as well as length. The client used temperature zero, a fresh cache salt for each request, equal minimum and maximum output lengths and ignored end-of-sequence tokens.
- **Repetitions.** Three passes per condition, with client order reversed on the middle pass. Each client level had a warmup of at least four requests or one per client, whichever was larger. In total, 608 warmups were excluded. The [24 measurement files](results/raw/) contain 5,760 timed requests and 380,928 output tokens. Engine counters show zero timed prefix-cache hits and zero preemptions.
- **Timing.** First text is the first nonempty streamed text fragment, a proxy for time to first token. TPOT is the time from first to last text divided by output tokens minus one. A fragment can contain multiple tokens, especially with speculation. The CSV also gives the p95 of each request’s longest gap between text fragments. End-to-end time includes the final `[DONE]` marker.
- **Aggregation.** The [summarizer](scripts/summarize.py) pools requests for medians and nearest-rank p95. It divides total tokens or passing requests by summed batch wall time. The CSV includes minimum and maximum single-pass throughput. Three passes on one machine in separate sessions support descriptive comparisons only.

## Which FP8 runs count?

The accepted [converter](serving/prepare_fp8.py) quantized 196 projection matrices into 128 × 128 E4M3FN blocks. Activations use dynamic scaling. The embeddings, tied output head, norms and biases retain their original precision. vLLM selected `TritonFp8BlockScaledMMKernel` with generic tuning. Results apply to this full configuration.

| Configuration | Exact answers | Additional checks | Use |
|---|---:|---|---|
| [BF16](results/quality/bf16.json) | 9/24 | Reference | Control |
| [Online FP8 conversion](results/quality/fp8-default-rocm.json) | 0/24 | Garbled text despite successful streaming | Excluded |
| [Offline per-tensor FP8](results/quality/fp8-per-tensor.json) | 9/24 | Edit prefixes passed 14/20 at four clients and 1/16 at sixteen | Excluded |
| [Offline block FP8](results/quality/fp8.json) | 9/24 | Edit prefixes passed 8/8, 20/20 and 16/16 at one, four and sixteen clients | Included |

The [quality test](scripts/quality.py) scores exact strings after trimming outer whitespace. BF16 and block FP8 answered the same nine questions correctly, but four answer strings changed. The concurrency checks were separate untimed diagnostics. Goodput measures latency only. These checks cannot establish that users receive equally good answers.

## Remaining work

1. **Test independent arrivals.** Replay seeded fixed-interval and Poisson schedules at matched request rates. Record offered load, dispatch delay, queue time and deadline misses. Find the rate where additional traffic stops increasing goodput.
2. **Broaden prompts and quality checks.** Use a reproducible prompt set stratified by input length and amount of reusable text. Include natural stopping, score complete edits and evaluate explanation quality. Separate the effect of prompt content from length.
3. **Harden mode verification.** Record model root, scheduler, checkpoint hash, image and kernel with every run. Fail the smoke test on incorrect answers. Isolate the failed FP8 configurations by varying conversion, scale granularity and kernel one at a time. Their root cause remains open.
4. **Check repeatability and scale.** Alternate mode order across more sessions, report run-to-run uncertainty and test sensitivity to the three latency thresholds. Check whether a 7B BF16 control fits the 16 GB card with sufficient KV memory before comparing a larger model.

No open-loop arrival tests or 7B results are included in this sweep.
