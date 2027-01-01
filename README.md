# LLM inference latency on a single Radeon GPU

When does a faster language model actually make people wait less?

I tested **Qwen2.5-1.5B-Instruct** on an AMD Radeon RX 9060 XT with 16 GB of VRAM, using vLLM 0.20.2 under WSL 2. The first sweep covered 60 conditions, three timed passes each, and 5,760 requests. It compared block-scaled FP8 and n-gram speculative decoding with BF16 under different prompt lengths, response lengths and client counts.

## What changed for the user?

With 16 clients asking for a 128-token explanation from a 65-token prompt, switching to FP8 cut median completion time from **2.43 s to 1.60 s**. That crossed a meaningful threshold. All 48 FP8 responses met the three latency targets. None of the 48 BF16 responses did.

The same switch helped less when the prompt grew. With 1,557 input tokens and 16 clients, FP8 generated 34% more tokens per second, but both modes missed the targets on every 128-token response.

| Input → output tokens | Clients | BF16 tokens/s | FP8 tokens/s | BF16 passed | FP8 passed |
|---|---:|---:|---:|---:|---:|
| 65 → 64 | 16 | 820.78 | 1,206.36 | 192/192 | 192/192 |
| 65 → 64 | 32 | 818.49 | 1,212.11 | 48/192 | 48/192 |
| 65 → 128 | 16 | 841.66 | 1,277.42 | 0/48 | 48/48 |
| 1,557 → 128 | 16 | 449.76 | 603.76 | 0/48 | 0/48 |

A response passed if the first text arrived within 250 ms, average time per output token stayed at or below 50 ms, and the stream finished within 2 seconds. **Goodput** counts passing responses per second. These thresholds are choices for this experiment.

- **FP8** increased output throughput by 8.9–51.8% and reduced median completion time in all 15 matched comparisons. Goodput improved in 13.
- **N-gram speculation** improved throughput by 22.7% at one client and 15.6% at four on a code edit that reused much of the input. It slowed all 13 explanation cases. Its control used synchronous BF16 because enabling n-gram lookup changed the scheduler.

## What remains

The fixed-concurrency sweep is complete. The next question is how the queue behaves when requests arrive independently of completions. That calls for reproducible arrival schedules, a wider range of prompts and stronger answer-quality checks. A separate 7B experiment still needs a memory feasibility check and its own baseline.
