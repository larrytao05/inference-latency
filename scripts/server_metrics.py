"""Diff vLLM counters outside timed intervals on an otherwise idle, single-model server."""
from time import monotonic, sleep
from urllib.request import urlopen

COUNTERS = (
    "generation_tokens_total",
    "prompt_tokens_total",
    "prefix_cache_hits_total",
    "num_preemptions_total",
    "spec_decode_num_draft_tokens_total",
    "spec_decode_num_accepted_tokens_total",
    "inter_token_latency_seconds_count",
    "inter_token_latency_seconds_sum",
    "request_queue_time_seconds_sum",
    "request_queue_time_seconds_count",
)


def read_counters(base: str) -> dict[str, float]:
    totals: dict[str, float] = {}
    with urlopen(base + "/metrics", timeout=5) as response:
        for raw in response:
            if not raw.startswith(b"vllm:"):
                continue
            line = raw.decode()
            key = line[5:].split("{", 1)[0].split()[0]
            if key in COUNTERS:
                totals[key] = totals.get(key, 0.0) + float(line.split()[-1])
    if "generation_tokens_total" not in totals:
        raise RuntimeError("Expected vLLM token counters at /metrics")
    return totals


def measure_counters(base: str, before: dict[str, float], expected: int) -> dict[str, float]:
    # The engine can publish a few milliseconds after the last SSE event.
    deadline = monotonic() + 5
    while True:
        after = read_counters(base)
        delta = {key: value - before.get(key, 0) for key, value in after.items()}
        observed = delta["generation_tokens_total"]
        if observed >= expected or monotonic() >= deadline:
            break
        sleep(0.05)
    if observed != expected or any(value < 0 for value in delta.values()):
        raise RuntimeError(f"Expected {expected} generated tokens on a dedicated server, saw {observed}")
    if delta.get("prefix_cache_hits_total"):
        raise RuntimeError("Prefix cache hits detected, check that cache_salt is supported")
    return delta
