import argparse
import json
import math
import statistics
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen
from uuid import uuid4

from server_metrics import measure_counters, read_counters
from workloads import PROMPTS, validate_text

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LIMITS_MS = {"first_text": 250, "per_output_token": 50, "end_to_end": 2000}


@dataclass(frozen=True)
class Sample:
    prompt_tokens: int
    output_tokens: int
    first_text_ms: float
    per_output_token_ms: float
    end_to_end_ms: float
    text_fragments: int
    max_text_gap_ms: float

    def meets_limits(self) -> bool:
        return (
            self.first_text_ms <= LIMITS_MS["first_text"]
            and self.per_output_token_ms <= LIMITS_MS["per_output_token"]
            and self.end_to_end_ms <= LIMITS_MS["end_to_end"]
        )


def stream_request(base_url: str, workload: str, output_tokens: int) -> Sample:
    request = Request(
        base_url + "/v1/chat/completions",
        data=json.dumps({
            "model": MODEL,
            "messages": [{"role": "user", "content": PROMPTS[workload]}],
            "temperature": 0,
            "min_tokens": output_tokens,
            "max_tokens": output_tokens,
            "ignore_eos": True,
            "cache_salt": uuid4().hex,
            "stream": True,
            "stream_options": {"include_usage": True},
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = perf_counter()
    first = last = None
    usage = None
    fragments: list[str] = []
    max_gap = 0.0
    with urlopen(request, timeout=120) as response:
        for line in response:
            received = perf_counter()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                end = received
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(str(event["error"]))
            if event.get("usage"):
                usage = event["usage"]
            choices = event.get("choices", [])
            content = choices[0]["delta"].get("content") if choices else None
            if content:
                fragments.append(content)
                if last is not None:
                    max_gap = max(max_gap, received - last)
                if first is None:
                    first = received
                last = received
        else:
            raise RuntimeError("Stream ended before [DONE]")

    if first is None or last is None or usage is None:
        raise RuntimeError("Stream did not contain text and token usage")
    validate_text(workload, "".join(fragments))
    if usage["completion_tokens"] != output_tokens:
        raise RuntimeError(f"Unexpected output token count: {usage}")
    if (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0):
        raise RuntimeError("Server reported cached prompt tokens")
    return Sample(
        prompt_tokens=usage["prompt_tokens"],
        output_tokens=output_tokens,
        first_text_ms=(first - start) * 1000,
        per_output_token_ms=(last - first) * 1000 / (output_tokens - 1),
        end_to_end_ms=(end - start) * 1000,
        text_fragments=len(fragments),
        max_text_gap_ms=max_gap * 1000,
    )


def run_batch(
    base_url: str, concurrency: int, requests: int, workload: str, output_tokens: int,
) -> tuple[list[Sample], float]:
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        start = perf_counter()
        pending = [
            pool.submit(stream_request, base_url, workload, output_tokens)
            for _ in range(requests)
        ]
        samples = [future.result() for future in pending]
        elapsed = perf_counter() - start
    return samples, elapsed


def p95(values: list[float]) -> float:
    return sorted(values)[math.ceil(len(values) * 0.95) - 1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:18000")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workload", choices=PROMPTS, default="explain")
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--requests", type=int, default=16, help="requests per batch")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--mode", default="unspecified", help="server label for the result file")
    args = parser.parse_args()
    levels = args.concurrency
    if len(set(levels)) != len(levels) or min(levels) < 1 or max(levels) > args.requests:
        parser.error("concurrency levels must be unique, positive, and no larger than --requests")
    if args.repetitions < 1 or args.output_tokens < 2:
        parser.error("need at least one repetition and two output tokens")
    if args.workload in ("copy", "edit") and args.output_tokens != 64:
        parser.error("copy and edit have prefix checks for 64 output tokens only")
    if args.output.exists():
        parser.error("output already exists")
    base = args.base_url.rstrip("/")
    with urlopen(base + "/health", timeout=5) as response:
        if response.status != 200:
            raise RuntimeError(f"Health check returned {response.status}")
    with urlopen(base + "/version", timeout=5) as response:
        version = json.load(response)["version"]

    counters = read_counters(base)
    warmups = sum(max(4, level) for level in levels)
    for level in levels:
        run_batch(base, level, max(4, level), args.workload, args.output_tokens)
    measure_counters(base, counters, warmups * args.output_tokens)
    runs = []
    for repetition in range(args.repetitions):
        for level in (levels if repetition % 2 == 0 else levels[::-1]):
            counters = read_counters(base)
            samples, elapsed = run_batch(
                base, level, args.requests, args.workload, args.output_tokens,
            )
            delta = measure_counters(base, counters, args.requests * args.output_tokens)
            runs.append((level, samples, elapsed, delta))
            print(f"pass {repetition + 1} c={level}: {elapsed:.2f} s", flush=True)
    lengths = {sample.prompt_tokens for _, batch, _, _ in runs for sample in batch}
    if len(lengths) != 1:
        raise RuntimeError(f"Prompt token count varied: {lengths}")

    for concurrency in levels:
        selected = [(batch, seconds) for level, batch, seconds, _ in runs if level == concurrency]
        all_samples = [sample for batch, _ in selected for sample in batch]
        elapsed = sum(seconds for _, seconds in selected)
        print(
            f"c={concurrency}, n={len(all_samples)}, "
            f"first text p50/p95={statistics.median(s.first_text_ms for s in all_samples):.1f}/"
            f"{p95([s.first_text_ms for s in all_samples]):.1f} ms, "
            f"time/output token p50={statistics.median(s.per_output_token_ms for s in all_samples):.1f} ms, "
            f"E2E p50/p95={statistics.median(s.end_to_end_ms for s in all_samples):.1f}/"
            f"{p95([s.end_to_end_ms for s in all_samples]):.1f} ms, "
            f"output={sum(s.output_tokens for s in all_samples) / elapsed:.1f} tok/s, "
            f"goodput={sum(s.meets_limits() for s in all_samples) / elapsed:.2f} req/s"
        )
    with args.output.open("x") as output:
        json.dump({
            "recorded_at": datetime.now(UTC).isoformat(),
            "vllm_version": version,
            "model": MODEL,
            "prompt": PROMPTS[args.workload],
            "mode": args.mode,
            "workload": args.workload,
            "output_tokens": args.output_tokens,
            "warmup_requests": warmups,
            "goodput_limits_ms": LIMITS_MS,
            "runs": [
                {
                    "concurrency": level,
                    "seconds": elapsed,
                    "server_counters": delta,
                    "samples": [asdict(s) for s in batch],
                }
                for level, batch, elapsed, delta in runs
            ],
        }, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
