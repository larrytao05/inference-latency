"""Write a CSV for result files produced by benchmark.py (including the earlier pilots)."""

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path


def summarize(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    levels = sorted({run["concurrency"] for run in data["runs"]})
    return [summarize_level(path, data, level) for level in levels]


def summarize_level(path: Path, data: dict, level: int) -> dict:
    runs = data["runs"]
    limits = data["goodput_limits_ms"]
    batches = [run for run in runs if run["concurrency"] == level]
    samples = [s for run in batches for s in run["samples"]]
    seconds = sum(run["seconds"] for run in batches)
    out = data["output_tokens"]
    prompt = samples[0]["prompt_tokens"]
    if any(s["output_tokens"] != out or s["prompt_tokens"] != prompt for s in samples):
        raise ValueError(f"Inconsistent token lengths in {path}")
    passed = sum(
        s["first_text_ms"] <= limits["first_text"]
        and s["per_output_token_ms"] <= limits["per_output_token"]
        and s["end_to_end_ms"] <= limits["end_to_end"]
        for s in samples
    )
    rates = [len(run["samples"]) * out / run["seconds"] for run in batches]
    totals: dict[str, float] = {}
    for run in batches:
        for key, value in run.get("server_counters", {}).items():
            totals[key] = totals.get(key, 0) + value
    if totals and (
        totals["generation_tokens_total"] != len(samples) * out
        or totals["prompt_tokens_total"] != len(samples) * prompt
        or totals["prefix_cache_hits_total"] != 0
    ):
        raise ValueError(f"Unexpected engine token counts or cache hits in {path}")

    def mean_interval(metric: str) -> float | None:
        count = totals.get(metric + "_count", 0)
        return round(1000 * totals[metric + "_sum"] / count, 3) if count else None

    def p50(key: str) -> float:
        return round(statistics.median(s[key] for s in samples), 2)

    def p95(key: str) -> float:
        index = math.ceil(len(samples) * 0.95) - 1
        return round(sorted(s[key] for s in samples)[index], 2)

    drafted = totals.get("spec_decode_num_draft_tokens_total", 0)
    accepted = totals.get("spec_decode_num_accepted_tokens_total", 0)
    if not 0 <= accepted <= drafted:
        raise ValueError(f"Invalid draft acceptance in {path}")
    return {
        "file": path.name,
        "mode": data.get("mode", "legacy"),
        "workload": data.get("workload", "explain"),
        "prompt_tokens": prompt,
        "output_tokens": out,
        "concurrency": level,
        "batches": len(batches),
        "requests": len(samples),
        "first_text_p50_ms": p50("first_text_ms"),
        "first_text_p95_ms": p95("first_text_ms"),
        "tpot_p50_ms": p50("per_output_token_ms"),
        "tpot_p95_ms": p95("per_output_token_ms"),
        "end_to_end_p50_ms": p50("end_to_end_ms"),
        "end_to_end_p95_ms": p95("end_to_end_ms"),
        "output_tok_s": round(len(samples) * out / seconds, 2),
        "min_batch_tok_s": round(min(rates), 2),
        "max_batch_tok_s": round(max(rates), 2),
        "pass_count": passed,
        "goodput_req_s": round(passed / seconds, 3),
        "mean_queue_ms": mean_interval("request_queue_time_seconds"),
        "mean_engine_step_ms": mean_interval("inter_token_latency_seconds"),
        "text_fragments_p50": p50("text_fragments") if "text_fragments" in samples[0] else None,
        "max_text_gap_p95_ms": p95("max_text_gap_ms") if "max_text_gap_ms" in samples[0] else None,
        "preemptions": totals.get("num_preemptions_total"),
        "drafted": int(drafted) if "spec_decode_num_draft_tokens_total" in totals else None,
        "accepted": int(accepted) if "spec_decode_num_accepted_tokens_total" in totals else None,
        "acceptance_pct": round(100 * accepted / drafted, 2) if drafted else None,
    }



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    rows = [row for path in args.results for row in summarize(path)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
