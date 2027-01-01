"""Verify the frozen sweep and reproduce its CSV without starting a server."""

import csv
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

from workloads import PROMPTS

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def check(condition, message):
    if not condition:
        raise SystemExit(message)


def main():
    manifest = json.loads((RESULTS / "manifest.json").read_text())
    files = []
    warmups = 0
    for name, digest in sorted(manifest["sweep_sha256"].items()):
        path = ROOT / name
        check(path.resolve().parent == RESULTS / "raw", f"Unexpected path {name}")
        raw = path.read_bytes()
        check(hashlib.sha256(raw).hexdigest() == digest, f"Changed measurement {name}")
        data = json.loads(raw)
        check(data["model"] == manifest["model"], f"Model mismatch in {name}")
        check(data["vllm_version"] == manifest["version"], f"Version mismatch in {name}")
        check(data["prompt"] == PROMPTS[data["workload"]], f"Prompt mismatch in {name}")
        check(data["goodput_limits_ms"] == manifest["slo_ms"], f"Limits mismatch in {name}")
        warmups += data["warmup_requests"]
        files.append(str(path))

    # Use the same aggregation entry point as the original sweep.
    command = [sys.executable, "-B", str(ROOT / "scripts" / "summarize.py")]
    summary = subprocess.check_output(command + files)
    check(hashlib.sha256(summary).hexdigest() == manifest["summary_sha256"], "Summary digest mismatch")
    check(summary == (RESULTS / "sweep-60.csv").read_bytes(), "Saved CSV differs from raw measurements")
    rows = list(csv.DictReader(io.StringIO(summary.decode())))
    requests = sum(int(r["requests"]) for r in rows)
    tokens = sum(int(r["requests"]) * int(r["output_tokens"]) for r in rows)
    check(len(rows) == manifest["completed_conditions"], "Unexpected number of conditions")
    check(requests == manifest["timed_requests"], "Unexpected request count")
    check(tokens == manifest["output_tokens"], "Unexpected output token count")
    check(warmups == manifest["excluded_warmups"], "Unexpected warmup count")
    print(f"Verified {len(files)} files and {len(rows)} conditions. CSV matches byte for byte.")
    print(f"{requests:,} timed requests, {tokens:,} output tokens, {warmups:,} excluded warmups.")


if __name__ == "__main__":
    main()
