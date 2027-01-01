"""Offline checks for validation and measurements. No GPU or server required."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import benchmark
import quality
import server_metrics
from summarize import summarize
from workloads import COPY_PASSAGE, EDIT_EXPECTED, validate_text


def event(payload: dict) -> bytes:
    return b"data: " + json.dumps(payload).encode() + b"\n\n"


class StreamingTest(unittest.TestCase):
    def test_role_chunk_is_ignored_and_done_marks_end(self):
        body = (
            event({"choices": [{"delta": {"role": "assistant"}}]})
            + event({"choices": [{"delta": {"content": "one"}}]})
            + event({"choices": [{"delta": {"content": " two three"}}]})
            + event({"usage": {"prompt_tokens": 4, "completion_tokens": 3}})
            + b"data: [DONE]\n"
        )
        with (
            patch.object(benchmark, "urlopen", return_value=io.BytesIO(body)),
            patch.object(benchmark, "perf_counter", side_effect=range(10)),
        ):
            sample = benchmark.stream_request("http://localhost", "explain", 3)
        self.assertEqual(sample.text_fragments, 2)
        self.assertEqual(sample.first_text_ms, 3000)
        self.assertEqual(sample.max_text_gap_ms, 2000)
        self.assertEqual(sample.per_output_token_ms, 1000)
        self.assertEqual(sample.end_to_end_ms, 9000)

    def test_rejects_truncated_or_cached_output(self):
        text = event({"choices": [{"delta": {"content": "ok"}}]})
        cached = {"prompt_tokens_details": {"cached_tokens": 8}, "completion_tokens": 2}
        for stream, message in [
            (text, "before"),
            (text + b"data: [DONE]\n", "usage"),
            (text + event({"usage": cached}) + b"data: [DONE]\n", "cached"),
            (text + event({"usage": {"completion_tokens": 1}}) + b"data: [DONE]\n", "count"),
        ]:
            with (
                self.subTest(message=message),
                patch.object(benchmark, "urlopen", return_value=io.BytesIO(stream)),
                self.assertRaisesRegex(RuntimeError, message),
            ):
                benchmark.stream_request("http://localhost", "explain", 2)

    def test_copy_and_both_requested_edits(self):
        validate_text("copy", COPY_PASSAGE[:120])
        validate_text("edit", "```python\n" + EDIT_EXPECTED.split("if subtotal")[0])
        for name, bad in [
            ("copy", COPY_PASSAGE[:118] + "xy"),
            ("edit", EDIT_EXPECTED.replace("0.08", "0.05")),
            ("edit", EDIT_EXPECTED.replace("subtotal", "total")),
            ("edit", EDIT_EXPECTED[:18]),
        ]:
            with self.subTest(name=name), self.assertRaises(RuntimeError):
                validate_text(name, bad)

    def test_thresholds_are_inclusive(self):
        self.assertTrue(benchmark.Sample(65, 64, 250, 50, 2000, 64, 100).meets_limits())
        for timings in [(251, 50, 2000), (250, 51, 2000), (250, 50, 2001)]:
            self.assertFalse(benchmark.Sample(65, 64, *timings, 64, 100).meets_limits())


class QualityTest(unittest.TestCase):
    def test_scoring_is_case_sensitive_and_trims_outer_whitespace(self):
        for text, expected in [("  Ray\n", True), ("ray", False), ("Ray.", False)]:
            result = {
                "model": benchmark.MODEL,
                "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            }
            with patch.object(quality, "urlopen", return_value=io.BytesIO(json.dumps(result).encode())):
                row = quality.check("http://localhost", "lookup", "Who?", "Ray")
            self.assertEqual(row["match"], expected)

    def test_invalid_or_missing_answer_fails(self):
        for model, text in [(benchmark.MODEL, "  "), ("other", "Ray")]:
            result = {"model": model, "choices": [{"message": {"content": text}, "finish_reason": "stop"}]}
            with (
                patch.object(quality, "urlopen", return_value=io.BytesIO(json.dumps(result).encode())),
                self.assertRaises(RuntimeError),
            ):
                quality.check("http://localhost", "lookup", "Who?", "Ray")


class MetricsTest(unittest.TestCase):
    def test_server_delta_and_interference(self):
        before = {"generation_tokens_total": 100.0, "prefix_cache_hits_total": 0.0}
        data = (
            b'# HELP ignore\n'
            b'vllm:generation_tokens_total{engine="0"} 116.0\n'
            b'vllm:prefix_cache_hits_total{engine="0"} 0.0\n'
        )
        with patch.object(server_metrics, "urlopen", return_value=io.BytesIO(data)):
            self.assertEqual(server_metrics.measure_counters("", before, 16)["generation_tokens_total"], 16)
        for extra, hits in [(1, 0), (0, 1)]:
            after = {"generation_tokens_total": 116 + extra, "prefix_cache_hits_total": hits}
            with (
                patch.object(server_metrics, "read_counters", return_value=after),
                self.assertRaises(RuntimeError),
            ):
                server_metrics.measure_counters("", before, 16)

    def test_rates_use_total_elapsed_and_total_drafts(self):
        def run(seconds: float, first: int, drafted: int) -> dict:
            sample = benchmark.Sample(65, 64, first, 10, 900, 64, 23)
            return {
                "samples": [vars(sample)], "concurrency": 1, "seconds": seconds,
                "server_counters": {
                    "generation_tokens_total": 64, "prompt_tokens_total": 65,
                    "prefix_cache_hits_total": 0, "spec_decode_num_draft_tokens_total": drafted,
                    "spec_decode_num_accepted_tokens_total": 4,
                },
            }

        data = {
            "output_tokens": 64, "goodput_limits_ms": benchmark.LIMITS_MS,
            "runs": [run(1, 50, 4), run(3, 300, 12)],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.json"
            path.write_text(json.dumps(data))
            row, = summarize(path)
        self.assertEqual(row["output_tok_s"], 32)
        self.assertEqual(row["pass_count"], 1)
        self.assertEqual(row["goodput_req_s"], 0.25)
        self.assertEqual(row["acceptance_pct"], 50)


if __name__ == "__main__":
    unittest.main()
