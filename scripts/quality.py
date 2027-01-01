"""Small untimed exact-answer check for the two serving modes."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import Request, urlopen
from uuid import uuid4

from benchmark import MODEL

INSTRUCTION = "Reply with only the answer, without explanation, quotes or final punctuation.\n"
CASES = [
    ("math", "What is 38 + 47?", "85"),
    ("math", "Compute 144 divided by 12.", "12"),
    ("math", "What is 17 times 9?", "153"),
    ("math", "What is 15 percent of 240?", "36"),
    ("math", "A bag has 13 red and 8 blue marbles. I remove 5 blue. How many remain?", "16"),
    ("math", "A train goes 90 km in 2 hours. Its average speed in km/h as a number?", "45"),
    ("code", "What does Python print? print([5, 8, 13, 21][-2])", "13"),
    ("code", "What does Python print? print(len(set([2, 5, 2, 4, 4])))", "3"),
    ("code", "What does Python print? print('planet'[1:4])", "lan"),
    ("code", "What does Python print? print(29 % 6)", "5"),
    ("code", "What does Python print? print(sum(range(1, 6)))", "15"),
    ("code", "What does Python print? print('ab' * 3)", "ababab"),
    ("lookup", "Crates A, B, C weigh 7, 12, 9 kg respectively. Which letter is heaviest?", "B"),
    ("lookup", "Orders are 501:oak, 502:ash, 503:elm. Give the wood for order 502.", "ash"),
    ("lookup", "Ivy came before Sam. Ray came before Ivy. Who came first?", "Ray"),
    ("lookup", "Marta has key 27. Lee has key 41. Whose key number is 41?", "Lee"),
    ("lookup", "Red is north, blue is west, yellow is south. Which color is west?", "blue"),
    ("lookup", "Sorted array [1, 3, 7, 9, 14, 21]. What is the zero-based index of 9?", "3"),
    ("text", "Convert mixedCase to all uppercase.", "MIXEDCASE"),
    ("text", "Replace the hyphen in blue-green with an underscore.", "blue_green"),
    ("text", "What is the last word of 'the tall pine'?", "pine"),
    ("text", "Join the strings north and west without a space.", "northwest"),
    ("text", "Reverse the letters in the word lamp.", "pmal"),
    ("text", "Remove every digit from a4b9c2.", "abc"),
]


def check(base: str, task: str, question: str, expected: str) -> dict:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": INSTRUCTION + question}],
        "temperature": 0,
        "max_tokens": 32,
        "cache_salt": uuid4().hex,
    }
    request = Request(
        base + "/v1/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=120) as response:
        result = json.load(response)
    choice = result["choices"][0]
    answer = choice["message"]["content"].strip()
    if result["model"] != MODEL or not answer or choice["finish_reason"] not in ("stop", "length"):
        raise RuntimeError("Invalid answer or model")
    return {
        "task": task, "question": question, "expected": expected, "answer": answer,
        "finish_reason": choice["finish_reason"], "match": answer == expected,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--mode", choices=["bf16", "fp8"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    base = args.base_url.rstrip("/")
    with urlopen(base + "/version", timeout=10) as response:
        version = json.load(response)["version"]
    answers = [check(base, *case) for case in CASES]
    report = {
        "mode": args.mode, "model": MODEL, "vllm_version": version,
        "recorded_at": datetime.now(UTC).isoformat(), "instruction": INSTRUCTION,
        "temperature": 0, "max_tokens": 32, "answers": answers,
    }
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(f"{args.mode} exact answers: {sum(r['match'] for r in answers)}/{len(answers)}")


if __name__ == "__main__":
    main()
