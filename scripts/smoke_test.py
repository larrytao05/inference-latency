import argparse
import json
from time import perf_counter
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    with urlopen(base + "/health", timeout=10) as health:
        if health.status != 200:
            raise RuntimeError(f"Health check returned {health.status}")
    with urlopen(base + "/v1/models", timeout=10) as response:
        if args.model not in {item["id"] for item in json.load(response)["data"]}:
            raise RuntimeError(f"Model is unavailable: {args.model}")

    request = Request(
        base + "/v1/chat/completions",
        data=json.dumps({
            "model": args.model,
            "messages": [{"role": "user", "content": "What is the capital of France?"}],
            "temperature": 0,
            "max_tokens": 32,
            "stream": True,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )

    start = perf_counter()
    first = None
    with urlopen(request, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                end = perf_counter()
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            choices = event.get("choices", [])
            content = choices[0]["delta"].get("content") if choices else None
            if content:
                if first is None:
                    first = perf_counter()
                print(content, end="", flush=True)
        else:
            raise RuntimeError("Stream ended before [DONE]")

    if first is None:
        raise RuntimeError("No text received")
    print(f"\nFirst content: {(first - start) * 1000:.1f} ms")
    print(f"Stream complete: {(end - start) * 1000:.1f} ms")


if __name__ == "__main__":
    main()
