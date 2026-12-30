"""Measure client-observed chat throughput. Includes transport and scheduling time."""
import argparse
import secrets
import statistics
import threading
from concurrent.futures import ThreadPoolExecutor

from client import stream


def measure(users, lines, limit):
    ready = threading.Barrier(users, timeout=30)

    def run(_):
        prefix = secrets.token_hex(10) + "\n"
        data = "A survey team recorded a clear sky, a light breeze and an unchanged river level.\n" * lines
        prompt = prefix + data + "Write a detailed 1000-item numbered checklist for a similar survey."
        ready.wait()
        start, first, last, usage = stream(prompt, limit)
        p, c = usage["prompt_tokens"], usage["completion_tokens"]
        if p <= 0 or c <= 1 or not start < first < last:
            raise ValueError("Missing usage or insufficient streaming events to measure decode")
        return start, first, last, p, c

    with ThreadPoolExecutor(max_workers=users) as pool:
        rows = list(pool.map(run, range(users)))
    starts, firsts, lasts, prompts, outputs = zip(*rows)
    ttft = statistics.median(b - a for a, b in zip(starts, firsts))
    prefill = sum(prompts) / (max(firsts) - min(starts))
    decode = (sum(outputs) - users) / (max(lasts) - min(firsts))
    print(f"{users:5d} {sum(prompts):10d} {sum(outputs):10d} {ttft:9.3f} {prefill:12.2f} {decode:12.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--lines", type=int, default=192, help="Filler lines per request")
    parser.add_argument("--tokens", type=int, default=256, help="Maximum generated tokens per request")
    args = parser.parse_args()
    if any(not 1 <= n <= 16 for n in args.users) or args.lines < 1 or args.tokens < 2:
        parser.error("Use 1–16 users, positive lines and at least two generated tokens")
    print("[measured] Total prompt and output tokens, median time to first token in seconds")
    print("[calculated] Aggregate approximate prefill and decode rates in tokens/s")
    print("users     prompt     output    TTFT_s      prefill       decode")
    for users in args.users:
        measure(users, args.lines, args.tokens)


if __name__ == "__main__":
    main()
