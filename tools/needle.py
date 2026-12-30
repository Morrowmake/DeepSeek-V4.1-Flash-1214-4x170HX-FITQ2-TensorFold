"""Check retrieval of a fresh eight-digit code at a chosen depth in a long prompt."""
import argparse
import os
import re
import secrets
import time
from pathlib import Path

from client import chat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=16384, help="Context budget including template and answer")
    parser.add_argument("--depth", type=float, default=0.5, help="Position between 0 and 1")
    parser.add_argument("--model-dir", default=os.getenv("MODEL_DIR"))
    args = parser.parse_args()
    if not 1024 <= args.tokens <= 1048576 or not 0 <= args.depth <= 1 or not args.model_dir:
        parser.error("Supply MODEL_DIR, 1024–1048576 tokens and depth in [0, 1]")
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(Path(args.model_dir) / "tokenizer.json"))
    if not hasattr(tokenizer, "encode") and hasattr(tokenizer, "compile"):
        tokenizer = tokenizer.compile()
    code = str(10000000 + secrets.randbelow(90000000))
    header = f"Archive {secrets.token_hex(8)}. Read the records and answer the final question.\n"
    needle = f"\nThe copper observatory access code is {code}.\n"
    question = "\nWhat is the copper observatory access code? Return the eight digits only."
    filler = "The river gauge was inspected at noon. The team logged a stable water level and closed the station.\n"
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False).ids
    count = args.tokens - 128 - len(encode(header + needle + question))
    ids = encode(filler)
    buffer = (ids * (1 + count // len(ids)))[:count]
    at = round(count * args.depth)
    prompt = header + tokenizer.decode(buffer[:at]) + needle + tokenizer.decode(buffer[at:]) + question
    start = time.perf_counter()
    message, usage = chat(prompt, 32)
    elapsed = time.perf_counter() - start
    actual = usage["prompt_tokens"]
    if not args.tokens - 256 <= actual <= args.tokens - 32:
        raise SystemExit(f"Unexpected prompt size {actual} for budget {args.tokens}")
    if re.findall(r"(?<!\d)\d{8}(?!\d)", message.get("content") or "") != [code]:
        raise SystemExit(f"Retrieval failed at {actual} prompt tokens")
    print(f"[measured] PASS · {actual:,} prompt tokens · depth {args.depth:.1%} · {elapsed:.2f} s")


if __name__ == "__main__":
    main()
