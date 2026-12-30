"""Check readiness, chat, streaming, reasoning and a harmless tool call. No tools are executed."""
import argparse
import json

from client import BASE, chat, request, stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--health-only", action="store_true")
    group.add_argument("--basic", action="store_true", help="Skip reasoning and tool tests")
    args = parser.parse_args()
    with request(BASE.removesuffix("/v1") + "/health", timeout=3) as health:
        if health.status != 200:
            raise SystemExit("Server is not ready")
    if args.health_only:
        return
    message, _ = chat("Reply with just the result of 17 plus 6.")
    if "23" not in (message.get("content") or ""):
        raise SystemExit("Chat returned the wrong sum")
    sampled_msg, _ = chat("Reply with the single word pong.", 16, temperature=0.7)
    if not (sampled_msg.get("content") or "").strip():
        raise SystemExit("Sampled chat returned empty content")
    stream("List three colours in alphabetical order.", 48)
    print("Health, chat and streaming passed")
    if args.basic:
        return
    message, _ = chat("What is 19 times 23? Give the product.", 1024, thinking=True)
    if not (message.get("reasoning_content") or message.get("reasoning")) or "437" not in (message.get("content") or ""):
        raise SystemExit("Missing reasoning or incorrect product")
    tool = {"type": "function", "function": {
        "name": "lookup_city", "description": "Find a city by name",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
    message, _ = chat("Call lookup_city for Sydney. Do not answer directly.", 256, tools=[tool])
    calls = message.get("tool_calls") or []
    if len(calls) != 1 or calls[0]["function"]["name"] != "lookup_city":
        raise SystemExit("Missing or unexpected tool call")
    if json.loads(calls[0]["function"]["arguments"]).get("city") != "Sydney":
        raise SystemExit("Incorrect tool arguments")
    print("Reasoning and tool call passed")


if __name__ == "__main__":
    main()
