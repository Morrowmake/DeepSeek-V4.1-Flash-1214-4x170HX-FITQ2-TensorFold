"""Minimal OpenAI chat client shared by the command-line checks."""
import json
import os
import time
import urllib.error
import urllib.request

BASE = os.getenv("BASE_URL", "http://127.0.0.1:8000/v1").rstrip("/")
MODEL = os.getenv("SERVED_NAME", "deepseek-v4.1-flash")


def request(url, payload=None, timeout=900):
    headers = {"Content-Type": "application/json"}
    key = os.getenv("API_KEY")
    if key:
        headers["Authorization"] = "Bearer " + key
    data = json.dumps(payload).encode() if payload is not None else None
    try:
        return urllib.request.urlopen(urllib.request.Request(url, data, headers), timeout=timeout)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code} {e.read(512).decode(errors='replace')}") from e


def chat(prompt, limit=64, *, thinking=False, temperature=0, **kwargs):
    body = dict(model=MODEL, messages=[dict(role="user", content=prompt)], max_tokens=limit,
                temperature=temperature, chat_template_kwargs={"enable_thinking": thinking}, **kwargs)
    with request(BASE + "/chat/completions", body) as response:
        data = json.load(response)
    if data.get("error") or not data.get("choices"):
        raise ValueError("Missing chat completion")
    return data["choices"][0]["message"], data.get("usage", {})


def stream(prompt, limit):
    body = dict(model=MODEL, messages=[dict(role="user", content=prompt)], max_tokens=limit,
                temperature=0, stream=True, stream_options={"include_usage": True},
                chat_template_kwargs={"enable_thinking": False})
    start = time.perf_counter()
    first = last = None
    parts, usage, done = [], {}, False
    with request(BASE + "/chat/completions", body) as response:
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            value = raw[5:].strip()
            if value == b"[DONE]":
                done = True
                break
            event = json.loads(value)
            if event.get("error"):
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                text = choice.get("delta", {}).get("content")
                if text:
                    last = time.perf_counter()
                    if first is None:
                        first = last
                    parts.append(text)
    if not done or not "".join(parts).strip():
        raise ValueError("Empty or interrupted event stream")
    return start, first, last, usage
