"""Local OpenAI-compatible API probes and streaming benchmark."""
from __future__ import annotations

import json
import statistics
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, ProxyHandler

from .config import Config

# Do not send local API keys through an ambient HTTP proxy.
OPENER = build_opener(ProxyHandler({}))


def request(config: Config, key: str, route: str, body: dict | None = None,
            timeout: float = 15):
    payload = None if body is None else json.dumps(body).encode()
    req = Request(config.base_url + route, data=payload,
                  headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    return OPENER.open(req, timeout=timeout)


def readiness(config: Config, key: str) -> tuple[bool, str]:
    try:
        with request(config, key, "/health", timeout=3) as response:
            if response.status != 200:
                return False, f"health returned HTTP {response.status}"
        with request(config, key, "/v1/models", timeout=3) as response:
            models = json.load(response)
        ids = [item.get("id") for item in models.get("data", [])]
        if config.model.served_name not in ids:
            return False, f"unexpected served models: {ids}"
        return True, f"ready ({config.model.served_name})"
    except (OSError, ValueError, HTTPError, URLError) as exc:
        return False, str(exc)


def wait_ready(config: Config, key: str, alive=None) -> None:
    deadline = time.monotonic() + config.server.readiness_timeout
    last_error = "not ready"
    while time.monotonic() < deadline:
        ready, last_error = readiness(config, key)
        if ready:
            return
        if alive is not None and not alive():
            raise ValueError("Service stopped before becoming ready; inspect inferops logs")
        time.sleep(3)
    raise ValueError(f"API not ready after {config.server.readiness_timeout}s: {last_error}; "
                     "inspect inferops logs")


def chat(config: Config, key: str, prompt: str, max_tokens: int = 256) -> dict:
    body = {"model": config.model.served_name, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens}
    if config.model.reasoning_parser == "qwen4":
        body["reasoning_effort"] = "none"
    elif config.model.reasoning_parser == "qwen3":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    return body


def benchmark_once(config: Config, key: str, prompt: str, max_tokens: int) -> dict:
    body = chat(config, key, prompt, max_tokens)
    body.update(stream=True, stream_options={"include_usage": True})
    started = time.perf_counter()
    first, last, usage = None, None, None
    completed = False
    with request(config, key, "/v1/chat/completions", body, timeout=300) as response:
        for line in response:
            line = line.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                completed = True
                break
            event = json.loads(payload)
            if "error" in event:
                raise ValueError(f"stream returned an error: {event['error']}")
            if event.get("usage") is not None:
                usage = event["usage"]
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    last = time.perf_counter()
                    if first is None:
                        first = last
    elapsed = time.perf_counter() - started
    if not completed:
        raise ValueError("Incomplete SSE stream (missing [DONE]); check server logs")
    if not usage or "completion_tokens" not in usage:
        raise ValueError("Server did not return token usage; cannot compute token throughput")
    count = usage["completion_tokens"]
    # Stream chunks need not equal single tokens. Label TPOT as an estimate.
    return {"ttft_s": None if first is None else first - started,
            "e2e_s": elapsed, "completion_tokens": count,
            "output_tokens_per_s": count / elapsed,
            "estimated_tpot_s": None if first is None or last is None or count <= 1 or last == first
            else (last - first) / (count - 1)}


def benchmark(config: Config, key: str, prompt: str, max_tokens: int, requests: int,
              warmup: int = 1) -> dict:
    for _ in range(warmup):
        benchmark_once(config, key, prompt, max_tokens)
    rows = [benchmark_once(config, key, prompt, max_tokens) for _ in range(requests)]
    return {"requests": requests, "warmup": warmup, "sequential": True,
            "mean": {field: statistics.mean([row[field] for row in rows if row[field] is not None])
                     if any(row[field] is not None for row in rows) else None
                     for field in rows[0]}, "samples": rows}
