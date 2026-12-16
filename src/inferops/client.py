"""Local OpenAI-compatible API probes and streaming benchmark."""
from __future__ import annotations

import json
import math
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from urllib.request import ProxyHandler, Request, build_opener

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
        if not isinstance(models, dict) or not isinstance(models.get("data"), list):
            return False, "invalid /v1/models response"
        ids = [item.get("id") for item in models["data"] if isinstance(item, dict)]
        if config.model.served_name not in ids:
            return False, f"unexpected served models: {ids}"
        return True, f"ready ({config.model.served_name})"
    except (OSError, ValueError, HTTPException) as exc:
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


def chat_options(config: Config) -> dict:
    if config.model.reasoning_parser == "qwen4":
        return {"reasoning_effort": "none"}
    if config.model.reasoning_parser == "qwen3":
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return {}


def chat(config: Config, key: str, prompt: str, max_tokens: int = 256) -> dict:
    return {"model": config.model.served_name, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, **chat_options(config)}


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
            if not isinstance(event, dict) or not isinstance(event.get("choices", []), list):
                raise HTTPException("Invalid streaming response")
            if "error" in event:
                raise ValueError("Server reported an error in the stream")
            if event.get("usage") is not None:
                usage = event["usage"]
            for choice in event.get("choices", []):
                if not isinstance(choice, dict) or not isinstance(choice.get("delta", {}), dict):
                    raise HTTPException("Invalid streaming choice")
                delta = choice.get("delta", {})
                if any(delta.get(k) for k in ("content", "reasoning_content", "reasoning", "tool_calls")):
                    last = time.perf_counter()
                    if first is None:
                        first = last
    elapsed = time.perf_counter() - started
    if not completed:
        raise ValueError("Incomplete SSE stream (missing [DONE]); check server logs")
    if not isinstance(usage, dict) or type(usage.get("completion_tokens")) is not int:
        raise ValueError("Server did not return token usage; cannot compute token throughput")
    count = usage["completion_tokens"]
    if count <= 0 or first is None:
        raise ValueError("Stream had no generated output")
    # Stream chunks need not equal single tokens. Label TPOT as an estimate.
    return {"ttft_s": first - started,
            "e2e_s": elapsed, "completion_tokens": count,
            "output_tokens_per_s": count / elapsed,
            "estimated_tpot_s": None if count <= 1 or last == first
            else (last - first) / (count - 1)}


def benchmark(config: Config, key: str, prompt: str, max_tokens: int, requests: int,
              warmup: int = 1, concurrency: int = 1) -> dict:
    if not 1 <= concurrency <= requests:
        raise ValueError("concurrency must be between 1 and the number of requests")
    for _ in range(warmup):
        benchmark_once(config, key, prompt, max_tokens)

    def measure(index: int) -> dict:
        try:
            return benchmark_once(config, key, prompt, max_tokens)
        except (OSError, ValueError, HTTPException) as exc:
            # Do not copy HTTP response bodies into a benchmark report.
            return {"request": index, "error": str(exc)}

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(measure, range(1, requests + 1)))
    elapsed = time.perf_counter() - started
    rows = [r for r in results if "error" not in r]
    errors = [r for r in results if "error" in r]
    summary = {"mean": {}, "p50": {}, "p95": {}}
    for field in rows[0] if rows else ():
        values = sorted(r[field] for r in rows if r[field] is not None)
        summary["mean"][field] = statistics.mean(values) if values else None
        for name, quantile in (("p50", .50), ("p95", .95)):
            rank = math.ceil(len(values) * quantile)
            summary[name][field] = values[rank - 1] if values else None
    return {"requests": requests, "warmup": warmup, "sequential": concurrency == 1,
            "concurrency": concurrency, "succeeded": len(rows), "failed": len(errors),
            "elapsed_s": elapsed, "requests_per_s": len(rows) / elapsed,
            "aggregate_output_tokens_per_s": sum(r["completion_tokens"] for r in rows) / elapsed,
            **summary, "samples": rows, "errors": errors}
