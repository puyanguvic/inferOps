"""Read the local vLLM Prometheus endpoint. No monitoring service is required."""
from __future__ import annotations

import math
from collections import defaultdict

from prometheus_client.parser import text_string_to_metric_families

from . import client, doctor
from .config import Config


def summarize(text: str, model: str) -> dict:
    values = defaultdict(list)
    finished = defaultdict(int)
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if not sample.name.startswith("vllm:") or sample.labels.get("model_name", model) != model:
                continue
            if not math.isfinite(sample.value):
                continue
            name = sample.name.removeprefix("vllm:")
            values[name].append(sample.value)
            if name == "request_success_total":
                finished[sample.labels.get("finished_reason", "unknown")] += int(sample.value)

    def total(name: str) -> int | None:
        return int(sum(values[name])) if name in values else None

    def mean_ms(histogram: str) -> float | None:
        count = total(histogram + "_count")
        if count and histogram + "_sum" in values:
            return round(1000 * sum(values[histogram + "_sum"]) / count, 3)
        return None

    if not any(name in values for name in ("num_requests_running", "prompt_tokens_total",
                                            "request_success_total", "generation_tokens_total")):
        raise ValueError(f"No recognized vLLM metrics for {model}")
    queries = total("prefix_cache_queries_total")
    hits = total("prefix_cache_hits_total")
    cache = values.get("kv_cache_usage_perc") or values.get("gpu_cache_usage_perc")
    return {
        "model": model,
        "running": total("num_requests_running"),
        "waiting": total("num_requests_waiting"),
        "max_kv_cache_used_pct": round(100 * max(cache), 2) if cache else None,
        "finished_by_reason": dict(finished),
        "preemptions_total": total("num_preemptions_total"),
        "prompt_tokens_total": total("prompt_tokens_total"),
        "generation_tokens_total": total("generation_tokens_total"),
        "prefix_cache_hit_pct": round(100 * hits / queries, 2) if queries and hits is not None else None,
        "mean_queue_ms": mean_ms("request_queue_time_seconds"),
        "mean_ttft_ms": mean_ms("time_to_first_token_seconds"),
    }


def report(config: Config, key: str) -> dict:
    with client.request(config, key, "/metrics", timeout=5) as response:
        snapshot = summarize(response.read().decode(), config.model.served_name)
    return {**snapshot, "host_memory_gib": doctor.memory_gib()}
