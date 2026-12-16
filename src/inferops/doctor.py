"""Collect deployment diagnostics without changing system state."""
from __future__ import annotations

import importlib.metadata
import platform
import shutil
import subprocess
from pathlib import Path


def command(args: list[str]) -> tuple[bool, str]:
    try:
        p = subprocess.run(args, timeout=15, text=True, capture_output=True, check=False)
        return p.returncode == 0, (p.stdout or p.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)


def memory_gib() -> dict[str, float]:
    try:
        mem_lines = Path("/proc/meminfo").read_text().splitlines()
        memory_kib = {line.split(":")[0]: int(line.split()[1]) for line in mem_lines
                      if line.startswith(("MemTotal:", "MemAvailable:"))}
    except (OSError, ValueError, IndexError):
        return {}
    return {name: round(kib / 1024**2, 2) for name, kib in memory_kib.items()}


def report(cache: Path) -> dict:
    gpu_ok, gpu = command(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap",
                           "--format=csv,noheader"])
    if not gpu_ok:
        # GB10 may not expose some NVML query fields; show general output.
        gpu_ok, gpu = command(["nvidia-smi"])
    try:
        vllm = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        vllm = None
    # Disk probe works before the cache directory exists.
    while not cache.exists() and cache != cache.parent:
        cache = cache.parent
    sysd, _ = command(["systemctl", "--user", "show-environment"])
    return {"os": platform.platform(), "architecture": platform.machine(),
            "gpu_detected": gpu_ok, "gpu": gpu, "vllm_version": vllm,
            "uv": shutil.which("uv"), "systemd_user_available": sysd,
            "memory_gib": memory_gib(),
            "cache_disk_free_gib": round(shutil.disk_usage(cache).free / 1024**3, 2)}
