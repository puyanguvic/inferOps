"""Construct vLLM invocations without shell interpolation."""
from __future__ import annotations

import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from packaging.version import Version

from .config import Config, read_key


def executable(name: str) -> str:
    # Always use the binaries belonging to the current virtual environment.
    target = Path(sys.executable).parent / name
    if not target.is_file() or not os.access(target, os.X_OK):
        raise ValueError(f"{name} is not installed in {target.parent}; run inferops install")
    return str(target)


def check_version(config: Config) -> str:
    try:
        ver = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        raise ValueError("vLLM is not installed; run inferops install") from None
    if Version(ver) < Version(config.model.minimum_vllm):
        raise ValueError(f"vLLM {ver} is too old for {config.model.id}; "
                         f"need >= {config.model.minimum_vllm}; run inferops install --upgrade")
    return ver


def install_command(config: Config, upgrade: bool = False) -> list[str]:
    uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
    if not Path(uv).is_file():
        raise ValueError("uv is missing; install it from https://docs.astral.sh/uv/")
    args = [uv, "pip", "install", "--python", sys.executable, "--torch-backend=auto"]
    if upgrade:
        args.append("--upgrade")
    if config.model.nightly:
        args += ["--extra-index-url", "https://wheels.vllm.ai/nightly", "--prerelease", "allow"]
    return args + [f"vllm>={config.model.minimum_vllm}", "huggingface_hub"]


def serve_args(config: Config, binary: str = "vllm") -> list[str]:
    m, e, s = config.model, config.engine, config.server
    args = [binary, "serve", m.id,
            "--served-model-name", m.served_name,
            "--host", s.host, "--port", str(s.port),
            "--dtype", e.dtype,
            "--tensor-parallel-size", str(e.tensor_parallel_size),
            "--gpu-memory-utilization", str(e.gpu_memory_utilization),
            "--max-model-len", str(e.max_model_len),
            "--max-num-seqs", str(e.max_num_seqs),
            "--kv-cache-dtype", e.kv_cache_dtype,
            "--enable-prefix-caching" if e.prefix_caching else "--no-enable-prefix-caching"]
    if m.revision:
        args += ["--revision", m.revision]
    if m.trust_remote_code:
        args += ["--trust-remote-code"]
    if m.reasoning_parser:
        args += ["--reasoning-parser", m.reasoning_parser]
    if m.tool_call_parser:
        args += ["--enable-auto-tool-choice", "--tool-call-parser", m.tool_call_parser]
    if e.language_model_only:
        args += ["--language-model-only"]
    if e.indexer_kv_dtype:
        args += ["--attention-config.indexer_kv_dtype", e.indexer_kv_dtype]
    if e.disable_flashinfer_autotune:
        args += ["--disable-flashinfer-autotune"]
    if e.mtp_tokens:
        args += ["--speculative-config", json.dumps({
            "method": "mtp", "num_speculative_tokens": e.mtp_tokens,
            "index_share_for_mtp_iteration": True,
        }, separators=(",", ":"))]
    return args


def runtime_env(config: Config, path: Path) -> dict[str, str]:
    env = os.environ.copy()
    # vLLM honors the key in the environment; never put the key in argv or logs.
    env["VLLM_API_KEY"] = read_key(path)
    env["VLLM_ENGINE_READY_TIMEOUT_S"] = str(config.server.readiness_timeout)
    if config.model.reasoning_parser == "qwen4":
        env["VLLM_USE_RUST_FRONTEND"] = "1"
    return env


def run(config: Config, path: Path) -> None:
    check_version(config)
    args = serve_args(config, executable("vllm"))
    os.execve(args[0], args, runtime_env(config, path))


def pull(config: Config) -> None:
    args = [executable("hf"), "download", config.model.id]
    if config.model.revision:
        args += ["--revision", config.model.revision]
    subprocess.run(args, check=True)
