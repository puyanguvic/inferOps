"""Construct vLLM invocations without shell interpolation."""
from __future__ import annotations

import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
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
    pin = config.model.vllm_version
    if pin is not None and Version(ver) != Version(pin):
        raise ValueError(f"vLLM {ver} differs from pinned {pin}. Check model.vllm_version "
                         "or run inferops install with the service stopped.")
    return ver


def install_command(config: Config, upgrade: bool = False) -> list[str]:
    uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
    if not Path(uv).is_file():
        raise ValueError("uv is missing; install it from https://docs.astral.sh/uv/")
    args = [uv, "pip", "install", "--python", sys.executable, "--torch-backend=auto"]
    if upgrade:
        args.append("--upgrade")
    if config.model.nightly:
        index = config.model.nightly_commit or "nightly"
        args += ["--extra-index-url", f"https://wheels.vllm.ai/{index}", "--prerelease", "allow"]
    pin = config.model.vllm_version
    requirement = f"vllm=={Version(pin)}" if pin else f"vllm>={config.model.minimum_vllm}"
    return args + [requirement, "huggingface_hub"]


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


def header_paths() -> tuple[Path, Path]:
    include = Path(sysconfig.get_path("include"))
    return include, Path(sys.prefix) / "inferops-build/usr/include" / include.name


def ensure_python_headers() -> None:
    """Triton compiles C extensions even when vLLM comes from a wheel."""
    include, local = header_paths()
    if any((directory / "Python.h").is_file() for directory in (include, local)):
        return
    if (include.parent == Path("/usr/include") and include.name.startswith("python")
            and shutil.which("apt-get") and shutil.which("dpkg-deb")):
        package = f"lib{include.name}-dev"
        print(f"Extracting {package} inside the virtual environment for Triton.")
        with tempfile.TemporaryDirectory() as work:
            subprocess.run(["apt-get", "download", package], cwd=work, check=True)
            archive, = Path(work).glob(f"{package}_*.deb")
            subprocess.run(["dpkg-deb", "--extract", str(archive),
                            str(Path(sys.prefix) / "inferops-build")], check=True)
    if not (local / "Python.h").is_file():
        raise ValueError(f"Missing {include}/Python.h. Install this Python's development headers.")


def runtime_env(config: Config, path: Path) -> dict[str, str]:
    env = os.environ.copy()
    # systemd invokes Python directly without activating the venv. FlashInfer
    # looks up ninja by name and still needs the host's nvcc and C++ compiler.
    bin_dir = str(Path(sys.executable).parent)
    search = env.get("PATH") or os.defpath
    # A user manager started at boot may lack the interactive CUDA PATH.
    cuda_bin = Path(env.get("CUDA_HOME") or "/usr/local/cuda") / "bin"
    if not shutil.which("nvcc", path=search) and (cuda_bin / "nvcc").is_file():
        search += os.pathsep + str(cuda_bin)
    if search.split(os.pathsep, 1)[0] != bin_dir:
        search = bin_dir + os.pathsep + search
    env["PATH"] = search
    include, local = header_paths()
    if not (include / "Python.h").is_file() and (local / "Python.h").is_file():
        # Debian's pyconfig.h includes an architecture-specific header.
        paths = [str(local), str(local.parent)]
        if env.get("CPATH"):
            paths.append(env["CPATH"])
        env["CPATH"] = os.pathsep.join(paths)
    # Pass the local key via the environment to the top-level vLLM process.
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
