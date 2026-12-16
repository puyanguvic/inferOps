"""Command line entry point; no vLLM import is needed for management commands."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from urllib.error import HTTPError

from . import __version__, client, doctor, engine, service
from .config import PROFILES, default_path, initialize, key_path, load_config, read_key


def positive(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="inferops", description="Deploy and operate vLLM on NVIDIA GPU servers")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("--config", type=Path, default=default_path(), help="local YAML configuration")
    commands = p.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="create private configuration and API key")
    init.add_argument("--profile", choices=PROFILES, default="qwen4")
    init.add_argument("--lan", action="store_true", help="bind all IPv4 interfaces (trusted networks only)")
    ins = commands.add_parser("install", help="install vLLM and model download tools in the current venv")
    ins.add_argument("--upgrade", action="store_true")
    ins.add_argument("--dry-run", action="store_true")
    commands.add_parser("doctor", help="inspect NVIDIA GPU, systemd, memory and disk")
    commands.add_parser("pull", help="download configured HF model")
    commands.add_parser("command", help="print generated vLLM command without secrets")
    commands.add_parser("run", help="run vLLM in the foreground")
    for name in ("start", "restart"):
        sub = commands.add_parser(name, help=f"{name} the systemd user service")
        sub.add_argument("--wait", action="store_true", help="wait until the API is ready")
    commands.add_parser("stop", help="stop the user service")
    commands.add_parser("status", help="check systemd and API status")
    commands.add_parser("enable", help="enable startup for the systemd user")
    commands.add_parser("disable", help="disable automatic startup (does not stop service)")
    log = commands.add_parser("logs", help="view systemd journal")
    log.add_argument("-f", "--follow", action="store_true")
    log.add_argument("-n", "--lines", type=positive, default=100)
    commands.add_parser("key", help="print API key intentionally (keep it secret)")
    commands.add_parser("health", help="check /health and authenticated /v1/models")
    smoke = commands.add_parser("test", help="test an actual chat completion")
    smoke.add_argument("--prompt", default="In one sentence, introduce yourself.")
    smoke.add_argument("--max-tokens", type=positive, default=128)
    bench = commands.add_parser("benchmark", help="sequential streaming benchmark (TTFT, throughput, TPOT)")
    bench.add_argument("--prompt", default="Write an explanation of the Transformer architecture.")
    bench.add_argument("--max-tokens", type=positive, default=256)
    bench.add_argument("--requests", type=positive, default=5)
    bench.add_argument("--no-warmup", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    path = args.config.expanduser().absolute()
    cmd = args.command
    try:
        if cmd == "init":
            cfg = initialize(path, args.profile, args.lan)
            print(f"Created {path}\nAPI key: {key_path(path)}\nModel: {cfg.model.id}")
            if args.lan:
                print("WARNING: restrict access with firewall/VPN; vLLM key does not protect every endpoint.",
                      file=sys.stderr)
            return 0
        if cmd == "doctor":
            cache = Path(os.environ.get("HF_HUB_CACHE", os.environ.get("HF_HOME",
                         str(Path.home() / ".cache/huggingface")))).expanduser().absolute()
            print(json.dumps(doctor.report(cache), indent=2))
            return 0
        if cmd == "stop":
            service.ctl("stop", service.UNIT)
            return 0
        if cmd == "disable":
            service.ctl("disable", service.UNIT)
            return 0
        if cmd == "logs":
            service.logs(args.follow, args.lines)
            return 0
        if cmd == "key":
            print(read_key(path))
            return 0
        cfg = load_config(path)
        if cmd == "command":
            print(shlex.join(engine.serve_args(cfg)))
        elif cmd == "install":
            command = engine.install_command(cfg, args.upgrade)
            if args.dry_run:
                print(shlex.join(command))
                return 0
            if sys.prefix == sys.base_prefix:
                raise ValueError("Refusing to install vLLM into system Python; use scripts/install.sh")
            # Don't replace active model binaries from under the managed process.
            try:
                current = service.state()
            except (OSError, ValueError):
                current = None
            if current in {"active", "activating", "reloading", "deactivating"}:
                raise ValueError("Stop inferops before installing or upgrading vLLM")
            subprocess.run(command, check=True)
            print(f"Installed vLLM {engine.check_version(cfg)}")
        elif cmd == "pull":
            engine.pull(cfg)
        elif cmd == "run":
            engine.run(cfg, path)
        elif cmd in {"start", "restart", "enable"}:
            engine.check_version(cfg)
            engine.executable("vllm")
            key = read_key(path)
            if cmd == "enable":
                service.enable(path)
                print("Enabled. For boot without login: sudo loginctl enable-linger \"$USER\"")
            else:
                service.start(path, restart=cmd == "restart")
                print(f"Service launched. Check 'inferops status' or 'inferops logs -f'.")
                if args.wait:
                    client.wait_ready(cfg, key, alive=lambda: service.state() in {"active", "activating"})
                    print(f"API ready: {cfg.base_url}/v1")
        elif cmd in {"status", "health"}:
            if cmd == "status":
                try:
                    print("Systemd:", service.state())
                except (OSError, ValueError) as exc:
                    print(f"Systemd unavailable: {exc}")
            ready, reason = client.readiness(cfg, read_key(path))
            print(f"API: {reason}")
            return 0 if ready else 1
        elif cmd == "test":
            with client.request(cfg, read_key(path), "/v1/chat/completions",
                                client.chat(cfg, read_key(path), args.prompt, args.max_tokens),
                                timeout=300) as response:
                result = json.load(response)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            if not result.get("choices"):
                return 1
        elif cmd == "benchmark":
            print(json.dumps(client.benchmark(cfg, read_key(path), args.prompt, args.max_tokens,
                                             args.requests, int(not args.no_warmup)), indent=2))
        return 0
    except KeyboardInterrupt:
        return 130
    except HTTPError as exc:
        print(f"HTTP {exc.code}: {exc.read(4096).decode(errors='replace')}", file=sys.stderr)
        return 1
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
