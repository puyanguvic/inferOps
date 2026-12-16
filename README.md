# InferOps

**Hardware-aware LLM inference deployment and operations.**

[![CI](https://github.com/puyanguvic/inferOps/actions/workflows/ci.yml/badge.svg)](https://github.com/puyanguvic/inferOps/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

InferOps automates the deployment and lifecycle of vLLM inference services on
Linux GPU servers. Install the engine, configure a model, and expose an
OpenAI-compatible API through a single CLI.

Designed for NVIDIA GB10 / DGX Spark and extensible to other NVIDIA GPU servers.

## Quick start

Run on an NVIDIA Linux server as a non-root user with working GPU drivers:

```bash
git clone https://github.com/puyanguvic/inferOps.git
cd inferOps
bash scripts/install.sh
source .venv/bin/activate

inferops doctor
inferops pull
inferops start --wait
inferops test
```

The installer activates and reuses an existing project-local `.venv`, or creates
one if absent. It prepares vLLM, model configuration, and a private API key.
The default endpoint is `http://127.0.0.1:18000/v1`.

See the [deployment guide](docs/deployment.md) for hardware requirements,
nightly compatibility and remote access.

## Capabilities

| Area | Functionality |
| :--- | :--- |
| Deployment | Automated environment setup, hardware diagnostics, model download |
| Configuration | Validated YAML profiles, configurable memory and context limits |
| Serving | Native vLLM, OpenAI-compatible API, streaming and tool calling |
| Lifecycle | systemd user services, restart recovery, health and logs |
| Security | Generated API keys, non-root execution, loopback binding by default |
| Evaluation | Sequential streaming benchmark: TTFT, TPOT and output throughput |

## Model profiles

| Profile | Model | Target |
| :--- | :--- | :--- |
| `qwen4` (default) | [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | GB10, 128 GB unified memory |
| `qwen3` | [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | Smaller development workload |

Profiles define model, runtime, hardware-related and server settings.
The Qwen4 preset targets the official vLLM GB10 recipe; target-hardware
validation is still required.

## Architecture

```mermaid
flowchart LR
    CLI["InferOps CLI"] --> CFG["Model profile / YAML"]
    CLI --> SVC["systemd user service"]
    CFG --> SVC
    SVC --> ENG["vLLM engine"]
    APP["API client"] -->|"OpenAI API"| ENG
    ENG --> GPU["NVIDIA GPU"]
```

InferOps is a control layer, not a new inference engine. vLLM handles model
execution, scheduling, KV caching and HTTP serving.

## Operations

```bash
inferops status                  # Service and API readiness
inferops logs -f                 # Follow engine logs
inferops health                  # Verify the API
inferops benchmark --requests 5  # Streaming performance
inferops restart --wait          # Reload configuration
inferops stop                    # Stop the service
inferops enable                  # Enable automatic startup
```

Keep the API private by default. For remote access, use an SSH tunnel,
VPN or authenticated HTTPS gateway. See [Security](SECURITY.md).

## Documentation

- [Deployment](docs/deployment.md) — installation, profiles, GB10 tuning, remote API
- [Operations](docs/operations.md) — configuration, lifecycle and benchmarking
- [Development](CONTRIBUTING.md) — project structure, tests and contributions
- [Changelog](CHANGELOG.md)

## License

Released under the [MIT License](LICENSE).
