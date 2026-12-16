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

## OpenAI-compatible API

On the server, run the following commands in the activated environment.

```bash
export OPENAI_BASE_URL=http://127.0.0.1:18000/v1
export OPENAI_API_KEY="$(inferops key)"
```

For another computer, use the [HTTPS client settings](docs/deployment.md#openai-sdk)
with the LAN key and certificate. The same Python code works in either case.

```python
from openai import OpenAI

client = OpenAI()
response = client.responses.create(model="qwen4", input="Hello!", store=False)
print(response.output_text)
```

The gateway supports model listing, Responses, Chat Completions and legacy
text completions. All three generation routes support streaming.

## Capabilities

| Area | Functionality |
| :--- | :--- |
| Deployment | Automated environment setup, hardware diagnostics, model download |
| Configuration | Validated profiles, reversible model switching and optional version pins |
| Serving | Native vLLM, OpenAI-compatible API, streaming and tool calling |
| Lifecycle | systemd user services, boot or login startup, readiness checks and logs |
| Security | Generated API keys, non-root execution, loopback binding by default |
| Metrics | Live requests, host memory, KV cache, queue time and token counts |
| Evaluation | Streaming benchmarks with concurrency, p50/p95 latency and aggregate throughput |

## Model profiles

| Profile | Model | Target |
| :--- | :--- | :--- |
| `qwen4` (default) | [Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | GB10, 128 GB unified memory |
| `qwen3` | [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | Smaller development workload |

Profiles define model, runtime, hardware-related and server settings.
The Qwen4 text-only preset was tested on one NVIDIA GB10 with driver
580.95.05 and vLLM `0.36.0rc1.dev172+ga565e2555`. The smoke test covered
authenticated model discovery, chat and streaming.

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
inferops status                 # Service, boot policy and API readiness
inferops logs -f                # Follow engine logs
inferops health                 # Check the served model
inferops metrics                # JSON snapshot from local vLLM
inferops benchmark --requests 20 --concurrency 4 --max-tokens 64
inferops switch qwen3 --dry-run # Preview a different model
inferops restart --wait         # Reload configuration
inferops stop                   # Stop the service
inferops enable                 # Enable startup for the user session
```

For boot before login, see [service management](docs/operations.md#service-management)
for the account-wide effects of `inferops enable --boot`.

To use the API from another computer, follow the
[HTTPS gateway setup](docs/deployment.md#https-on-the-same-network) or use
an [SSH tunnel](docs/deployment.md#ssh-tunnel). See [Security](SECURITY.md).

## Documentation

- [Deployment](docs/deployment.md) — installation, profiles, GB10 tuning, remote API
- [Operations](docs/operations.md) — configuration, lifecycle and benchmarking
- [Development](CONTRIBUTING.md) — project structure, tests and contributions
- [Changelog](CHANGELOG.md)

## License

Released under the [MIT License](LICENSE).
