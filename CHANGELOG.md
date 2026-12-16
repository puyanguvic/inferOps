# Changelog

Notable changes to InferOps are documented here.

## Unreleased

- Show login or boot startup in status and support explicit user lingering with `enable --boot`.
- Support exact vLLM builds, nightly commit indexes and reversible model profile changes.
- Add local JSON metrics for requests, tokens, memory, KV cache and latency.
- Measure concurrent streaming requests, p50/p95, aggregate throughput and request failures.
- Validate the returned chat model and output during smoke tests.

- Activate and reuse existing project virtual environments; refuse incomplete environments rather than overwriting them.

- Streamlined repository documentation and added deployment and operations guides.
- Added GPU-free continuous integration and package-install checks.
- Added contribution and security guidance.
- Added the MIT License.

## 0.1.0

- Automated uv and vLLM installation with validated Qwen4 and Qwen3 profiles.
- Added hardware and environment diagnostics, model download and engine launch.
- Added private API credentials, OpenAI-compatible client probes and streaming benchmarks.
- Added systemd user service management, restart recovery and startup controls.
- Added GPU-free unit and mock-API integration tests.
