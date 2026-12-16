# Contributing

Contributions to InferOps should keep deployment predictable, secure and easy to
operate. Please open an issue for substantial changes before implementing them.

## Development setup

The management CLI can be developed and tested without a GPU, model downloads
or a systemd daemon.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .
python -m unittest discover -s tests -v
bash -n scripts/install.sh
```

## Project structure

```text
src/inferops/
├── cli.py           CLI orchestration
├── config.py        Configuration validation and credential storage
├── engine.py        vLLM installation, download and launch
├── service.py       systemd service lifecycle
├── client.py        API health and streaming benchmarks
├── metrics.py       Local vLLM metrics and host memory
├── doctor.py        Environment diagnostics
└── profiles/        Model and runtime presets
scripts/             Server bootstrap
examples/            Client integrations
tests/               Unit and mock-API integration tests
docs/                Deployment and operations guides
```

## Pull requests

- Keep changes focused; explain the problem, implementation and verification.
- Add tests for configuration, CLI or service behavior that changes.
- Keep hardware-specific parameters in validated profiles where possible.
- Do not log API keys, include credentials in command arguments or commit secrets.
- Document required GPU architecture, drivers and runtime builds for new profiles.
- Distinguish GPU smoke tests from GPU-free automated tests. Report actual
  hardware, model version and runtime for performance results.

Run the development checks above before submitting a pull request. CI runs
GPU-free checks against supported Python versions.
