# Operations

[Back to InferOps](../README.md)

## Configuration

Defaults are packaged at `src/inferops/profiles/`. First installation copies
a selected profile into `~/.config/inferops/config.yaml` (or
`$XDG_CONFIG_HOME/inferops/config.yaml`). It generates a random 256-bit API
key in the same directory with mode 0600; nothing secret is written to the
repository. Re-running the installer does not overwrite configuration or keys.

Edit the local YAML to set host, port, context size, model revision, etc.
`inferops command` prints the resulting command without the key.
`inferops restart --wait` reloads the configuration.

```yaml
engine:
  gpu_memory_utilization: 0.75
  max_model_len: 32768
  max_num_seqs: 4
  language_model_only: true
  kv_cache_dtype: nvfp4
  indexer_kv_dtype: fp8
  mtp_tokens: 0
server:
  host: 127.0.0.1
  port: 18000
  readiness_timeout: 3600
```

This is an excerpt, not a complete replacement configuration. For hardware-specific
tuning, see [Deployment](deployment.md#gb10-tuning).

## Version pins

In the existing `model` section, set `revision` to a trusted Hugging Face
commit and `vllm_version` to an exact installed version. For nightly wheels,
`nightly_commit` selects the vLLM commit index in place of the rolling nightly
index. Here are the settings for one tested ARM64 Qwen4 build.

```yaml
model:
  revision: "96ea0a8503cae69ab63ba4710bce595e50d2998e"
  vllm_version: "0.36.0rc1.dev172+ga565e2555"
  nightly: true
  nightly_commit: "a565e25552ad80872dd41e9aeea7efe459541c46"
```

Keep the other fields, including `minimum_vllm`. Preview resolution with
`inferops install --dry-run` and the launch arguments with `inferops command`.
The install command honors the version even with `--upgrade`. Startup checks
the installed version. To change builds, update the pins first. The pins
cover vLLM and the model. Save the environment separately if you need to
reproduce all dependencies, the CUDA runtime and the driver.

## Switching models

```bash
inferops switch qwen3 --dry-run
inferops stop
inferops switch qwen3
inferops pull
inferops start --wait
inferops test
```

`switch` replaces the model and engine settings with those of the chosen
profile. It keeps the server settings and API key and prints the path to a
private backup. The managed unit must be stopped. If the engine needs a
different build, run `inferops install` before starting. Update clients that
expect the old alias. For example, a client fixed to `qwen4` will reject
`qwen3`. To restore custom settings and pins, stop the service and pass
the printed YAML backup path to `inferops switch`, then start with `--wait`.

## Service management

```bash
inferops start --wait
inferops status
inferops health
inferops logs -f
inferops restart --wait
inferops stop
inferops enable
inferops disable
```

InferOps generates a systemd **user** service at
`~/.config/systemd/user/inferops.service`. It calls the current virtual
environment using its absolute Python path, runs the model as your user,
uses journald, and restarts on unexpected failure with a rate limit. It
passes the local key to the engine as `VLLM_API_KEY` and keeps it out of
the unit file. The vLLM Rust frontend in some nightly builds receives that
local key in worker arguments visible in process listings. Run it on a
trusted machine. The [HTTPS gateway](deployment.md#https-on-the-same-network)
uses a separate client key. Its private `https/auth.conf` contains both keys.
Keep that file and the output of nginx configuration dumps private.

`inferops enable` enables the unit for the user session. To start before
login and keep the user manager active after logout, run

```bash
inferops enable --boot
inferops status
```

[Lingering](https://www.freedesktop.org/software/systemd/man/latest/loginctl.html)
applies to all enabled services of this user. If local policy requires an
administrator, run `sudo loginctl enable-linger "$USER"` and verify the
startup line again. `inferops disable` leaves lingering unchanged. To return
to login-only startup for the account, use `loginctl disable-linger "$USER"`.

A service being active does not mean the model is ready. Check
`inferops health` or use `--wait`. Probe timeouts do not terminate the
service. If user systemd is unavailable (e.g. some containers or SSH session
configurations), `inferops run` launches the engine in the foreground and
can be combined with a supervisor of your choice.

To update vLLM, stop the service first:
```bash
inferops stop
inferops install --upgrade
inferops start --wait
```

To remove the managed unit without deleting models or configuration:
```bash
inferops stop
inferops disable
rm "${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/inferops.service"
systemctl --user daemon-reload
```

## Metrics

`inferops metrics` reads the local vLLM `/metrics` endpoint and host memory.
The JSON includes current running and waiting requests and the highest KV
cache utilization percentage among engines. Token counts, requests by
finish reason, prefix cache hit rate and mean queue and first-token times
cover the engine lifetime. They reset on restart. A missing measurement or
an undefined average appears as `null`. Host memory includes memory shared
with the GPU on GB10.

## Benchmark

```bash
inferops benchmark --requests 5 --max-tokens 256
inferops benchmark --requests 20 --concurrency 4 --max-tokens 64
inferops benchmark --requests 10 --max-tokens 512 --no-warmup
```

`--requests` is the total number of measured requests. `--concurrency`
limits simultaneous requests and defaults to one. One warm-up runs before
timing unless skipped. A failed warm-up stops the benchmark.

The JSON reports successful samples, errors, means and nearest-rank p50 and
p95 values. Time to first token (TTFT) starts at request submission and
ends on the first text, reasoning or tool delta. Stream chunks can contain
several tokens, so the time per output token (TPOT) is an estimate.
`aggregate_output_tokens_per_s` divides completed output tokens by the
wall time of the measured batch, including failed attempts. A failed request
produces a nonzero exit code. Repeated prompts can benefit from prefix
caching. Use realistic prompts and enough samples when comparing settings.
