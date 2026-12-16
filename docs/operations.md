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
does not run as root or write the API key into the unit or command line.
The local key is passed to the engine as `VLLM_API_KEY`.

`inferops enable` enables the unit for the user session. To launch at machine
boot even before a login, explicitly enable lingering on the server:

```bash
sudo loginctl enable-linger "$USER"
inferops enable
```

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

## Benchmark

```bash
inferops benchmark --requests 5 --max-tokens 256
inferops benchmark --requests 10 --max-tokens 512 --no-warmup
```

Results include per-request and mean wall-clock time, time to first nonempty
text/reasoning delta, completion token counts from the API, output tokens
per second (end-to-end), and an estimated per-output-token interval.
Requests are **sequential**, typically after one warm-up; these are not
concurrent server saturation benchmarks. Stream chunks may contain multiple
tokens. Prompt caching may influence repeated prompts.

To collect the native engine metrics locally:
```bash
curl http://127.0.0.1:18000/metrics
```
