# Deployment

[Back to InferOps](../README.md)

## Quick start (NVIDIA GB10 / DGX Spark, 128 GB unified memory)

Prerequisites: Linux, NVIDIA drivers, a compatible Python (3.12 for new
environments; uv can manage it), internet
access to the uv package indexes and Hugging Face, enough free disk space, and a
working systemd user session for background service management. Use a dedicated
**non-root** Unix account. Keep the checkout at a stable path.

```bash
nvidia-smi
bash scripts/install.sh
source .venv/bin/activate
inferops doctor
inferops pull
inferops start --wait
inferops test
```

The installation script activates and reuses an existing project-local
`.venv` without recreating it. If no environment exists, it installs uv if
needed and creates and activates a Python 3.12 environment. It then installs
InferOps and vLLM and initializes private local settings. An incomplete or
stale environment fails with an error instead of being overwritten.

Activation inside the installer is local to its Bash process. Run
`source .venv/bin/activate` in your terminal after installation to use the
CLI interactively.
It does not modify the NVIDIA driver, firewall or system packages. Use
`bash scripts/install.sh --manager-only` to install only the management CLI.
If the model cache is cold, allow substantial time and at least 100 GB of free
disk space for the Qwen4 checkpoint and build caches. Model download may be
performed by vLLM automatically instead of using `inferops pull`.

The first start may spend considerable time compiling GPU kernels. View progress
from another terminal in the repository:

```bash
source .venv/bin/activate
inferops logs -f
inferops status
```

Run a single managed engine instance per Unix user. Do not run multiple
memory-heavy instances on GB10 concurrently.

## Model profiles

| Profile | Model checkpoint | Runtime |
| --- | --- | --- |
| qwen4 (default) | Qwen/Qwen4-35B-A3B-FP8 | vLLM >= 0.36.0.dev0, nightly if necessary |
| qwen3 | Qwen/Qwen3-8B | vLLM >= 0.17.0, stable |

The Qwen4 profile is based on the official
[vLLM Qwen4 recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) (checked
2026-12-16). It uses the published FP8 checkpoint, a single GPU, the native
NVFP4 KV cache, FP8 indexer cache, and the Qwen4 reasoning and tool parsers.
It starts with a 32K context window and 4 sequences, limits the vLLM memory
budget to 75% on shared memory, disables multimodal input, and leaves optional
MTP speculative decoding off initially. These are deliberate operational defaults,
not benchmark-optimized settings or a guarantee of available memory.

The official recipe calls for vLLM 0.36.0 or newer and a nightly build while
the stable release is unavailable. The installer permits development wheels
at or above 0.36.0.dev0 and checks the installed version. Compatibility of
a particular nightly depends on its GPU kernels and the machine's driver.
Check the [nightly wheel documentation](https://docs.vllm.ai/en/latest/contributing/ci/nightly_builds/)
for CUDA/architecture support. If installation reports an incompatible wheel,
do not force a CPU or mismatched CUDA build.

The default Qwen4 profile uses `trust_remote_code: true` as in the official
recipe. This permits model-provided code to run with the service user's
privileges. Review that code, run with a non-root account and set a trusted
Hugging Face commit in `model.revision` before production deployment. Both
download and launch honor the configured revision. Prefer a reviewed model
source and pinned wheel version for reproducible production installations.
The bootstrap selects an available compatible version rather than pinning
a nightly commit; record the result with `inferops doctor`.

## GB10 tuning

If you want to try Qwen4 multimodal input, set `language_model_only: false`
only after checking the driver (the recipe specifies R595+ for the GB10
vision encoder). If the nightly reports unsupported NVFP4 cache kernels, try
`kv_cache_dtype: fp8` and lower the context/sequence limits as needed.
Once the base engine works, try `mtp_tokens: 3` to enable the recipe's MTP
configuration and measure the actual impact. These changes require restart.

A smaller development profile can be used by selecting
`bash scripts/install.sh --profile qwen3` on a fresh installation.
On an existing installation, stop the service and edit the configuration
using the packaged profile as a reference. The installer preserves old settings.

## Use from another computer

By default the API binds only to loopback. Prefer SSH forwarding or a private
VPN, rather than exposing the entire vLLM HTTP server to a LAN or the internet.

**SSH tunnel:** on the client, replace USER and SERVER with your account and host:

```bash
ssh -N -L 18000:127.0.0.1:18000 USER@SERVER
```

On the GB10, obtain your key privately with `inferops key`.
On the client, set the URL and key without adding the key to Git or shell
history (use a secure secret store in applications):

```bash
export INFEROPS_BASE_URL=http://127.0.0.1:18000/v1
read -rsp "API key: " INFEROPS_API_KEY; echo
export INFEROPS_API_KEY
curl "$INFEROPS_BASE_URL/models" -H "Authorization: Bearer $INFEROPS_API_KEY"
```

Install the OpenAI client on the other computer; only the server requires
vLLM, CUDA and the model:

```bash
pip install openai
python examples/client.py
```

Alternatively, on a *trusted, access-controlled* LAN, initialize with
`bash scripts/install.sh --lan` (only a fresh installation) or edit
`server.host: 0.0.0.0`, then restart. Obtain the server IP via
`hostname -I` and set the client base URL to `http://SERVER_IP:18000/v1`.
Restrict destination port 18000 to authorized clients with the system
firewall. HTTP does not encrypt the prompt, output or bearer token; use an
SSH/VPN tunnel or an authenticated HTTPS gateway for sensitive workloads.
**Do not expose vLLM directly to the public internet.** Its API key does not
protect every HTTP endpoint. See the
[vLLM security guidance](https://docs.vllm.ai/en/stable/usage/security/).
