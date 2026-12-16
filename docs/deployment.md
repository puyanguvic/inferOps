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
Triton needs a C compiler and the development headers for the active Python.
On Debian or Ubuntu with system Python, the full installer downloads any
missing Python headers with APT and extracts them under
`.venv/inferops-build`. It makes these headers and the virtual environment's
`ninja` executable available to vLLM under systemd. FlashInfer also needs
a compatible CUDA toolkit with `nvcc` for local kernel compilation.

The installer leaves the NVIDIA driver, firewall and system packages unchanged. Use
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
The default profiles specify a minimum vLLM version. To reproduce a tested
deployment, record the build with `inferops doctor` and set the optional
[version pins](operations.md#version-pins) before reinstalling.

## GB10 tuning

If you want to try Qwen4 multimodal input, set `language_model_only: false`
only after checking the driver (the recipe specifies R595+ for the GB10
vision encoder). If the nightly reports unsupported NVFP4 cache kernels, try
`kv_cache_dtype: fp8` and lower the context/sequence limits as needed.
Once the base engine works, try `mtp_tokens: 3` to enable the recipe's MTP
configuration and measure the actual impact. These changes require restart.

A smaller development profile can be used by selecting
`bash scripts/install.sh --profile qwen3` on a fresh installation.
On an existing installation, preview the smaller model with
`inferops switch qwen3 --dry-run`. See [switching models](operations.md#switching-models)
for the change and rollback steps.

## Use from another computer

Keep vLLM on loopback. Use the HTTPS gateway below for computers on your
local network, or forward the local API over SSH.

### HTTPS on the same network

Start the model and confirm `inferops health` succeeds. The server needs
OpenSSL, iproute2 and nginx. If nginx is absent, Ubuntu users can download
a local copy without installing a system service. Refresh this copy when
Ubuntu publishes security updates.

```bash
mkdir -p .venv/inferops-nginx
(
    cd .venv/inferops-nginx
    apt-get download nginx
    dpkg-deb --extract "$(ls -t nginx_*.deb | head -1)" .
)
```

Run the following in the checkout, replacing `wlan0` with your network
interface. Choose a trusted network that allows devices to reach each other.

```bash
ip -brief address
.venv/bin/python scripts/share.py wlan0
```

The script checks backend authentication and generates a self-signed server
certificate for the selected IPv4 address. The nginx user service binds only
to that address on port 18443 (override with `--port`) and restricts access
to the connected subnet. It proxies the four OpenAI routes listed below.
The setup leaves the firewall unchanged.
Never forward this port to the internet.

1. Copy just the generated `~/.config/inferops/client` folder to each computer
   over a trusted channel. It includes the public certificate, endpoint and
   Python examples. Keep the parent directory and the `https` directory private.
2. On the server, read the **LAN** key privately with
   `cat ~/.config/inferops/https/api-key`. Transfer it separately using a secure
   method. The local key printed by `inferops key` works only on the local API.
3. In the copied folder, run `python3 ask.py "What is 13 plus 29?"` and enter
   the LAN key when prompted. On Windows use `py ask.py`. No packages are
   required. For the OpenAI SDK example, install `openai` and `httpx`, then run
   `python client.py "What is 13 plus 29?"`.

Use the URL and model in `endpoint.json` for other clients. Trust the provided
`server.crt` specifically for this server. Keep certificate verification enabled.
The gateway follows `inferops start`, `restart` and `stop` once configured.
Run `systemctl --user disable --now inferops-https.service` to stop sharing.
Run the setup command again to re-enable it or after changing the backend key,
port or model.

The certificate expires after 365 days and is tied to the IP address. A DHCP
reservation helps keep the address stable. To replace an expired certificate
or change the IP, stop the gateway, move `server.crt` and `server.key` from
`~/.config/inferops/https` to a private backup, rerun the setup command and
copy the updated client folder to each device. To rotate the LAN key, move
`https/api-key` to a private backup with the gateway stopped and rerun setup.
Paths above assume the default XDG configuration directory.

### OpenAI SDK

The [OpenAI Python SDK](https://github.com/openai/openai-python) can connect
directly to Qwen. Use a dedicated terminal for the local settings. In Bash,
from the copied client folder, run the following commands. Use the LAN key
from the server when prompted.

```bash
python3 -m pip install openai
export OPENAI_BASE_URL="$(python3 -c 'import json; print(json.load(open("endpoint.json"))["base_url"])')"
export SSL_CERT_FILE="$PWD/server.crt"
read -rsp 'LAN API key: ' OPENAI_API_KEY; echo
export OPENAI_API_KEY
```

The SDK appends the endpoint to the base URL, which already ends in `/v1`.
Use the model alias in `endpoint.json` if you changed the default.

| SDK call | HTTPS route |
| --- | --- |
| `client.models.list()` | `GET /v1/models` |
| `client.responses.create(...)` | `POST /v1/responses` |
| `client.chat.completions.create(...)` | `POST /v1/chat/completions` |
| `client.completions.create(...)` (legacy) | `POST /v1/completions` |

```python
from openai import OpenAI

client = OpenAI()
print([model.id for model in client.models.list()])

response = client.responses.create(model="qwen4", input="Hello!", store=False)
print(response.output_text)

stream = client.chat.completions.create(
    model="qwen4",
    messages=[{"role": "user", "content": "Count from one to five."}],
    stream=True,
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
```

Each generation route also accepts `stream=True`. Use stateless Responses
requests with `store=False`. The gateway does not expose stored response
retrieval, embeddings or file uploads. The bundled clients read
`OPENAI_API_KEY` only when `OPENAI_BASE_URL` matches their configured server
to avoid forwarding an unrelated account key. The interactive key prompt
and `INFEROPS_API_KEY` remain available.

### SSH tunnel

On the client, replace USER and SERVER with your account and host.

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

### Direct HTTP on an isolated network

On a *trusted, access-controlled* LAN, initialize with
`bash scripts/install.sh --lan` (only a fresh installation) or edit
`server.host: 0.0.0.0`, then restart. Obtain the server IP via
`hostname -I` and set the client base URL to `http://SERVER_IP:18000/v1`.
Restrict destination port 18000 to authorized clients with the system
firewall. HTTP does not encrypt the prompt, output or bearer token; use an
SSH/VPN tunnel or an authenticated HTTPS gateway for sensitive workloads.
**Do not expose vLLM directly to the public internet.** Its API key does not
protect every HTTP endpoint. See the
[vLLM security guidance](https://docs.vllm.ai/en/stable/usage/security/).
