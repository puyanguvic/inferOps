#!/usr/bin/env bash
# Run as the non-root account that will own the inference service.
set -euo pipefail
if [[ ${EUID} -eq 0 ]]; then
    echo "Run as a regular Linux user, not root." >&2
    exit 1
fi
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
    echo "Installing uv from its official distribution."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
manager_only=0
profile=qwen4
lan=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --manager-only) manager_only=1; shift ;;
        --profile) profile="${2:?missing profile}"; shift 2 ;;
        --lan) lan=1; shift ;;
        *) echo "Unknown installer argument: $1" >&2; exit 2 ;;
    esac
done
if [[ "$profile" != qwen4 && "$profile" != qwen3 ]]; then
    echo "Unknown profile: $profile" >&2; exit 2
fi
if [[ ! -x "$root/.venv/bin/python" ]]; then
    uv venv "$root/.venv" --python 3.12
fi
uv pip install --python "$root/.venv/bin/python" -e "$root"
cli="$root/.venv/bin/inferops"
conf="${XDG_CONFIG_HOME:-$HOME/.config}/inferops/config.yaml"
if [[ ! -e "$conf" ]]; then
    init_args=(init --profile "$profile")
    if [[ "$lan" == 1 ]]; then init_args+=(--lan); fi
    "$cli" "${init_args[@]}"
else
    echo "Preserving existing configuration: $conf (installer profile/LAN options ignored)."
fi
"$cli" doctor
if [[ "$manager_only" == 0 ]]; then "$cli" install; fi
echo "Setup complete. Activate with: source \"$root/.venv/bin/activate\""
echo "Next: inferops pull; inferops start --wait"
