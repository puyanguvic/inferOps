#!/usr/bin/env bash
# Run as the non-root account that will own the inference service.
set -euo pipefail
if [[ ${EUID} -eq 0 ]]; then
    echo "Run as a regular Linux user, not root." >&2
    exit 1
fi
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
venv="$root/.venv"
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
ensure_uv() {
    # Preserve the active environment's bin directory ahead of ~/.local/bin.
    if ! command -v uv >/dev/null; then
        export PATH="$PATH:$HOME/.local/bin"
    fi
    if ! command -v uv >/dev/null; then
        echo "Installing uv from its official distribution."
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$PATH:$HOME/.local/bin"
    fi
}

activate_venv() {
    if [[ ! -x "$venv/bin/python" || ! -f "$venv/bin/activate" || ! -r "$venv/bin/activate" || ! -f "$venv/pyvenv.cfg" ]]; then
        echo "Existing environment is incomplete: $venv. Repair or move it manually; it will not be overwritten." >&2
        exit 1
    fi
    # shellcheck disable=SC1091
    source "$venv/bin/activate"
    # Reject stale activation scripts (e.g. an environment moved between paths).
    if [[ ! "${VIRTUAL_ENV:-}" -ef "$venv" ]] || ! python - "$venv" <<'PYTHON'
import pathlib
import sys

expected = pathlib.Path(sys.argv[1]).resolve()
if pathlib.Path(sys.prefix).resolve() != expected or sys.prefix == sys.base_prefix:
    sys.exit("Activation did not select the project virtual environment.")
if sys.version_info < (3, 10):
    sys.exit("InferOps requires Python 3.10 or newer.")
PYTHON
    then
        echo "Cannot activate the existing virtual environment: $venv" >&2
        exit 1
    fi
    echo "Active virtual environment: $VIRTUAL_ENV"
}

if [[ -e "$venv" || -L "$venv" ]]; then
    echo "Reusing existing virtual environment: $venv"
    activate_venv
    ensure_uv
else
    ensure_uv
    echo "Creating project virtual environment: $venv"
    uv venv "$venv" --python 3.12
    activate_venv
fi

uv pip install --python "$venv/bin/python" -e "$root"
cli="$venv/bin/inferops"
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
echo "Setup complete. In your current terminal, activate with: source \"$venv/bin/activate\""
echo "Next: inferops pull; inferops start --wait"
