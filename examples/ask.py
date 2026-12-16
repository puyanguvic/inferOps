"""Chat Completions example using just the Python standard library."""
import getpass
import json
import os
import ssl
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPSHandler, ProxyHandler, Request, build_opener

DIRECTORY = Path(__file__).resolve().parent


def settings():
    path = DIRECTORY / "endpoint.json"
    endpoint = json.loads(path.read_text()) if path.exists() else {}
    base_url = os.getenv("INFEROPS_BASE_URL") or endpoint.get("base_url", "http://127.0.0.1:18000/v1")
    endpoint["base_url"] = base_url.rstrip("/")
    endpoint["model"] = os.getenv("INFEROPS_MODEL") or endpoint.get("model", "qwen4")
    return endpoint


def api_key(endpoint):
    # Avoid sending a cloud account's ambient API key to a local server.
    if os.getenv("OPENAI_BASE_URL", "").rstrip("/") == endpoint["base_url"]:
        if key := os.getenv("OPENAI_API_KEY"):
            return key
    return os.getenv("INFEROPS_API_KEY") or getpass.getpass("LAN or local API key: ").strip()


def tls_context():
    certificate = DIRECTORY / "server.crt"
    return ssl.create_default_context(cafile=str(certificate) if certificate.exists() else None)


def ask(prompt, key=None):
    endpoint = settings()
    key = key or api_key(endpoint)
    opener = build_opener(ProxyHandler({}), HTTPSHandler(context=tls_context()))
    body = {"model": endpoint["model"], "messages": [{"role": "user", "content": prompt}],
            "max_completion_tokens": 512, **endpoint.get("options", {})}
    request = Request(endpoint["base_url"] + "/chat/completions", json.dumps(body).encode(),
                      {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with opener.open(request, timeout=300) as response:
        return json.load(response)["choices"][0]["message"]["content"]


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or input("Question: ")
    try:
        print(ask(question))
    except HTTPError as err:
        sys.exit(f"HTTP {err.code} {err.reason}")
    except (URLError, OSError) as err:
        sys.exit(f"Connection failed. Check the network and certificate. {err}")
