"""Set up an unprivileged HTTPS gateway on one local network interface."""
from __future__ import annotations

import argparse
import ipaddress
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.error import HTTPError

from inferops import client, service
from inferops.config import Config, default_path, ensure_key, key_path, load_config, read_key

UNIT = "inferops-https.service"
ROUTES = {
    "/v1/models": "GET",
    "/v1/chat/completions": "POST",
    "/v1/responses": "POST",
    "/v1/completions": "POST",
}


def check_backend(config: Config, key: str) -> None:
    if config.server.host != "127.0.0.1":
        raise ValueError("Set server.host to 127.0.0.1 and restart InferOps before sharing")
    ready, reason = client.readiness(config, key)
    if not ready:
        raise ValueError(f"Start InferOps and wait for readiness before sharing ({reason})")
    for route, method in ROUTES.items():
        body = None if method == "GET" else {}
        try:
            with client.request(config, "invalid", route, body):
                pass
        except HTTPError as exc:
            if exc.code == 401:
                continue
            raise
        raise ValueError(f"Cannot share {route} because the server accepted an invalid key")


def lan_address(interface: str) -> ipaddress.IPv4Interface:
    addresses = json.loads(subprocess.check_output(
        ["ip", "-j", "-4", "address", "show", "dev", interface, "scope", "global"]
    ))
    entries = [entry for link in addresses for entry in link["addr_info"]]
    if len(entries) != 1:
        raise ValueError("Select an interface with one LAN IPv4 address")
    addr = ipaddress.IPv4Interface(f"{entries[0]['local']}/{entries[0]['prefixlen']}")
    ranges = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10")
    if not any(addr.network.subnet_of(ipaddress.IPv4Network(net)) for net in ranges):
        raise ValueError("Expected a private or shared address range for LAN access")
    return addr


def error_pages() -> str:
    # Only nginx-generated errors need formatting. Pass vLLM errors through.
    errors = {
        401: ("invalid_api_key", "Missing or incorrect LAN API key."),
        403: ("access_denied", "This network is not allowed."),
        404: ("not_found", "Unknown API endpoint."),
        405: ("method_not_allowed", "Unsupported HTTP method for this endpoint."),
        413: ("request_too_large", "Request exceeds the 2 MiB gateway limit."),
        502: ("server_error", "The model server is unavailable."),
        504: ("timeout", "The model server timed out."),
    }
    pages = []
    for status, (code, message) in errors.items():
        kind = "server_error" if status >= 500 else "invalid_request_error"
        body = json.dumps({"error": {"message": message, "type": kind, "param": None, "code": code}})
        pages.append(f"""        error_page {status} = @error_{status};
        location @error_{status} {{
            default_type application/json;
            return {status} '{body}';
        }}""")
    return "\n".join(pages)


def nginx_config(addr: ipaddress.IPv4Interface, port: int, upstream: str) -> str:
    # Fixed upstream URIs keep the vLLM control routes off the network.
    locations = "\n".join(f"""        location = {route} {{
            if ($request_method != {method}) {{ return 405; }}
            proxy_pass {upstream}{route};
        }}""" for route, method in ROUTES.items())
    return f"""daemon off;
pid nginx.pid;
error_log stderr warn;
events {{ worker_connections 256; }}
http {{
    access_log off;
    server_tokens off;
    client_body_temp_path body;
    proxy_temp_path proxy;
    fastcgi_temp_path fastcgi;
    uwsgi_temp_path uwsgi;
    scgi_temp_path scgi;
    server {{
        listen {addr.ip}:{port} ssl;
        ssl_certificate server.crt;
        ssl_certificate_key server.key;
        ssl_protocols TLSv1.2 TLSv1.3;
        allow {addr.network};
        deny all;
        include auth.conf;
        client_max_body_size 2m;
        proxy_http_version 1.1;
        proxy_set_header Connection "";
        proxy_buffering off;
        proxy_read_timeout 600s;
{locations}
{error_pages()}
        location / {{ return 404; }}
    }}
}}
"""


def configure_auth(path: Path, directory: Path) -> None:
    # The Rust worker can include the backend key in its argv. Keep the LAN
    # credential separate. Both values are validated as hex before rendering.
    gateway = directory / "nginx.conf"
    ensure_key(gateway)
    with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as auth:
        auth.write(f'if ($http_authorization != "Bearer {read_key(gateway)}") {{ return 401; }}\n')
        auth.write(f'proxy_set_header Authorization "Bearer {read_key(path)}";\n')
    Path(auth.name).replace(directory / "auth.conf")


def setup(interface: str, port: int) -> None:
    path = default_path()
    config = load_config(path)
    check_backend(config, read_key(path))
    addr = lan_address(interface)
    nginx = Path(sys.prefix) / "inferops-nginx/usr/sbin/nginx"
    if not nginx.is_file():
        nginx = Path(shutil.which("nginx") or "/usr/sbin/nginx")
    if not os.access(nginx, os.X_OK):
        raise ValueError("Install nginx or extract it locally as described in docs/deployment.md")

    directory = path.parent / "https"
    unit = service.unit_path().with_name(UNIT)
    command = " ".join(service.quote(arg) for arg in
                       [str(nginx), "-p", str(directory) + "/", "-c", "nginx.conf"])
    content = f"""# Generated by InferOps scripts/share.py
[Unit]
Description=InferOps LAN HTTPS gateway
PartOf={service.UNIT}
After={service.UNIT}

[Service]
Type=exec
ExecStart={command}
Restart=on-failure
RestartSec=10
NoNewPrivileges=yes
UMask=0077

[Install]
WantedBy={service.UNIT}
"""
    if unit.exists() and unit.read_text() != content:
        raise ValueError(f"Refusing to overwrite a different service at {unit}")
    directory.mkdir(mode=0o700, exist_ok=True)
    cert = directory / "server.crt"
    if not cert.exists() and not (directory / "server.key").exists():
        subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-nodes",
                        "-pkeyopt", "ec_paramgen_curve:prime256v1", "-days", "365",
                        "-subj", f"/CN={addr.ip}", "-addext", f"subjectAltName=IP:{addr.ip}",
                        "-addext", "basicConstraints=critical,CA:FALSE",
                        "-addext", "extendedKeyUsage=serverAuth",
                        "-keyout", "server.key", "-out", "server.crt"], cwd=directory, check=True)
    subprocess.run(["openssl", "verify", "-trusted", str(cert), "-verify_ip", str(addr.ip),
                    "-purpose", "sslserver", str(cert)], check=True)
    configure_auth(path, directory)
    candidate = directory / "nginx.conf.new"
    candidate.write_text(nginx_config(addr, port, config.base_url))
    subprocess.run([str(nginx), "-p", str(directory) + "/", "-t", "-c", candidate.name], check=True)
    candidate.replace(directory / "nginx.conf")
    if not unit.exists():
        unit.write_text(content)
    service.ctl("daemon-reload")
    service.ctl("enable", UNIT)
    service.ctl("restart", UNIT)
    bundle = path.parent / "client"
    bundle.mkdir(mode=0o700, exist_ok=True)
    endpoint = {"base_url": f"https://{addr.ip}:{port}/v1", "model": config.model.served_name,
                "options": client.chat_options(config)}
    (bundle / "endpoint.json").write_text(json.dumps(endpoint, indent=2) + "\n")
    shutil.copyfile(cert, bundle / "server.crt")
    for name in ("ask.py", "client.py", "README.txt"):
        shutil.copyfile(Path(__file__).resolve().parents[1] / "examples" / name, bundle / name)
    print(f"Base URL {endpoint['base_url']} (allowed network {addr.network})")
    print(f"Private LAN key file {key_path(directory / 'nginx.conf')}")
    print(f"Model {config.model.served_name}\nCopy {bundle} to each client and run python ask.py.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("interface", help="network interface from ip -brief address")
    parser.add_argument("--port", type=int, default=18443)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("port must be between 1024 and 65535")
    os.umask(0o077)
    try:
        setup(args.interface, args.port)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
