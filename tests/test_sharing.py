import ipaddress
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from examples import ask
from inferops import engine
from inferops.config import initialize, read_key, read_profile
from scripts import share


class RuntimeTests(unittest.TestCase):
    def test_user_service_finds_venv_build_tools_and_headers(self):
        with tempfile.TemporaryDirectory() as root:
            prefix = Path(root)
            path = prefix / "config.yaml"
            config = initialize(path, "qwen4")
            local = prefix / "inferops-build/usr/include/python3.12"
            local.mkdir(parents=True)
            (local / "Python.h").touch()
            with (patch("sys.executable", str(prefix / "bin/python")),
                  patch("sys.prefix", root),
                  patch("sysconfig.get_path", return_value=str(prefix / "system/python3.12")),
                  patch.dict(os.environ, {"PATH": "/usr/bin", "CPATH": "/custom", "CUDA_HOME": root})):
                engine.ensure_python_headers()
                env = engine.runtime_env(config, path)
                self.assertEqual(env["PATH"], f"{prefix}/bin:/usr/bin")
                self.assertEqual(env["CPATH"], f"{local}:{local.parent}:/custom")
                self.assertEqual(os.environ["CPATH"], "/custom")

    def test_existing_headers_skip_download(self):
        with tempfile.TemporaryDirectory() as root, patch("subprocess.run") as run:
            (Path(root) / "Python.h").touch()
            with patch("sysconfig.get_path", return_value=root):
                engine.ensure_python_headers()
            run.assert_not_called()


class OpenAIClientTests(unittest.TestCase):
    def test_use_openai_key_only_with_matching_base_url(self):
        endpoint = {"base_url": "https://192.168.1.2:18443/v1"}
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sdk", "INFEROPS_API_KEY": "legacy"},
                        clear=True):
            self.assertEqual(ask.api_key(endpoint), "legacy")
            os.environ["OPENAI_BASE_URL"] = "https://api.openai.com/v1"
            self.assertEqual(ask.api_key(endpoint), "legacy")
            os.environ["OPENAI_BASE_URL"] = endpoint["base_url"] + "/"
            self.assertEqual(ask.api_key(endpoint), "sdk")


class SharingTests(unittest.TestCase):
    def test_gateway_only_exposes_openai_routes_on_selected_network(self):
        address = ipaddress.IPv4Interface("192.168.5.6/24")
        text = share.nginx_config(address, 18443, "http://127.0.0.1:18000")
        self.assertIn("listen 192.168.5.6:18443 ssl;", text)
        self.assertIn("allow 192.168.5.0/24;", text)
        self.assertIn("deny all;", text)
        self.assertIn("include auth.conf;", text)
        self.assertIn("proxy_buffering off;", text)
        self.assertIn("location / { return 404; }", text)
        self.assertEqual(text.count("proxy_pass "), 4)
        for route in ("models", "chat/completions", "responses", "completions"):
            method = "GET" if route == "models" else "POST"
            self.assertIn(f"location = /v1/{route} {{\n            if ($request_method != {method})", text)
            self.assertIn(f"proxy_pass http://127.0.0.1:18000/v1/{route};", text)

    def test_gateway_errors_have_openai_json_shape(self):
        pages = share.error_pages()
        for status, code in [(401, "invalid_api_key"), (404, "not_found"), (502, "server_error")]:
            body = pages.split(f"return {status} '")[1].split("';")[0]
            error = json.loads(body)["error"]
            self.assertEqual(error["code"], code)
            self.assertEqual(set(error), {"code", "message", "type", "param"})

    def test_gateway_key_is_separate_private_and_stable(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "config.yaml"
            initialize(path, "qwen4")
            directory = path.parent / "https"
            directory.mkdir()
            share.configure_auth(path, directory)
            lan_key = read_key(directory / "nginx.conf")
            self.assertNotEqual(lan_key, read_key(path))
            share.configure_auth(path, directory)
            self.assertEqual(read_key(directory / "nginx.conf"), lan_key)
            self.assertEqual((directory / "auth.conf").stat().st_mode & 0o777, 0o600)

    def test_address_must_be_unambiguous_and_nonpublic(self):
        with patch("subprocess.check_output") as addresses:
            for ips in ([], ["8.8.8.8"], ["192.168.0.1", "192.168.0.2"]):
                addresses.return_value = json.dumps([{"addr_info": [
                    {"local": ip, "prefixlen": 24} for ip in ips]}])
                with self.assertRaises(ValueError):
                    share.lan_address("eth0")
            addresses.return_value = '[{"addr_info":[{"local":"100.70.0.10","prefixlen":23}]}]'
            self.assertEqual(str(share.lan_address("eth0")), "100.70.0.10/23")

    def test_sharing_rejects_public_or_unauthenticated_backend(self):
        cfg = read_profile("qwen4")
        cfg.server.host = "0.0.0.0"
        with self.assertRaises(ValueError):
            share.check_backend(cfg, "test")
        cfg.server.host = "127.0.0.1"
        with (patch("scripts.share.client.readiness", return_value=(True, "ok")),
              patch("scripts.share.client.request"),
              self.assertRaisesRegex(ValueError, "accepted an invalid key")):
            share.check_backend(cfg, "test")
